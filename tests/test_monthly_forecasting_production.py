"""Focused tests for the production monthly CCU predictor."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.launch_advisor.monthly_forecasting_features import (
    FEATURE_CONFIGURATIONS,
    MonthlyFeatureResult,
)
from src.launch_advisor.monthly_forecasting_production import (
    EXTRA_TREES_PARAMETERS,
    FEATURE_CONFIGURATION,
    MINIMUM_HISTORY_MONTHS,
    ProductionForecastingPredictor,
    build_production_pipeline,
    select_production_features,
)


class _RecordingPipeline:
    def __init__(self, prediction):
        self.prediction = prediction
        self.columns_seen = None

    def predict(self, features):
        self.columns_seen = tuple(features.columns)
        return np.asarray(self.prediction, dtype=float)


def _feature_result(history=6, prediction=-1.0, missing=None):
    features = pd.Series({
        column: float(index + 1)
        for index, column in enumerate(
            FEATURE_CONFIGURATIONS[FEATURE_CONFIGURATION]
        )
    })
    if missing is not None:
        features = features.drop(labels=missing)
    return MonthlyFeatureResult(
        input_month=pd.Period("2024-12", freq="M"),
        prediction_month=pd.Period("2025-01", freq="M"),
        total_available_ccu_months=history,
        available_ccu_history_months=history,
        features=features,
    )


class MonthlyForecastingProductionTests(unittest.TestCase):
    def test_exact_extra_trees_parameters(self):
        self.assertEqual(EXTRA_TREES_PARAMETERS["n_estimators"], 60)
        self.assertEqual(EXTRA_TREES_PARAMETERS["max_depth"], 18)
        self.assertEqual(EXTRA_TREES_PARAMETERS["max_features"], 0.8)
        self.assertEqual(EXTRA_TREES_PARAMETERS["min_samples_leaf"], 10)
        self.assertEqual(EXTRA_TREES_PARAMETERS["min_samples_split"], 20)
        self.assertEqual(EXTRA_TREES_PARAMETERS["random_state"], 42)
        self.assertEqual(EXTRA_TREES_PARAMETERS["n_jobs"], -1)

    def test_feature_selection_has_exact_order_and_configuration(self):
        columns = FEATURE_CONFIGURATIONS[FEATURE_CONFIGURATION]
        data = pd.DataFrame({
            "AppID": [1],
            "Release date": ["Jan 1, 2020"],
            "Name": ["Unknown game"],
            **{
                column: [float(index + 1)]
                for index, column in enumerate(columns)
            },
        })

        selected = select_production_features(data)
        self.assertEqual(tuple(selected.columns), columns)
        self.assertNotIn("AppID", selected.columns)
        self.assertNotIn("Release date", selected.columns)
        self.assertNotIn("Name", selected.columns)
        self.assertNotIn("game_age_months", selected.columns)

    def test_monthly_feature_result_inverse_transform_and_nonnegative_clip(self):
        pipeline = _RecordingPipeline([np.log1p(25.0), -1.0])
        predictor = ProductionForecastingPredictor(pipeline, 496360)
        feature_result = _feature_result(history=6)
        predicted = predictor.predict(feature_result)

        self.assertEqual(pipeline.columns_seen, predictor.feature_columns)
        self.assertEqual(predicted.shape, (2,))
        self.assertAlmostEqual(predicted[0], 25.0)
        self.assertEqual(predicted[1], 0.0)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertTrue((predicted >= 0).all())

    def test_missing_feature_is_rejected(self):
        pipeline = _RecordingPipeline([np.log1p(25.0)])
        predictor = ProductionForecastingPredictor(pipeline, 496360)
        missing = FEATURE_CONFIGURATIONS[FEATURE_CONFIGURATION][0]
        feature_result = _feature_result(missing=missing)

        with self.assertRaisesRegex(ValueError, "missing required features"):
            predictor.predict(feature_result)
        self.assertIsNone(pipeline.columns_seen)

    def test_minimum_history_is_required(self):
        pipeline = _RecordingPipeline([np.log1p(25.0)])
        predictor = ProductionForecastingPredictor(pipeline, 496360)
        feature_result = _feature_result(history=5)

        with self.assertRaisesRegex(ValueError, "six consecutive"):
            predictor.predict(feature_result)

    def test_nonfinite_transformed_and_inverse_predictions_are_rejected(self):
        pipeline = _RecordingPipeline([np.inf])
        predictor = ProductionForecastingPredictor(pipeline, 496360)

        with self.assertRaisesRegex(ValueError, "non-finite log1p"):
            predictor.predict(_feature_result())

        pipeline = _RecordingPipeline([np.inf])
        predictor = ProductionForecastingPredictor(pipeline, 496360)
        with patch(
            "src.launch_advisor.monthly_forecasting_production.np.expm1",
            side_effect=lambda values: np.array([np.inf]),
        ):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                predictor.predict(_feature_result())

    def test_wrong_prediction_input_type_is_rejected(self):
        predictor = ProductionForecastingPredictor(
            _RecordingPipeline([np.log1p(25.0)]),
            496360,
        )
        with self.assertRaisesRegex(TypeError, "MonthlyFeatureResult"):
            predictor.predict(pd.DataFrame())

    def test_unknown_game_needs_no_appid_release_or_metadata(self):
        pipeline = _RecordingPipeline([np.log1p(40.0)])
        predictor = ProductionForecastingPredictor(pipeline, 496360)
        feature_result = _feature_result(history=12)

        predicted = predictor.predict(feature_result)
        self.assertAlmostEqual(predicted[0], 40.0)

    def test_artifact_metadata_is_complete(self):
        pipeline = _RecordingPipeline([np.log1p(40.0)])
        predictor = ProductionForecastingPredictor(pipeline, 496360)

        self.assertEqual(predictor.metadata["model_name"], "Extra Trees")
        self.assertEqual(
            predictor.metadata["feature_configuration"],
            "core_prediction_seasonality",
        )
        self.assertEqual(
            tuple(predictor.metadata["feature_columns"]),
            FEATURE_CONFIGURATIONS["core_prediction_seasonality"],
        )
        self.assertEqual(predictor.metadata["target_transformation"], "log1p")
        self.assertEqual(predictor.metadata["training_row_count"], 496360)
        self.assertEqual(predictor.metadata["minimum_history_months"], 6)

    def test_pipeline_has_median_imputation_and_extra_trees(self):
        pipeline = build_production_pipeline()

        self.assertIsInstance(pipeline, Pipeline)
        self.assertEqual(pipeline.named_steps["imputer"].strategy, "median")
        regressor = pipeline.named_steps["regressor"]
        self.assertEqual(regressor.n_estimators, 60)
        self.assertEqual(regressor.max_depth, 18)
        self.assertEqual(regressor.max_features, 0.8)
        self.assertEqual(regressor.min_samples_leaf, 10)
        self.assertEqual(regressor.min_samples_split, 20)
        self.assertEqual(regressor.random_state, 42)
        self.assertEqual(regressor.n_jobs, -1)


if __name__ == "__main__":
    unittest.main()
