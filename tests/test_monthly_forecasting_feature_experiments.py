"""Focused tests for monthly forecasting feature experiments."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.launch_advisor import monthly_forecasting_feature_experiments as experiment
from src.launch_advisor import monthly_forecasting_residual_models as residual
from src.launch_advisor.monthly_forecasting_features import (
    BEHAVIORAL_FEATURES,
    FEATURE_CONFIGURATIONS as SHARED_FEATURE_CONFIGURATIONS,
    MonthlyFeatureResult,
    build_monthly_feature_history,
    build_monthly_features,
)


class _RecordingPipeline:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions, dtype=float)
        self.columns_seen = None

    def predict(self, features):
        self.columns_seen = tuple(features.columns)
        return self.predictions[: len(features)]


def _candidate_comparison(candidate_ids):
    rows = []
    for candidate_id, model_name, val_mae, train_mae in candidate_ids:
        rows.append({
            "candidate_id": candidate_id,
            "feature_configuration": candidate_id.split("__")[0],
            "model_name": model_name,
            "training_mae": train_mae,
            "training_rmse": train_mae + 0.1,
            "training_r2": 0.5,
            "training_median_absolute_error": train_mae,
            "validation_mae": val_mae,
            "validation_rmse": val_mae + 0.2,
            "validation_r2": 0.4,
            "validation_median_absolute_error": val_mae,
            "candidate_error": "",
        })
    return pd.DataFrame(rows)


def _cv_summary(candidate_ids, failed_id=None):
    rows = []
    for candidate_id in candidate_ids:
        failed = candidate_id == failed_id
        rows.append({
            "candidate_id": candidate_id,
            "cv_mae_std": 0.1,
            "cv_total_folds": 3,
            "cv_expected_folds": 3,
            "cv_successful_folds": 2 if failed else 3,
            "cv_failed_folds": 1 if failed else 0,
        })
    return pd.DataFrame(rows)


class MonthlyForecastingFeatureExperimentsTests(unittest.TestCase):
    def test_exact_six_feature_configurations(self):
        expected_names = (
            "core_no_seasonality",
            "core_input_seasonality",
            "core_prediction_seasonality",
            "core_plus_history_no_seasonality",
            "core_plus_history_input_seasonality",
            "core_plus_history_prediction_seasonality",
        )
        self.assertEqual(experiment.FEATURE_CONFIGURATION_NAMES, expected_names)
        self.assertEqual(
            experiment.FEATURE_CONFIGURATIONS["core_no_seasonality"],
            BEHAVIORAL_FEATURES,
        )
        self.assertEqual(
            experiment.FEATURE_CONFIGURATIONS["core_input_seasonality"],
            SHARED_FEATURE_CONFIGURATIONS["core_input_seasonality"],
        )
        self.assertEqual(
            experiment.FEATURE_CONFIGURATIONS["core_prediction_seasonality"],
            SHARED_FEATURE_CONFIGURATIONS["core_prediction_seasonality"],
        )
        for name, columns in experiment.FEATURE_CONFIGURATIONS.items():
            with self.subTest(configuration=name):
                has_input = "input_month_sin" in columns
                has_prediction = "prediction_month_sin" in columns
                self.assertFalse(has_input and has_prediction)
                self.assertNotIn("game_age_months", columns)
                self.assertNotIn("AppID", columns)
                self.assertNotIn("Name", columns)
                self.assertNotIn("Release date", columns)

    def test_input_and_prediction_seasonality_are_distinct(self):
        result = build_monthly_features(
            pd.DataFrame([("Dec-24", 10)], columns=["month", "avg_players"])
        )

        self.assertAlmostEqual(result.features["input_month_sin"], -0.5)
        self.assertAlmostEqual(result.features["input_month_cos"], np.sqrt(3) / 2)
        self.assertAlmostEqual(
            result.features["prediction_month_sin"],
            0.0,
            places=12,
        )
        self.assertAlmostEqual(result.features["prediction_month_cos"], 1.0)

    def test_historical_and_client_feature_construction_are_consistent(self):
        observations = pd.DataFrame(
            [
                ("2024-01", 10),
                ("2024-02", 20),
                ("2024-03", 30),
                ("2024-04", 40),
            ],
            columns=["month", "avg_players"],
        )
        history = build_monthly_feature_history(observations)
        client = build_monthly_features(observations)

        pd.testing.assert_series_equal(
            history.iloc[-1].loc[list(client.features.index)].astype(float),
            client.features,
        )

    def test_four_required_tree_models_use_residual_experiment_parameters(self):
        with patch.object(
            residual,
            "build_candidate_specs",
            return_value=(
                [
                    residual.shared.CandidateSpec(
                        candidate_id="ridge",
                        model_name="Ridge",
                        target_transformation="raw",
                        parameters=(("alpha", 1.0),),
                        scale_features=True,
                    ),
                    residual.shared.CandidateSpec(
                        candidate_id="extra_trees",
                        model_name="Extra Trees",
                        target_transformation="raw",
                        parameters=(("n_estimators", 60),),
                        scale_features=False,
                    ),
                    residual.shared.CandidateSpec(
                        candidate_id="random_forest",
                        model_name="Random Forest",
                        target_transformation="raw",
                        parameters=(("n_estimators", 40),),
                        scale_features=False,
                    ),
                    residual.shared.CandidateSpec(
                        candidate_id="hist",
                        model_name="HistGradientBoosting",
                        target_transformation="raw",
                        parameters=(("max_iter", 100),),
                        scale_features=False,
                    ),
                    residual.shared.CandidateSpec(
                        candidate_id="xgb",
                        model_name="XGBoost",
                        target_transformation="raw",
                        parameters=(("n_estimators", 100),),
                        scale_features=False,
                    ),
                ],
                "available",
            ),
        ):
            specs, status = experiment.build_candidate_specs()

        self.assertEqual(
            {spec.model_name for spec in specs},
            set(experiment.ALLOWED_MODELS),
        )
        self.assertEqual(status, "available")
        self.assertTrue(all(spec.target_transformation == "raw" for spec in specs))
        self.assertTrue(all("residual" not in spec.candidate_id for spec in specs))

    def test_candidate_prediction_is_direct_and_nonnegative(self):
        configuration = "core_no_seasonality"
        features = pd.DataFrame(
            [{column: 1.0 for column in experiment.FEATURE_CONFIGURATIONS[configuration]}]
        )
        pipeline = _RecordingPipeline([-5.0])
        predicted = experiment._predict(pipeline, features, configuration)

        self.assertEqual(predicted.tolist(), [0.0])
        self.assertEqual(
            pipeline.columns_seen,
            experiment.FEATURE_CONFIGURATIONS[configuration],
        )

    def test_candidate_fits_direct_next_month_target(self):
        configuration = "core_no_seasonality"
        features = experiment.FEATURE_CONFIGURATIONS[configuration]
        data = pd.DataFrame({
            "target_avg_players": [101.0, 202.0],
            **{feature: [1.0, 2.0] for feature in features},
        })

        class RecordingFitPipeline:
            def fit(self, X, y):
                self.targets = np.asarray(y, dtype=float)
                return self

        pipeline = RecordingFitPipeline()
        spec = residual.shared.CandidateSpec(
            candidate_id="extra_trees_moderate_direct",
            model_name="Extra Trees",
            target_transformation="raw",
            parameters=(("n_estimators", 1),),
            scale_features=False,
        )
        with patch.object(experiment, "make_candidate_pipeline", return_value=pipeline):
            fitted = experiment.fit_candidate(spec, data, configuration)

        self.assertIs(fitted, pipeline)
        np.testing.assert_array_equal(pipeline.targets, [101.0, 202.0])

    def test_prediction_wrapper_selects_exact_columns_from_shared_client_format(self):
        configuration = "core_prediction_seasonality"
        pipeline = _RecordingPipeline([-1.0, 25.0])
        predictor = experiment.FeatureExperimentPredictor(
            pipeline=pipeline,
            feature_configuration=configuration,
            model_name="Extra Trees",
            training_rows=100,
        )
        client_result = MonthlyFeatureResult(
            input_month=pd.Period("2024-12", freq="M"),
            prediction_month=pd.Period("2025-01", freq="M"),
            total_available_ccu_months=12,
            available_ccu_history_months=12,
            features=pd.Series({
                column: float(index)
                for index, column in enumerate(
                    SHARED_FEATURE_CONFIGURATIONS["core_prediction_seasonality"]
                )
            }).reindex(
                tuple(dict.fromkeys(
                    BEHAVIORAL_FEATURES
                    + ("input_month_sin", "input_month_cos")
                    + ("prediction_month_sin", "prediction_month_cos")
                    + ("available_ccu_history_months", "game_age_months")
                ))
            ),
        )

        predictions = predictor.predict(client_result)
        self.assertEqual(predictions.tolist(), [0.0])
        self.assertEqual(
            pipeline.columns_seen,
            experiment.FEATURE_CONFIGURATIONS[configuration],
        )
        self.assertNotIn("game_age_months", pipeline.columns_seen)

    def test_unknown_game_prediction_requires_no_dataset_or_metadata_lookup(self):
        configuration = "core_plus_history_no_seasonality"
        observations = pd.DataFrame(
            [
                ("2024-01", 10),
                ("2024-02", 20),
                ("2024-03", 30),
                ("2024-04", 40),
                ("2024-05", 50),
                ("2024-06", 60),
            ],
            columns=["month", "avg_players"],
        )
        client_features = build_monthly_features(observations)
        pipeline = _RecordingPipeline([65.0])
        predictor = experiment.FeatureExperimentPredictor(
            pipeline,
            configuration,
            "Random Forest",
            100,
        )

        self.assertEqual(predictor.predict(client_features).tolist(), [65.0])

    def test_chronological_split_checks_alignment_and_uses_target_boundaries(self):
        rows = []
        for target in ("2023-09", "2023-10", "2024-09", "2024-10", "2025-09"):
            target_period = pd.Period(target, freq="M")
            input_period = target_period - 1
            row = {
                "input_month": str(input_period),
                "target_month": target,
                "target_avg_players": 10.0,
                "input_avg_players": 9.0,
            }
            row.update({
                feature: 1.0
                for columns in experiment.FEATURE_CONFIGURATIONS.values()
                for feature in columns
            })
            rows.append(row)
        data = pd.DataFrame(rows)

        splits = experiment.chronological_split(data)
        self.assertEqual(len(splits["training"]), 1)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 2)

        data.loc[0, "input_month"] = "2023-07"
        with self.assertRaisesRegex(ValueError, "exactly one month"):
            experiment.chronological_split(data)

    def test_selection_rejects_failed_cv_and_never_selects_persistence(self):
        good_id = "core_no_seasonality__extra_trees"
        failed_id = "core_input_seasonality__random_forest"
        persistence_id = "persistence__core_no_seasonality"
        comparison = _candidate_comparison([
            (good_id, "Extra Trees", 2.0, 1.5),
            (failed_id, "Random Forest", 0.5, 0.4),
            (persistence_id, "Persistence", 1.0, 1.0),
        ])
        summary = _cv_summary([good_id, failed_id], failed_id=failed_id)

        selected, _, result = experiment.select_best_candidate(
            comparison,
            summary,
        )
        self.assertEqual(selected, good_id)
        self.assertFalse(
            result.loc[result["candidate_id"].eq(failed_id), "selection_eligible"].iloc[0]
        )
        self.assertFalse(
            result.loc[result["candidate_id"].eq(persistence_id), "selected"].iloc[0]
        )

    def test_cv_summary_counts_failed_folds(self):
        rows = []
        for fold, error in ((1, ""), (2, "fit failed"), (3, "")):
            rows.append({
                "candidate_id": "candidate",
                "feature_configuration": "core_no_seasonality",
                "model_name": "Extra Trees",
                "fold": fold,
                "expected_fold_count": 3,
                "mae": 1.0 if not error else np.nan,
                "rmse": 1.0 if not error else np.nan,
                "r2": 0.5 if not error else np.nan,
                "median_absolute_error": 1.0 if not error else np.nan,
                "candidate_error": error,
            })

        summary = experiment.summarize_cross_validation(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(summary["cv_total_folds"], 3)
        self.assertEqual(summary["cv_successful_folds"], 2)
        self.assertEqual(summary["cv_failed_folds"], 1)

    def test_markdown_report_tables_do_not_require_optional_tabulate(self):
        table = pd.DataFrame({"model": ["Extra Trees"], "mae": [1.25]})
        with patch("pandas.DataFrame.to_markdown", side_effect=ImportError):
            rendered = experiment._markdown_table(table)

        self.assertIn("| model | mae |", rendered)
        self.assertIn("| Extra Trees | 1.25 |", rendered)

    def test_cv_fits_only_training_fold_rows(self):
        periods = pd.period_range("2018-01", "2023-09", freq="M")
        data = pd.DataFrame({
            "target_month": periods.astype(str),
            "input_month": (periods - 1).astype(str),
            "input_avg_players": np.arange(len(periods), dtype=float),
            "target_avg_players": np.arange(len(periods), dtype=float) + 1,
        })
        spec = residual.shared.CandidateSpec(
            candidate_id="test_candidate",
            model_name="Extra Trees",
            target_transformation="raw",
            parameters=(("n_estimators", 1),),
            scale_features=False,
        )
        fit_months = []

        def fake_fit(candidate, fold_training, configuration):
            fit_months.append(fold_training["target_month"].max())
            return object()

        with (
            patch.object(experiment, "FEATURE_CONFIGURATION_NAMES", ("core_no_seasonality",)),
            patch.object(experiment, "fit_candidate", side_effect=fake_fit),
            patch.object(experiment, "_predict", return_value=np.ones(1)),
            patch.object(
                experiment.shared,
                "_target_values",
                side_effect=lambda frame: np.ones(len(frame)),
            ),
        ):
            experiment.run_expanding_window_cv(data, [spec], n_splits=3)

        self.assertEqual(len(fit_months), 3)
        self.assertTrue(
            all(pd.Period(month, freq="M") <= pd.Period("2023-09", freq="M")
                for month in fit_months)
        )


if __name__ == "__main__":
    unittest.main()
