"""Focused tests for monthly forecasting model utilities."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.launch_advisor.monthly_forecasting_models import (
    CandidateSpec,
    FEATURE_COLUMNS,
    ML_ONLY_MODEL_DIR,
    ML_ONLY_REPORT_DIR,
    MODEL_DIR,
    PERSISTENCE_ID,
    REPORT_DIR,
    assign_ccu_groups,
    build_candidate_specs,
    build_preprocessor,
    calculate_metrics,
    compare_candidates,
    chronological_split,
    expanding_window_month_folds,
    inverse_target_predictions,
    persistence_predictions,
    retrain_selected_model,
    run_expanding_window_cv,
    select_best_candidate,
    select_best_ml_candidate,
    select_feature_matrix,
    transform_targets,
    _safe_output_directories,
)


def _previous_month(month_text):
    return str(pd.Period(month_text, freq="M") - 1)


def _model_frame(target_months=None):
    if target_months is None:
        target_months = [
            "2023-09",
            "2023-10",
            "2024-09",
            "2024-10",
            "2025-09",
        ]
    rows = []
    for row_number, target_month in enumerate(target_months):
        row = {
            "AppID": 100 + row_number,
            "Name": f"Game {row_number}",
            "input_month": _previous_month(target_month),
            "target_month": target_month,
            "target_avg_players": float(row_number * 10),
        }
        for feature_number, feature in enumerate(FEATURE_COLUMNS):
            row[feature] = float(row_number + feature_number + 1)
        row["input_avg_players"] = float(row_number + 1)
        row["lag_1_avg_players"] = (
            np.nan if row_number == 0 else float(row_number)
        )
        rows.append(row)
    return pd.DataFrame(rows)


class MonthlyForecastingModelTests(unittest.TestCase):
    def test_chronological_split_uses_target_month_boundaries(self):
        data = _model_frame()

        splits = chronological_split(data)

        self.assertEqual(len(splits["training"]), 1)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 2)
        self.assertEqual(
            splits["training"]["target_month"].max(),
            "2023-09",
        )
        self.assertEqual(
            splits["validation"]["target_month"].min(),
            "2023-10",
        )
        self.assertEqual(
            splits["validation"]["target_month"].max(),
            "2024-09",
        )
        self.assertEqual(splits["test"]["target_month"].min(), "2024-10")
        self.assertEqual(splits["test"]["target_month"].max(), "2025-09")

    def test_split_rejects_misaligned_month_pairs(self):
        data = _model_frame()
        data.loc[0, "target_month"] = "2023-10"

        with self.assertRaisesRegex(ValueError, "exactly one calendar month"):
            chronological_split(data)

    def test_expanding_folds_are_ordered_by_unique_target_month(self):
        months = [f"2023-{month:02d}" for month in range(1, 9)]
        repeated_months = [month for month in months for _ in range(2)]
        training_data = _model_frame(repeated_months)

        first_folds = expanding_window_month_folds(training_data, n_splits=3)
        second_folds = expanding_window_month_folds(training_data, n_splits=3)
        months_in_validation_folds = []

        self.assertEqual(len(first_folds), 3)
        for (train_indices, validation_indices), (
            second_train_indices,
            second_validation_indices,
        ) in zip(first_folds, second_folds):
            train_months = set(
                training_data.iloc[train_indices]["target_month"]
            )
            validation_months = set(
                training_data.iloc[validation_indices]["target_month"]
            )
            months_in_validation_folds.extend(validation_months)
            self.assertTrue(train_months)
            self.assertTrue(validation_months)
            self.assertLess(max(train_months), min(validation_months))
            self.assertTrue(train_months.isdisjoint(validation_months))
            np.testing.assert_array_equal(train_indices, second_train_indices)
            np.testing.assert_array_equal(
                validation_indices,
                second_validation_indices,
            )

        self.assertEqual(
            len(months_in_validation_folds),
            len(set(months_in_validation_folds)),
        )

    def test_feature_selection_excludes_identifiers_and_targets(self):
        data = _model_frame()

        features = select_feature_matrix(data)

        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        self.assertNotIn("AppID", features.columns)
        self.assertNotIn("Name", features.columns)
        self.assertNotIn("target_month", features.columns)
        self.assertNotIn("target_avg_players", features.columns)
        self.assertNotIn("game_age_months", features.columns)
        self.assertNotIn("release_year", features.columns)

    def test_preprocessing_fits_medians_on_training_features_only(self):
        training = pd.DataFrame({
            feature: [1.0, 3.0]
            for feature in FEATURE_COLUMNS
        })
        training.loc[0, "lag_1_avg_players"] = np.nan
        validation = pd.DataFrame({
            feature: [100.0]
            for feature in FEATURE_COLUMNS
        })
        preprocessor = build_preprocessor(scale_features=False)

        preprocessor.fit(training)
        imputer = preprocessor.named_steps["imputer"]
        transformed_validation = preprocessor.transform(validation)

        input_index = FEATURE_COLUMNS.index("input_avg_players")
        self.assertEqual(imputer.statistics_[input_index], 2.0)
        self.assertEqual(
            transformed_validation[0, input_index],
            100.0,
        )
        self.assertTrue(np.isfinite(transformed_validation).all())

    def test_target_transformations_and_log_prediction_clipping(self):
        raw_targets = np.array([0.0, 2.0, 10.0])

        np.testing.assert_allclose(
            transform_targets(raw_targets, "raw"),
            raw_targets,
        )
        np.testing.assert_allclose(
            transform_targets(raw_targets, "log1p"),
            np.log1p(raw_targets),
        )
        np.testing.assert_allclose(
            inverse_target_predictions([-0.5, np.log1p(2.0)], "log1p"),
            [0.0, 2.0],
        )
        self.assertLess(
            inverse_target_predictions([-2.0], "raw")[0],
            0.0,
        )

    def test_persistence_predicts_current_input_average(self):
        data = _model_frame()

        predictions = persistence_predictions(data)

        np.testing.assert_array_equal(
            predictions,
            data["input_avg_players"].to_numpy(),
        )

    def test_evaluation_metrics_use_original_scale_values(self):
        metrics = calculate_metrics([1.0, 2.0], [2.0, 2.0])

        self.assertEqual(metrics["mae"], 0.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(0.5))
        self.assertEqual(metrics["r2"], -1.0)
        self.assertEqual(metrics["median_absolute_error"], 0.5)

    def test_ccu_group_boundaries_are_fixed_and_inclusive(self):
        groups = assign_ccu_groups(
            pd.Series([0.0, 3.93, 3.94, 31.86, 31.87, np.nan])
        )

        self.assertEqual(
            groups.iloc[:5].tolist(),
            ["Low", "Low", "Medium", "Medium", "High"],
        )
        self.assertTrue(pd.isna(groups.iloc[5]))

    def test_selection_uses_validation_and_group_performance_not_test_scores(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": PERSISTENCE_ID,
                "model_name": "Persistence",
                "training_mae": 8.0,
                "validation_mae": 10.0,
                "validation_rmse": 12.0,
                "test_mae": 100.0,
            },
            {
                "candidate_id": "candidate_good",
                "model_name": "Ridge",
                "training_mae": 5.0,
                "validation_mae": 8.0,
                "validation_rmse": 11.0,
                "test_mae": 1000.0,
            },
            {
                "candidate_id": "candidate_bad_group",
                "model_name": "Random Forest",
                "training_mae": 4.0,
                "validation_mae": 6.0,
                "validation_rmse": 9.0,
                "test_mae": 0.0,
            },
        ])
        groups = []
        group_errors = {
            PERSISTENCE_ID: [1.0, 5.0, 20.0],
            "candidate_good": [0.9, 4.0, 19.0],
            "candidate_bad_group": [0.5, 4.0, 21.0],
        }
        for candidate_id, errors in group_errors.items():
            for group, error in zip(("Low", "Medium", "High"), errors):
                groups.append({
                    "candidate_id": candidate_id,
                    "split": "Validation",
                    "ccu_group": group,
                    "mae": error,
                })
        cv_summary = pd.DataFrame([
            {"candidate_id": PERSISTENCE_ID, "cv_mae_std": 1.0},
            {"candidate_id": "candidate_good", "cv_mae_std": 0.5},
            {"candidate_id": "candidate_bad_group", "cv_mae_std": 0.2},
        ])

        selected_id, _, result = select_best_candidate(
            comparison,
            pd.DataFrame(groups),
            cv_summary,
        )

        self.assertEqual(selected_id, "candidate_good")
        selected_row = result.loc[result["selected"]].iloc[0]
        self.assertEqual(selected_row["candidate_id"], "candidate_good")
        self.assertFalse(
            result.loc[
                result["candidate_id"].eq("candidate_bad_group"),
                "selection_eligible",
            ].iloc[0]
        )

    def test_final_model_retraining_uses_training_plus_validation_rows(self):
        data = _model_frame([
            "2023-01",
            "2023-02",
            "2023-03",
            "2023-04",
        ])
        training = data.iloc[:3].copy()
        validation = data.iloc[3:].copy()
        spec = CandidateSpec(
            candidate_id="linear_regression_default_raw",
            model_name="Linear Regression",
            target_transformation="raw",
            parameters=(),
            scale_features=True,
        )

        final_model = retrain_selected_model(
            spec.candidate_id,
            [spec],
            training,
            validation,
        )

        self.assertEqual(final_model.training_rows_, len(training) + len(validation))
        self.assertEqual(len(final_model.predict(validation)), len(validation))

    def test_persistence_retraining_keeps_the_baseline_predictor(self):
        data = _model_frame(["2023-01", "2023-02"])

        final_model = retrain_selected_model(
            PERSISTENCE_ID,
            [],
            data.iloc[:1],
            data.iloc[1:],
        )

        self.assertIsNone(final_model.pipeline)
        self.assertEqual(final_model.training_rows_, len(data))
        np.testing.assert_array_equal(
            final_model.predict(data),
            data["input_avg_players"].to_numpy(),
        )

    def test_split_and_feature_selection_do_not_modify_the_input(self):
        data = _model_frame()
        original = data.copy(deep=True)

        chronological_split(data)
        select_feature_matrix(data)

        assert_frame_equal(data, original)

    def test_ml_candidates_exclude_persistence_and_have_expected_counts(self):
        without_xgboost, status = build_candidate_specs(include_xgboost=False)

        self.assertEqual(len(without_xgboost), 8)
        self.assertEqual(
            {spec.model_name for spec in without_xgboost},
            {
                "Linear Regression",
                "Ridge",
                "Random Forest",
                "HistGradientBoosting",
            },
        )
        self.assertNotIn(PERSISTENCE_ID, {
            spec.candidate_id for spec in without_xgboost
        })
        self.assertEqual(
            {spec.target_transformation for spec in without_xgboost},
            {"raw", "log1p"},
        )
        ridge_specs = [spec for spec in without_xgboost if spec.model_name == "Ridge"]
        self.assertEqual(
            {spec.parameter_dict["alpha"] for spec in ridge_specs},
            {1.0},
        )
        self.assertEqual(status, "not tested by request")

    @patch("src.launch_advisor.monthly_forecasting_models._load_xgboost_regressor")
    def test_ml_candidate_count_includes_xgboost_only_when_available(
        self,
        load_xgboost,
    ):
        load_xgboost.return_value = (object, "available")

        candidates, status = build_candidate_specs()

        self.assertEqual(len(candidates), 10)
        self.assertEqual(
            sum(spec.model_name == "XGBoost" for spec in candidates),
            2,
        )
        self.assertEqual(status, "available")

    def test_ml_cv_and_comparison_do_not_add_persistence_rows(self):
        months = [f"2023-{month:02d}" for month in range(1, 7)]
        data = _model_frame(months)
        training = data.iloc[:4].copy()
        validation = data.iloc[4:].copy()
        spec = CandidateSpec(
            candidate_id="linear_regression_default_raw",
            model_name="Linear Regression",
            target_transformation="raw",
            parameters=(),
            scale_features=True,
        )

        cv_results = run_expanding_window_cv(
            training,
            [spec],
            n_splits=2,
            include_persistence=False,
        )
        comparison, _, group_metrics, predictions = compare_candidates(
            training,
            validation,
            [spec],
            include_persistence=False,
        )

        self.assertEqual(set(cv_results["candidate_id"]), {spec.candidate_id})
        self.assertEqual(set(comparison["candidate_id"]), {spec.candidate_id})
        self.assertEqual(set(group_metrics["candidate_id"]), {spec.candidate_id})
        self.assertEqual(set(predictions["candidate_id"]), {spec.candidate_id})

    def test_ml_selection_uses_validation_metrics_not_test_or_group_metrics(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "best_validation",
                "model_name": "Ridge",
                "training_mae": 3.0,
                "validation_mae": 4.0,
                "validation_rmse": 8.0,
                "test_mae": 1000.0,
            },
            {
                "candidate_id": "best_test",
                "model_name": "Random Forest",
                "training_mae": 2.0,
                "validation_mae": 5.0,
                "validation_rmse": 7.0,
                "test_mae": 0.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {"candidate_id": "best_validation", "cv_mae_std": 0.4},
            {"candidate_id": "best_test", "cv_mae_std": 0.3},
        ])
        group_metrics = pd.DataFrame([{
            "candidate_id": "best_validation",
            "split": "Validation",
            "ccu_group": "High",
            "mae": 100.0,
        }])

        selected_id, _, result = select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        self.assertEqual(selected_id, "best_validation")
        self.assertTrue(result.loc[
            result["candidate_id"].eq("best_validation"),
            "selected",
        ].iloc[0])
        self.assertEqual(len(group_metrics), 1)

    def test_ml_selection_applies_documented_tie_breaking_order(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "higher_rmse",
                "model_name": "Linear Regression",
                "training_mae": 4.0,
                "validation_mae": 4.0,
                "validation_rmse": 7.0,
            },
            {
                "candidate_id": "higher_gap",
                "model_name": "Ridge",
                "training_mae": 2.5,
                "validation_mae": 4.0,
                "validation_rmse": 6.0,
            },
            {
                "candidate_id": "lower_gap",
                "model_name": "Random Forest",
                "training_mae": 3.5,
                "validation_mae": 4.0,
                "validation_rmse": 6.0,
            },
            {
                "candidate_id": "lower_cv_std",
                "model_name": "HistGradientBoosting",
                "training_mae": 3.5,
                "validation_mae": 4.0,
                "validation_rmse": 6.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {"candidate_id": "higher_rmse", "cv_mae_std": 0.1},
            {"candidate_id": "higher_gap", "cv_mae_std": 0.0},
            {"candidate_id": "lower_gap", "cv_mae_std": 0.5},
            {"candidate_id": "lower_cv_std", "cv_mae_std": 0.2},
        ])

        selected_id, _, _ = select_best_ml_candidate(comparison, cv_summary)

        self.assertEqual(selected_id, "lower_cv_std")

    def test_ml_selection_excludes_candidates_with_non_finite_metrics(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "valid",
                "model_name": "Ridge",
                "training_mae": 3.0,
                "validation_mae": 4.0,
                "validation_rmse": 6.0,
            },
            {
                "candidate_id": "invalid",
                "model_name": "Random Forest",
                "training_mae": 2.0,
                "validation_mae": np.nan,
                "validation_rmse": 5.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {"candidate_id": "valid", "cv_mae_std": 0.5},
            {"candidate_id": "invalid", "cv_mae_std": 0.2},
        ])

        selected_id, _, result = select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        invalid_row = result.loc[result["candidate_id"].eq("invalid")].iloc[0]
        self.assertEqual(selected_id, "valid")
        self.assertFalse(invalid_row["selection_eligible"])
        self.assertIn("validation_mae", invalid_row["selection_reason"])

    def test_ml_only_output_paths_are_separate_and_do_not_touch_old_outputs(self):
        self.assertEqual(ML_ONLY_REPORT_DIR.name, "monthly_forecasting_models_ml_only")
        self.assertEqual(ML_ONLY_MODEL_DIR.name, "monthly_forecasting_ml_only")
        self.assertNotEqual(ML_ONLY_REPORT_DIR, REPORT_DIR)
        self.assertNotEqual(ML_ONLY_MODEL_DIR, MODEL_DIR)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old_report = root / REPORT_DIR.name
            old_model = root / MODEL_DIR.name
            old_report.mkdir()
            old_model.mkdir()
            report_marker = old_report / "existing-report.txt"
            model_marker = old_model / "existing-model.txt"
            report_marker.write_text("keep report", encoding="utf-8")
            model_marker.write_text("keep model", encoding="utf-8")

            _safe_output_directories(
                root / ML_ONLY_REPORT_DIR.name,
                root / ML_ONLY_MODEL_DIR.name,
            )

            self.assertEqual(report_marker.read_text(encoding="utf-8"), "keep report")
            self.assertEqual(model_marker.read_text(encoding="utf-8"), "keep model")


if __name__ == "__main__":
    unittest.main()
