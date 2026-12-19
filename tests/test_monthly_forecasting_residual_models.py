"""Focused tests for the separate raw-residual forecasting experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.launch_advisor import monthly_forecasting_models as shared
from src.launch_advisor import monthly_forecasting_residual_models as residual


def _previous_month(month_text):
    return str(pd.Period(month_text, freq="M") - 1)


def _residual_frame(target_months=None):
    if target_months is None:
        target_months = [f"2023-{month:02d}" for month in range(1, 9)]
    rows = []
    for index, target_month in enumerate(target_months):
        input_ccu = float(index * 10)
        row = {
            "AppID": 700 + index,
            "Name": f"Residual {index}",
            "input_month": _previous_month(target_month),
            "target_month": target_month,
            "input_avg_players": input_ccu,
            "target_avg_players": input_ccu + (-25.0 if index == 0 else 5.0),
        }
        for feature_index, feature in enumerate(shared.FEATURE_COLUMNS):
            row[feature] = float(index + feature_index + 1)
        row["lag_1_avg_players"] = (
            np.nan if index == 0 else float(index)
        )
        row["input_avg_players"] = input_ccu
        rows.append(row)
    return pd.DataFrame(rows)


class MonthlyForecastingResidualModelTests(unittest.TestCase):
    def test_residual_calculation_is_target_minus_input(self):
        data = pd.DataFrame({
            "input_avg_players": [10.0, 100.0, 0.0],
            "target_avg_players": [15.0, 80.0, 20.0],
        })

        np.testing.assert_allclose(
            residual.calculate_residual(data),
            [5.0, -20.0, 20.0],
        )

    def test_residual_summary_includes_positive_negative_and_zero(self):
        data = pd.DataFrame({
            "input_avg_players": [10.0, 10.0, 10.0, 10.0],
            "target_avg_players": [15.0, 5.0, 10.0, 12.0],
        })
        residual_values = residual.calculate_residual(data)

        self.assertEqual(int((residual_values > 0).sum()), 2)
        self.assertEqual(int((residual_values < 0).sum()), 1)
        self.assertEqual(int((residual_values == 0).sum()), 1)

    def test_reconstruction_clips_negative_next_month_ccu(self):
        reconstructed = residual.reconstruct_next_month_ccu(
            [100.0, 10.0, 0.0],
            [20.0, -30.0, -5.0],
        )

        np.testing.assert_allclose(reconstructed, [120.0, 0.0, 0.0])

    def test_reconstruction_rejects_length_mismatch_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            residual.reconstruct_next_month_ccu([1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            residual.reconstruct_next_month_ccu([1.0], [np.nan])

    def test_negative_and_extreme_residual_values_are_not_discarded(self):
        values = np.array([-231001.16, -2.0, 0.0, 426446.13])
        residual_values = residual.reconstruct_next_month_ccu(
            np.ones(4),
            values,
        )

        np.testing.assert_allclose(residual_values, [0.0, 0.0, 1.0, 426447.13])

    def test_candidate_count_and_fixed_raw_residual_transform(self):
        candidates, status = residual.build_candidate_specs(
            include_xgboost=False
        )

        self.assertEqual(len(candidates), 4)
        self.assertEqual(
            {candidate.model_name for candidate in candidates},
            {
                "Ridge",
                "Random Forest",
                "Extra Trees",
                "HistGradientBoosting",
            },
        )
        self.assertEqual(
            {candidate.target_transformation for candidate in candidates},
            {"raw"},
        )

    @patch(
        "src.launch_advisor.monthly_forecasting_residual_models."
        "_load_xgboost_regressor"
    )
    def test_xgboost_adds_one_residual_candidate(self, load_xgboost):
        load_xgboost.return_value = (object, "available (3.4.1)")

        candidates, status = residual.build_candidate_specs()

        self.assertEqual(len(candidates), 5)
        self.assertEqual(
            sum(candidate.model_name == "XGBoost" for candidate in candidates),
            1,
        )
        self.assertEqual(status, "available (3.4.1)")

    def test_persistence_is_reconstructed_as_current_ccu(self):
        data = pd.DataFrame({
            "input_avg_players": [5.0, 100.0, np.nan],
        })

        with self.assertRaisesRegex(ValueError, "finite"):
            residual.persistence_predictions(data)
        np.testing.assert_allclose(
            residual.persistence_predictions(data.iloc[:2]),
            [5.0, 100.0],
        )

    def test_chronological_split_and_cv_do_not_use_future_months(self):
        months = [f"2023-{month:02d}" for month in range(1, 9)]
        data = _residual_frame(months)

        splits = shared.chronological_split(data)
        folds = shared.expanding_window_month_folds(
            splits["training"],
            n_splits=2,
        )

        training_end = pd.Period("2023-09", freq="M")
        self.assertEqual(
            splits["training"]["target_month"].min(),
            "2023-01",
        )
        self.assertLessEqual(
            pd.Period(splits["training"]["target_month"].max(), freq="M"),
            training_end,
        )
        for train_indices, validation_indices in folds:
            train_months = data.iloc[
                train_indices
            ]["target_month"].apply(
                lambda value: pd.Period(value, freq="M")
            )
            validation_months = data.iloc[
                validation_indices
            ]["target_month"].apply(
                lambda value: pd.Period(value, freq="M")
            )
            self.assertLess(
                train_months.max(),
                validation_months.min(),
            )

    def test_cv_and_comparison_keep_persistence_as_a_benchmark(self):
        months = [f"2023-{month:02d}" for month in range(1, 9)]
        data = _residual_frame(months)
        spec = shared.CandidateSpec(
            candidate_id="ridge_alpha_1_0_raw_residual",
            model_name="Ridge",
            target_transformation="raw",
            parameters=(("alpha", 1.0),),
            scale_features=True,
        )

        cv = residual.run_expanding_window_cv(
            data.iloc[:6],
            [spec],
            n_splits=2,
        )
        comparison, _, groups, predictions = residual.compare_candidates(
            data.iloc[:4],
            data.iloc[4:6],
            [spec],
        )

        self.assertIn(residual.PERSISTENCE_ID, set(cv["candidate_id"]))
        self.assertIn(residual.PERSISTENCE_ID, set(comparison["candidate_id"]))
        self.assertIn(residual.PERSISTENCE_ID, set(groups["candidate_id"]))
        self.assertNotIn(
            residual.PERSISTENCE_ID,
            set(predictions["candidate_id"]),
        )

    def test_selection_excludes_persistence_and_invalid_candidates(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": residual.PERSISTENCE_ID,
                "model_name": "Persistence",
                "training_mae": 1.0,
                "validation_mae": 2.0,
                "validation_rmse": 3.0,
            },
            {
                "candidate_id": "ridge",
                "model_name": "Ridge",
                "training_mae": 4.0,
                "validation_mae": 5.0,
                "validation_rmse": 6.0,
            },
            {
                "candidate_id": "invalid",
                "model_name": "Extra Trees",
                "training_mae": 1.0,
                "validation_mae": np.nan,
                "validation_rmse": 2.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {
                "candidate_id": residual.PERSISTENCE_ID,
                "cv_mae_std": 0.1,
                "cv_total_folds": 3,
                "cv_successful_folds": 3,
                "cv_failed_folds": 0,
            },
            {
                "candidate_id": "ridge",
                "cv_mae_std": 0.5,
                "cv_total_folds": 3,
                "cv_successful_folds": 3,
                "cv_failed_folds": 0,
            },
            {
                "candidate_id": "invalid",
                "cv_mae_std": 0.2,
                "cv_total_folds": 3,
                "cv_successful_folds": 3,
                "cv_failed_folds": 0,
            },
        ])

        selected_id, _, result = residual.select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        self.assertEqual(selected_id, "ridge")
        invalid = result.loc[result["candidate_id"].eq("invalid")].iloc[0]
        self.assertFalse(invalid["selection_eligible"])

    def test_candidate_with_a_failed_cv_fold_is_not_eligible(self):
        cv_results = pd.DataFrame([
            {
                "candidate_id": "partial",
                "model_name": "Ridge",
                "mae": 4.0,
                "rmse": 5.0,
                "r2": 0.5,
                "median_absolute_error": 3.0,
                "candidate_error": "",
            },
            {
                "candidate_id": "partial",
                "model_name": "Ridge",
                "mae": 3.0,
                "rmse": 4.0,
                "r2": 0.6,
                "median_absolute_error": 2.0,
                "candidate_error": "",
            },
            {
                "candidate_id": "partial",
                "model_name": "Ridge",
                "mae": np.nan,
                "rmse": np.nan,
                "r2": np.nan,
                "median_absolute_error": np.nan,
                "candidate_error": "fold failed",
            },
            {
                "candidate_id": "complete",
                "model_name": "Random Forest",
                "mae": 7.0,
                "rmse": 8.0,
                "r2": 0.4,
                "median_absolute_error": 6.0,
                "candidate_error": "",
            },
            {
                "candidate_id": "complete",
                "model_name": "Random Forest",
                "mae": 8.0,
                "rmse": 9.0,
                "r2": 0.3,
                "median_absolute_error": 7.0,
                "candidate_error": "",
            },
            {
                "candidate_id": "complete",
                "model_name": "Random Forest",
                "mae": 9.0,
                "rmse": 10.0,
                "r2": 0.2,
                "median_absolute_error": 8.0,
                "candidate_error": "",
            },
        ])
        cv_summary = residual.summarize_cross_validation(cv_results)
        comparison = pd.DataFrame([
            {
                "candidate_id": "partial",
                "model_name": "Ridge",
                "training_mae": 1.0,
                "validation_mae": 1.0,
                "validation_rmse": 2.0,
            },
            {
                "candidate_id": "complete",
                "model_name": "Random Forest",
                "training_mae": 8.0,
                "validation_mae": 9.0,
                "validation_rmse": 10.0,
            },
        ])

        selected_id, _, result = residual.select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        partial_summary = cv_summary.loc[
            cv_summary["candidate_id"].eq("partial")
        ].iloc[0]
        partial_result = result.loc[
            result["candidate_id"].eq("partial")
        ].iloc[0]
        self.assertEqual(partial_summary["cv_total_folds"], 3)
        self.assertEqual(partial_summary["cv_successful_folds"], 2)
        self.assertEqual(partial_summary["cv_failed_folds"], 1)
        self.assertEqual(selected_id, "complete")
        self.assertFalse(partial_result["selection_eligible"])
        self.assertIn("not all expected CV folds succeeded", partial_result["selection_reason"])

    def test_selection_ranking_uses_validation_then_rmse_gap_and_cv_std(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "same_mae_higher_rmse",
                "model_name": "Ridge",
                "training_mae": 4.0,
                "validation_mae": 5.0,
                "validation_rmse": 7.0,
            },
            {
                "candidate_id": "same_mae_lower_gap",
                "model_name": "Random Forest",
                "training_mae": 4.5,
                "validation_mae": 5.0,
                "validation_rmse": 6.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {
                "candidate_id": "same_mae_higher_rmse",
                "cv_mae_std": 0.1,
                "cv_total_folds": 3,
                "cv_successful_folds": 3,
                "cv_failed_folds": 0,
            },
            {
                "candidate_id": "same_mae_lower_gap",
                "cv_mae_std": 0.2,
                "cv_total_folds": 3,
                "cv_successful_folds": 3,
                "cv_failed_folds": 0,
            },
        ])

        selected_id, _, _ = residual.select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        self.assertEqual(selected_id, "same_mae_lower_gap")

    def test_retraining_uses_training_plus_validation(self):
        data = _residual_frame([
            "2023-01",
            "2023-02",
            "2023-03",
            "2023-04",
        ])
        spec = shared.CandidateSpec(
            candidate_id="ridge_alpha_1_0_raw_residual",
            model_name="Ridge",
            target_transformation="raw",
            parameters=(("alpha", 1.0),),
            scale_features=True,
        )

        model = residual.retrain_selected_model(
            spec.candidate_id,
            [spec],
            data.iloc[:3],
            data.iloc[3:],
        )

        self.assertEqual(model.training_rows_, 4)
        predictions = model.predict(data.iloc[3:])
        self.assertEqual(len(predictions), 1)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions >= 0).all())

    def test_persistence_is_retrained_as_benchmark_only(self):
        data = _residual_frame(["2023-01", "2023-02"])

        model = residual.retrain_selected_model(
            residual.PERSISTENCE_ID,
            [],
            data.iloc[:1],
            data.iloc[1:],
        )

        self.assertIsNone(model.pipeline)
        np.testing.assert_allclose(
            model.predict(data.iloc[1:]),
            [10.0],
        )

    def test_residual_feature_selection_has_no_target_or_identifier_leakage(self):
        data = _residual_frame()

        features = shared.select_feature_matrix(data)

        self.assertEqual(tuple(features.columns), residual.FEATURE_COLUMNS)
        for excluded in (
            "AppID",
            "Name",
            "target_month",
            "target_avg_players",
            "input_before_release_month",
            "Release date",
            "Genres",
            "Categories",
        ):
            self.assertNotIn(excluded, features.columns)

    def test_ccu_group_boundaries_are_reused_for_residual_results(self):
        groups = shared.group_metrics(
            [3.93, 3.94, 31.86, 31.87],
            [3.93, 3.94, 31.86, 31.87],
            "ridge",
            "Ridge",
            "Validation",
        )

        self.assertEqual(
            [(row["ccu_group"], row["row_count"]) for row in groups],
            [("Low", 1), ("Medium", 2), ("High", 1)],
        )

    def test_residual_output_directories_are_separate_from_existing_runs(self):
        self.assertEqual(
            residual.REPORT_DIR.name,
            "monthly_forecasting_residual_models",
        )
        self.assertEqual(
            residual.MODEL_DIR.name,
            "monthly_forecasting_residual",
        )
        self.assertNotEqual(residual.REPORT_DIR, shared.ML_ONLY_REPORT_DIR)
        self.assertNotEqual(residual.REPORT_DIR, shared.REPORT_DIR)
        self.assertNotEqual(residual.MODEL_DIR, shared.ML_ONLY_MODEL_DIR)
        self.assertNotEqual(residual.MODEL_DIR, shared.MODEL_DIR)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old_report = root / "old-report"
            old_model = root / "old-model"
            old_report.mkdir()
            old_model.mkdir()
            (old_report / "keep.txt").write_text("report", encoding="utf-8")
            (old_model / "keep.txt").write_text("model", encoding="utf-8")
            shared._safe_output_directories(
                root / "new-report",
                root / "new-model",
            )
            self.assertEqual(
                (old_report / "keep.txt").read_text(encoding="utf-8"),
                "report",
            )
            self.assertEqual(
                (old_model / "keep.txt").read_text(encoding="utf-8"),
                "model",
            )


if __name__ == "__main__":
    unittest.main()
