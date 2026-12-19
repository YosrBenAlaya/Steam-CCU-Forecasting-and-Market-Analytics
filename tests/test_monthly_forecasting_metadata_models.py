"""Focused tests for the separate metadata-enhanced forecasting experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from src.launch_advisor import monthly_forecasting_models as shared
from src.launch_advisor import monthly_forecasting_metadata_models as metadata


def _previous_month(month_text):
    return str(pd.Period(month_text, freq="M") - 1)


def _metadata_frame(target_months=None):
    if target_months is None:
        target_months = [f"2023-{month:02d}" for month in range(1, 9)]
    rows = []
    for row_number, target_month in enumerate(target_months):
        row = {
            "AppID": 500 + row_number,
            "Name": f"Sample {row_number}",
            "input_month": _previous_month(target_month),
            "target_month": target_month,
            "target_avg_players": float(row_number * 10),
            "Genres": (
                f"Genre {row_number}, Shared"
                if row_number not in (2, 5)
                else np.nan
            ),
            "Categories": (
                f"Category {row_number}, Shared Category"
                if row_number != 3
                else None
            ),
            "Price": 0.0 if row_number == 0 else float(row_number * 5),
            "Windows": True if row_number != 1 else None,
            "Mac": row_number % 2 == 0,
            "Linux": False if row_number != 4 else np.nan,
            "Required age": 0.0 if row_number == 0 else 13.0,
            "game_age_months": -2.0 if row_number == 0 else float(row_number),
        }
        for feature_number, feature in enumerate(shared.FEATURE_COLUMNS):
            row[feature] = float(row_number + feature_number + 1)
        row["input_avg_players"] = float(row_number + 1)
        rows.append(row)
    return pd.DataFrame(rows)


def _split_audit_frame():
    rows = []
    for split_name, bounds in shared.SPLIT_BOUNDS.items():
        rows.append({
            "split": split_name,
            "target_month_start": bounds[0],
            "target_month_end": bounds[1],
            "actual_rows": shared.SPLIT_EXPECTED_COUNTS[split_name],
        })
    return pd.DataFrame(rows)


class MonthlyForecastingMetadataModelTests(unittest.TestCase):
    def test_multilabel_parser_trims_whitespace_and_removes_duplicates(self):
        self.assertEqual(
            metadata.parse_multilabel_value(" Action, Indie ,Action ,, "),
            ["Action", "Indie"],
        )
        self.assertEqual(metadata.parse_multilabel_value(None), [])
        self.assertEqual(metadata.parse_multilabel_value("  "), [])

    def test_multilabel_encoder_handles_missing_and_unknown_labels(self):
        training = pd.DataFrame({
            "Genres": ["Action, Indie", None],
            "Categories": ["Online PvP, PvP", "Single-player"],
        })
        encoder = metadata.MultiLabelIndicatorEncoder().fit(training)
        validation = pd.DataFrame({
            "Genres": [" Action, Future Genre ", None],
            "Categories": ["Future Category", "PvP"],
        })

        encoded = encoder.transform(validation)
        feature_names = encoder.get_feature_names_out().tolist()

        self.assertTrue(issparse(encoded))
        self.assertIn("Genres=Action", feature_names)
        self.assertIn("Genres__missing", feature_names)
        self.assertNotIn("Genres=Future Genre", feature_names)
        self.assertNotIn("Categories=Future Category", feature_names)
        self.assertEqual(encoded[0, feature_names.index("Genres=Action")], 1)
        self.assertEqual(encoded[0].sum(), 1)
        self.assertEqual(
            encoded[1, feature_names.index("Genres__missing")],
            1,
        )

    def test_platform_conversion_preserves_missing_values(self):
        values = pd.DataFrame({
            "Windows": [True, False, None, "true", "false"],
            "Mac": [False, True, np.nan, "0", "1"],
            "Linux": [True, False, None, "1", "0"],
        })

        converted = metadata.PlatformBooleanEncoder().fit_transform(values)

        np.testing.assert_array_equal(
            converted[[0, 1, 3, 4], 0],
            [1.0, 0.0, 1.0, 0.0],
        )
        self.assertTrue(np.isnan(converted[2]).all())

    def test_feature_selection_preserves_zero_price_and_negative_game_age(self):
        data = _metadata_frame()

        features = metadata.select_metadata_features(data)

        self.assertEqual(features.loc[0, "Price"], 0.0)
        self.assertEqual(features.loc[0, "game_age_months"], -2.0)
        self.assertTrue(pd.isna(features.loc[1, "Windows"]))
        self.assertEqual(features.loc[0, "Windows"], 1.0)

    def test_feature_selection_excludes_targets_identifiers_and_disallowed_metadata(self):
        data = _metadata_frame()

        features = metadata.select_metadata_features(data)

        self.assertEqual(tuple(features.columns), metadata.MODEL_FEATURES)
        for excluded in (
            "AppID",
            "Name",
            "target_month",
            "target_avg_players",
            "Developers",
            "Publishers",
            "Supported languages",
            "Full audio languages",
            "first_observed_month",
            "Release date",
            "metadata_match",
            "input_before_release_month",
        ):
            self.assertNotIn(excluded, features.columns)

    def test_validation_vocabulary_is_not_learned_by_preprocessor(self):
        data = _metadata_frame([
            "2023-01",
            "2023-02",
            "2023-03",
            "2023-04",
            "2023-05",
            "2023-06",
        ])
        training = data.iloc[:4]
        validation = data.iloc[4:].copy()
        validation.loc[:, "Genres"] = ["Future A", "Future B"]
        preprocessor = metadata.build_preprocessor("Ridge")

        preprocessor.fit(metadata.select_metadata_features(training))
        encoded_validation = preprocessor.transform(
            metadata.select_metadata_features(validation)
        )
        encoder = preprocessor.named_transformers_[
            "multilabel"
        ].named_steps["encode"]

        training_genres = set(encoder.classes_by_column_[0])
        self.assertNotIn("Future A", training_genres)
        self.assertNotIn("Future B", training_genres)
        self.assertEqual(encoded_validation.shape[0], len(validation))

    def test_each_cv_fold_fits_its_own_metadata_vocabulary(self):
        months = [f"2023-{month:02d}" for month in range(1, 9)]
        training = _metadata_frame(months)
        training.loc[:, "Genres"] = [f"Fold Genre {i}" for i in range(8)]
        folds = shared.expanding_window_month_folds(training, n_splits=2)

        for train_indices, validation_indices in folds:
            fold_train = training.iloc[train_indices]
            fold_validation = training.iloc[validation_indices]
            preprocessor = metadata.build_preprocessor("Ridge")
            preprocessor.fit(metadata.select_metadata_features(fold_train))
            encoder = preprocessor.named_transformers_[
                "multilabel"
            ].named_steps["encode"]
            learned = set(encoder.classes_by_column_[0])
            held_out_labels = {
                label
                for value in fold_validation["Genres"]
                for label in metadata.parse_multilabel_value(value)
            }
            self.assertTrue(learned.isdisjoint(held_out_labels))

    def test_hist_gradient_preprocessor_reduces_sparse_categories(self):
        data = _metadata_frame()
        preprocessor = metadata.build_preprocessor("HistGradientBoosting")

        transformed = preprocessor.fit_transform(
            metadata.select_metadata_features(data)
        )

        self.assertFalse(issparse(transformed))
        reducer = preprocessor.named_transformers_[
            "multilabel"
        ].named_steps["reduce"]
        self.assertLessEqual(reducer.n_components_, 32)
        self.assertEqual(transformed.shape[0], len(data))

    def test_available_model_pipelines_fit_and_predict_on_sparse_metadata(self):
        data = _metadata_frame()
        candidates, _ = metadata.build_candidate_specs(include_xgboost=False)
        raw_specs = [
            next(
                spec for spec in candidates
                if spec.model_name == model_name
                and spec.target_transformation == "raw"
            )
            for model_name in (
                "Ridge",
                "Random Forest",
                "Extra Trees",
                "HistGradientBoosting",
            )
        ]

        for spec in raw_specs:
            with self.subTest(model=spec.model_name):
                pipeline = metadata.fit_candidate(spec, data.iloc[:6])
                predictions = metadata.predict_candidate(
                    pipeline,
                    data.iloc[6:],
                    spec.target_transformation,
                )
                self.assertEqual(len(predictions), 2)
                self.assertTrue(np.isfinite(predictions).all())
                self.assertTrue((predictions >= 0).all())
                if spec.model_name == "Random Forest":
                    predictor = metadata.MetadataForecastingPredictor(
                        pipeline,
                        spec.target_transformation,
                        spec.model_name,
                        6,
                    )
                    importance = metadata.feature_importance_table(predictor)
                    self.assertFalse(importance.empty)

    def test_target_transforms_return_finite_nonnegative_original_scale_values(self):
        targets = np.array([0.0, 2.0, 100.0])

        np.testing.assert_allclose(
            shared.transform_targets(targets, "raw"),
            targets,
        )
        np.testing.assert_allclose(
            shared.transform_targets(targets, "log1p"),
            np.log1p(targets),
        )
        np.testing.assert_allclose(
            metadata.inverse_target_predictions([-1.0, np.log1p(2.0)], "log1p"),
            [0.0, 2.0],
        )
        np.testing.assert_array_equal(
            metadata.inverse_target_predictions([-2.0, 3.0], "raw"),
            [0.0, 3.0],
        )

    def test_candidate_configurations_are_fixed_and_counted_by_xgboost_availability(self):
        without_xgboost, status = metadata.build_candidate_specs(
            include_xgboost=False
        )

        self.assertEqual(len(without_xgboost), 8)
        self.assertEqual(
            {spec.model_name for spec in without_xgboost},
            {
                "Ridge",
                "Random Forest",
                "Extra Trees",
                "HistGradientBoosting",
            },
        )
        self.assertEqual(
            {spec.target_transformation for spec in without_xgboost},
            {"raw", "log1p"},
        )
        forest = next(
            spec for spec in without_xgboost
            if spec.model_name == "Random Forest"
        )
        self.assertEqual(forest.parameter_dict["max_depth"], 18)
        self.assertEqual(forest.parameter_dict["max_features"], 0.8)
        self.assertEqual(forest.parameter_dict["min_samples_leaf"], 10)
        self.assertEqual(forest.parameter_dict["min_samples_split"], 20)
        self.assertEqual(forest.parameter_dict["n_estimators"], 40)
        self.assertEqual(status, "not checked")

    @patch(
        "src.launch_advisor.monthly_forecasting_metadata_models."
        "_load_xgboost_regressor"
    )
    def test_xgboost_adds_two_candidates_when_available(self, load_xgboost):
        load_xgboost.return_value = (object, "available (3.4.1)")

        candidates, status = metadata.build_candidate_specs()

        self.assertEqual(len(candidates), 10)
        self.assertEqual(
            sum(spec.model_name == "XGBoost" for spec in candidates),
            2,
        )
        self.assertEqual(status, "available (3.4.1)")

    def test_chronological_split_reuses_existing_boundaries(self):
        data = _metadata_frame([
            "2023-09",
            "2023-10",
            "2024-09",
            "2024-10",
            "2025-09",
        ])

        splits = shared.chronological_split(data)

        self.assertEqual(
            splits["training"]["target_month"].tolist(),
            ["2023-09"],
        )
        self.assertEqual(
            splits["validation"]["target_month"].tolist(),
            ["2023-10", "2024-09"],
        )
        self.assertEqual(
            splits["test"]["target_month"].tolist(),
            ["2024-10", "2025-09"],
        )

    def test_model_selection_uses_validation_only_and_does_not_gate_groups(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "validation_winner",
                "model_name": "Ridge",
                "training_mae": 3.0,
                "validation_mae": 4.0,
                "validation_rmse": 6.0,
                "test_mae": 1000.0,
            },
            {
                "candidate_id": "test_winner",
                "model_name": "Random Forest",
                "training_mae": 2.0,
                "validation_mae": 5.0,
                "validation_rmse": 7.0,
                "test_mae": 0.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {"candidate_id": "validation_winner", "cv_mae_std": 0.4},
            {"candidate_id": "test_winner", "cv_mae_std": 0.2},
        ])
        selected_id, _, _ = shared.select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        self.assertEqual(selected_id, "validation_winner")

    def test_test_targets_are_read_only_after_metadata_model_selection(self):
        data = _metadata_frame([
            "2023-01",
            "2023-02",
            "2023-03",
            "2023-04",
            "2023-05",
            "2023-06",
        ])
        splits = {
            "training": data.iloc[:3].copy(),
            "validation": data.iloc[3:5].copy(),
            "test": data.iloc[5:].copy(),
        }
        spec = shared.CandidateSpec(
            candidate_id="ridge_alpha_1_0_raw",
            model_name="Ridge",
            target_transformation="raw",
            parameters=(("alpha", 1.0),),
            scale_features=True,
        )
        comparison = pd.DataFrame([{
            "candidate_id": spec.candidate_id,
            "model_name": spec.model_name,
            "training_mae": 1.0,
            "validation_mae": 2.0,
            "validation_rmse": 3.0,
        }])
        cv_summary = pd.DataFrame([{
            "candidate_id": spec.candidate_id,
            "cv_mae_std": 0.5,
        }])
        validation_predictions = metadata._prediction_frame(
            splits["validation"],
            np.array([30.0, 40.0]),
            np.array([31.0, 41.0]),
            spec,
        )
        events = []
        original_selector = shared.select_best_ml_candidate

        def select_and_record(*args):
            events.append("select")
            return original_selector(*args)

        def read_targets(frame):
            events.append("read_test_targets")
            return frame["target_avg_players"].to_numpy(dtype=float)

        def predict_test(self, frame):
            events.append("predict_test")
            return np.full(len(frame), 50.0)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with (
                patch.object(metadata.pd, "read_csv", return_value=data),
                patch.object(
                    metadata.shared,
                    "chronological_split",
                    return_value=splits,
                ),
                patch.object(
                    metadata,
                    "build_candidate_specs",
                    return_value=([spec], "not checked"),
                ),
                patch.object(
                    metadata,
                    "run_expanding_window_cv",
                    return_value=pd.DataFrame(),
                ),
                patch.object(
                    metadata,
                    "summarize_cross_validation",
                    return_value=cv_summary,
                ),
                patch.object(
                    metadata,
                    "compare_candidates",
                    return_value=(
                        comparison,
                        pd.DataFrame(),
                        pd.DataFrame(),
                        validation_predictions,
                    ),
                ),
                patch.object(
                    metadata.shared,
                    "select_best_ml_candidate",
                    side_effect=select_and_record,
                ),
                patch.object(
                    metadata,
                    "retrain_selected_model",
                    side_effect=lambda *args: metadata.MetadataForecastingPredictor(
                        pipeline=None,
                        target_transformation="raw",
                        model_name="Ridge",
                        training_rows=5,
                    ),
                ),
                patch.object(
                    metadata.MetadataForecastingPredictor,
                    "predict",
                    predict_test,
                ),
                patch.object(
                    metadata.shared,
                    "_target_values",
                    side_effect=read_targets,
                ),
                patch.object(
                    metadata.shared,
                    "_split_audit",
                    return_value=_split_audit_frame(),
                ),
                patch.object(metadata, "_group_metrics", return_value=[]),
                patch.object(
                    metadata,
                    "feature_importance_table",
                    return_value=pd.DataFrame(),
                ),
                patch.object(
                    metadata,
                    "preprocessing_audit",
                    return_value=pd.DataFrame(),
                ),
                patch.object(
                    metadata,
                    "_experiment_comparison",
                    return_value=pd.DataFrame(),
                ),
                patch.object(metadata, "_save_figures"),
                patch.object(metadata, "_write_report"),
                patch.object(metadata.joblib, "dump"),
            ):
                metadata.run_monthly_forecasting_metadata_models(
                    dataset_path=root / "input.csv",
                    report_dir=root / "reports",
                    model_dir=root / "model",
                )

        self.assertLess(events.index("select"), events.index("read_test_targets"))
        self.assertLess(
            events.index("select"),
            events.index("predict_test"),
        )

    def test_invalid_candidates_are_excluded_with_a_reason(self):
        comparison = pd.DataFrame([
            {
                "candidate_id": "valid",
                "model_name": "Ridge",
                "training_mae": 2.0,
                "validation_mae": 3.0,
                "validation_rmse": 4.0,
            },
            {
                "candidate_id": "invalid",
                "model_name": "Extra Trees",
                "training_mae": 2.0,
                "validation_mae": np.inf,
                "validation_rmse": 4.0,
            },
        ])
        cv_summary = pd.DataFrame([
            {"candidate_id": "valid", "cv_mae_std": 0.5},
            {"candidate_id": "invalid", "cv_mae_std": 0.3},
        ])

        selected_id, _, result = shared.select_best_ml_candidate(
            comparison,
            cv_summary,
        )

        invalid = result.loc[result["candidate_id"].eq("invalid")].iloc[0]
        self.assertEqual(selected_id, "valid")
        self.assertFalse(invalid["selection_eligible"])
        self.assertIn("validation_mae", invalid["selection_reason"])

    def test_ccu_group_metrics_keep_fixed_low_medium_high_boundaries(self):
        groups = shared.group_metrics(
            [3.93, 3.94, 31.86, 31.87],
            [2.0, 3.0, 30.0, 40.0],
            "candidate",
            "Ridge",
            "Validation",
        )

        self.assertEqual(
            [(row["ccu_group"], row["row_count"]) for row in groups],
            [("Low", 1), ("Medium", 2), ("High", 1)],
        )

    def test_metadata_comparison_uses_old_results_without_modifying_them(self):
        with TemporaryDirectory() as temporary_directory:
            report_dir = Path(temporary_directory)
            old_comparison = pd.DataFrame([{
                "candidate_id": "numeric_winner",
                "model_name": "Random Forest",
                "target_transformation": "log1p",
                "selected": True,
                "validation_mae": 100.0,
                "validation_rmse": 120.0,
            }])
            old_details = pd.DataFrame([{
                "candidate_id": "numeric_winner",
                "split": "Test",
                "mae": 80.0,
                "rmse": 110.0,
                "r2": 0.7,
            }])
            old_groups = pd.DataFrame([
                {
                    "candidate_id": "numeric_winner",
                    "split": split_name,
                    "ccu_group": group,
                    "mae": baseline_mae,
                }
                for split_name, values in (
                    ("Validation", (2.0, 3.0, 4.0)),
                    ("Test", (2.0, 3.0, 4.0)),
                )
                for group, baseline_mae in zip(
                    ("Low", "Medium", "High"),
                    values,
                )
            ])
            old_tables = {
                "model_comparison.csv": old_comparison,
                "detailed_metrics.csv": old_details,
                "ccu_group_metrics.csv": old_groups,
                "split_audit.csv": _split_audit_frame(),
            }
            for name, table in old_tables.items():
                table.to_csv(report_dir / name, index=False)
            marker = report_dir / "preserve.txt"
            marker.write_text("unchanged", encoding="utf-8")

            new_comparison = pd.DataFrame([{
                "candidate_id": "metadata_winner",
                "model_name": "Extra Trees",
                "target_transformation": "raw",
                "selected": True,
                "validation_mae": 80.0,
                "validation_rmse": 100.0,
            }])
            new_details = pd.DataFrame([{
                "candidate_id": "metadata_winner",
                "split": "Test",
                "mae": 70.0,
                "rmse": 90.0,
                "r2": 0.8,
            }])
            new_groups = pd.DataFrame([
                {
                    "candidate_id": "metadata_winner",
                    "split": split_name,
                    "ccu_group": group,
                    "mae": baseline_mae / 2.0,
                }
                for split_name, values in (
                    ("Validation", (2.0, 3.0, 4.0)),
                    ("Test", (2.0, 3.0, 4.0)),
                )
                for group, baseline_mae in zip(
                    ("Low", "Medium", "High"),
                    values,
                )
            ])

            result = metadata._experiment_comparison(
                "metadata_winner",
                new_comparison,
                new_details,
                new_groups,
                _split_audit_frame(),
                report_dir,
            )

            validation_mae = result.loc[
                result["scope"].eq("Validation")
                & result["group"].eq("Overall")
                & result["metric"].eq("MAE")
            ].iloc[0]
            self.assertEqual(validation_mae["mae_improvement_percent"], 20.0)
            self.assertEqual(
                marker.read_text(encoding="utf-8"),
                "unchanged",
            )

    def test_new_output_directories_are_separate_from_existing_experiments(self):
        self.assertEqual(
            metadata.REPORT_DIR.name,
            "monthly_forecasting_metadata_models",
        )
        self.assertEqual(
            metadata.MODEL_DIR.name,
            "monthly_forecasting_metadata",
        )
        self.assertNotEqual(metadata.REPORT_DIR, shared.REPORT_DIR)
        self.assertNotEqual(metadata.REPORT_DIR, shared.ML_ONLY_REPORT_DIR)
        self.assertNotEqual(metadata.MODEL_DIR, shared.MODEL_DIR)
        self.assertNotEqual(metadata.MODEL_DIR, shared.ML_ONLY_MODEL_DIR)

    def test_xgboost_status_is_not_overwritten_by_candidate_generation(self):
        with patch.object(
            metadata,
            "_load_xgboost_regressor",
            return_value=(None, "unavailable or incompatible"),
        ):
            candidates, status = metadata.build_candidate_specs()

        self.assertEqual(len(candidates), 8)
        self.assertIn("unavailable", status)
        self.assertNotIn("XGBoost", {spec.model_name for spec in candidates})


if __name__ == "__main__":
    unittest.main()
