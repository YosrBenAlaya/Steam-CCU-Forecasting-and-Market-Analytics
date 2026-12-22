"""Tests for the versioned client-compatible historical training dataset."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.steam_ccu.monthly_forecasting_features import (
    BEHAVIORAL_FEATURES,
    FEATURE_CONFIGURATIONS as SHARED_FEATURE_CONFIGURATIONS,
)
from src.steam_ccu import monthly_forecasting_training_data as training_data_module
from src.steam_ccu.monthly_forecasting_training_data import (
    DATASET_COLUMNS,
    DATASET_PATH,
    FEATURE_CONFIGURATIONS,
    LEGACY_DATASET_PATH,
    MODEL_FEATURE_COLUMNS,
    REPORT_DIR,
    build_monthly_forecasting_training_dataset,
    save_monthly_forecasting_training_data,
    select_training_feature_matrix,
    MonthlyForecastingTrainingDataResult,
)


MONTHLY_COLUMNS = ["steam_appid", "month", "avg_players", "name"]
GAME_COLUMNS = ["AppID", "Name", "Release date"]


def _monthly_rows(app_id, months, values):
    return [
        {
            "steam_appid": app_id,
            "month": month,
            "avg_players": value,
            "name": f"Monthly game {app_id}",
        }
        for month, value in zip(months, values)
    ]


def _games(rows):
    return pd.DataFrame(rows, columns=GAME_COLUMNS)


def _build(monthly_rows, game_rows=None, minimum=6):
    return build_monthly_forecasting_training_dataset(
        pd.DataFrame(monthly_rows, columns=MONTHLY_COLUMNS),
        _games(game_rows or []),
        min_history_months=minimum,
    )


class MonthlyForecastingTrainingDataTests(unittest.TestCase):
    def test_six_consecutive_observations_make_example_eligible(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(_monthly_rows(1, months, [10, 11, 12, 13, 14, 15, 16]))

        self.assertEqual(len(result.dataset), 1)
        june = result.dataset.loc[result.dataset["input_month"].eq("2023-06")].iloc[0]
        self.assertEqual(june["target_month"], "2023-07")
        self.assertEqual(june["available_ccu_history_months"], 6)
        self.assertEqual(june["total_available_ccu_months"], 6)

    def test_five_consecutive_observations_do_not_make_example_eligible(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23"]
        result = _build(_monthly_rows(1, months, [10, 11, 12, 13, 14]))

        self.assertTrue(result.dataset.empty)
        summary = result.validation_summary.set_index("check")["value"]
        self.assertEqual(summary["inputs_below_minimum_consecutive_history"], 5)

    def test_missing_month_breaks_history_count(self):
        months = [
            "Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23",
            "Jul-23", "Aug-23", "Sep-23", "Oct-23", "Nov-23", "Dec-23",
            "Jan-24",
        ]
        result = _build(_monthly_rows(1, months, list(range(10, 22))))

        december = result.dataset.loc[
            result.dataset["input_month"].eq("2023-12")
        ].iloc[0]
        self.assertEqual(december["available_ccu_history_months"], 6)
        self.assertEqual(december["total_available_ccu_months"], 11)
        self.assertEqual(december["first_observed_month"], "2023-01")

    def test_zero_ccu_is_a_valid_observation(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(
            _monthly_rows(1, months, [10, 0, 12, 13, 14, 15, 0]),
            minimum=1,
        )

        february = result.dataset.loc[
            result.dataset["input_month"].eq("2023-02")
        ].iloc[0]
        june = result.dataset.loc[
            result.dataset["input_month"].eq("2023-06")
        ].iloc[0]
        self.assertEqual(february["input_avg_players"], 0)
        self.assertEqual(june["target_avg_players"], 0)
        self.assertEqual(june["available_ccu_history_months"], 6)

    def test_first_valid_observation_is_start_regardless_of_release_date(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(
            _monthly_rows(
                1,
                months + ["Aug-23"],
                [np.nan, 10, 11, 12, 13, 14, 15, 16],
            ),
            [{"AppID": 1, "Name": "Metadata name", "Release date": "Jan 1, 2025"}],
        )

        self.assertEqual(result.dataset["input_month"].min(), "2023-07")
        self.assertEqual(result.dataset["first_observed_month"].unique().tolist(), ["2023-02"])
        self.assertEqual(result.dataset["Release date"].unique().tolist(), ["Jan 1, 2025"])
        self.assertNotIn("game_age_months", result.dataset.columns)

    def test_only_exact_next_calendar_month_can_be_a_target(self):
        months = [
            "Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23",
            "Aug-23",
        ]
        result = _build(_monthly_rows(1, months, list(range(10, 17))))

        self.assertNotIn("2023-06", result.dataset["input_month"].tolist())
        self.assertIn(
            "missing_next_calendar_month",
            result.validation_issues["issue"].tolist(),
        )

    def test_features_use_input_month_and_never_target_or_future_values(self):
        months = [
            "Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23",
            "Jul-23", "Aug-23",
        ]
        values = [10, 20, 30, 40, 50, 60, 7000, 8000]
        result = _build(_monthly_rows(1, months, values))

        june = result.dataset.loc[
            result.dataset["input_month"].eq("2023-06")
        ].iloc[0]
        self.assertEqual(june["input_avg_players"], 60)
        self.assertEqual(june["lag_1_avg_players"], 50)
        self.assertEqual(june["mean_avg_players_3m"], 50)
        self.assertEqual(june["target_avg_players"], 7000)
        self.assertNotEqual(june["input_avg_players"], june["target_avg_players"])

    def test_both_approved_feature_configurations_are_supported(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(_monthly_rows(1, months, list(range(10, 17))))

        self.assertEqual(
            FEATURE_CONFIGURATIONS["core_no_seasonality"],
            BEHAVIORAL_FEATURES,
        )
        self.assertEqual(
            FEATURE_CONFIGURATIONS["core_plus_history_no_seasonality"],
            BEHAVIORAL_FEATURES + ("available_ccu_history_months",),
        )
        core = select_training_feature_matrix(
            result.dataset,
            "core_no_seasonality",
        )
        with_history = select_training_feature_matrix(
            result.dataset,
            "core_plus_history_no_seasonality",
        )
        self.assertEqual(tuple(core.columns), BEHAVIORAL_FEATURES)
        self.assertEqual(
            tuple(with_history.columns),
            BEHAVIORAL_FEATURES + ("available_ccu_history_months",),
        )
        self.assertTrue(set(MODEL_FEATURE_COLUMNS).issubset(result.dataset.columns))
        for name in (
            "core_input_seasonality",
            "core_prediction_seasonality",
            "core_plus_history_input_seasonality",
            "core_plus_history_prediction_seasonality",
        ):
            expected = SHARED_FEATURE_CONFIGURATIONS[name]
            self.assertTrue(set(expected).issubset(result.dataset.columns))

    def test_identifiers_and_release_date_are_not_model_features(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(
            _monthly_rows(1, months, list(range(10, 17))),
            [{"AppID": 1, "Name": "Game", "Release date": "Jan 1, 2020"}],
        )
        features = select_training_feature_matrix(
            result.dataset,
            "core_plus_history_no_seasonality",
        )

        self.assertIn("AppID", result.dataset.columns)
        self.assertIn("Name", result.dataset.columns)
        self.assertIn("Release date", result.dataset.columns)
        self.assertNotIn("AppID", features.columns)
        self.assertNotIn("Name", features.columns)
        self.assertNotIn("Release date", features.columns)
        self.assertNotIn("historical_max_peak_players", features.columns)
        self.assertNotIn("months_since_first_observed_ccu", features.columns)
        self.assertNotIn("game_age_months", features.columns)

    def test_dataset_without_metadata_match_is_retained(self):
        months = ["Jan-23", "Feb-23", "Mar-23", "Apr-23", "May-23", "Jun-23", "Jul-23"]
        result = _build(_monthly_rows(99, months, list(range(10, 17))))

        self.assertEqual(result.dataset["AppID"].unique().tolist(), [99])
        self.assertTrue(result.dataset["Release date"].isna().all())
        self.assertFalse(result.dataset["metadata_match"].any())

    def test_chronological_split_counts_are_calculated_without_fixed_row_counts(self):
        rows = []
        periods = pd.period_range("2023-03", "2025-09", freq="M")
        for app_id in (1, 2):
            app_months = periods.strftime("%b-%y").tolist()
            rows.extend(_monthly_rows(app_id, app_months, range(1, len(periods) + 1)))
        result = _build(rows)

        observed = result.split_summary.set_index("split")
        self.assertEqual(observed.loc["training", "row_count"], 2)
        self.assertEqual(observed.loc["validation", "row_count"], 24)
        self.assertEqual(observed.loc["test", "row_count"], 24)
        self.assertEqual(observed.loc["training", "game_count"], 2)
        self.assertEqual(result.dataset["target_month"].min(), "2023-09")
        self.assertEqual(result.dataset["target_month"].max(), "2025-09")

    def test_output_paths_are_versioned_and_existing_outputs_are_not_overwritten(self):
        self.assertNotEqual(DATASET_PATH, LEGACY_DATASET_PATH)
        self.assertNotEqual(REPORT_DIR.name, "monthly_forecasting_models")
        result = MonthlyForecastingTrainingDataResult(
            dataset=pd.DataFrame(columns=DATASET_COLUMNS),
            validation_summary=pd.DataFrame(columns=["check", "value", "details"]),
            validation_issues=pd.DataFrame(columns=[
                "source", "row_index", "AppID", "month", "issue", "details",
            ]),
            split_summary=pd.DataFrame(),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            legacy_dataset = root / "monthly_forecasting_dataset.csv"
            model_artifact = root / "models" / "monthly_forecasting" / "final_model.joblib"
            report_dir = root / "reports" / "new"
            model_artifact.parent.mkdir(parents=True)
            legacy_dataset.write_bytes(b"legacy dataset")
            model_artifact.write_bytes(b"legacy model")

            with patch.object(
                training_data_module,
                "LEGACY_DATASET_PATH",
                legacy_dataset,
            ):
                with self.assertRaisesRegex(ValueError, "legacy.*protected"):
                    save_monthly_forecasting_training_data(
                        result,
                        dataset_path=legacy_dataset,
                        report_dir=report_dir,
                    )

            self.assertEqual(legacy_dataset.read_bytes(), b"legacy dataset")
            self.assertEqual(model_artifact.read_bytes(), b"legacy model")
            self.assertFalse(report_dir.exists())

    def test_save_refuses_existing_versioned_output_file(self):
        result = MonthlyForecastingTrainingDataResult(
            dataset=pd.DataFrame(columns=DATASET_COLUMNS),
            validation_summary=pd.DataFrame(columns=["check", "value", "details"]),
            validation_issues=pd.DataFrame(columns=[
                "source", "row_index", "AppID", "month", "issue", "details",
            ]),
            split_summary=pd.DataFrame(),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "training.csv"
            report_dir = root / "reports"
            dataset_path.write_bytes(b"keep existing")

            with self.assertRaises(FileExistsError):
                save_monthly_forecasting_training_data(
                    result,
                    dataset_path=dataset_path,
                    report_dir=report_dir,
                )
            self.assertEqual(dataset_path.read_bytes(), b"keep existing")
            self.assertFalse(report_dir.exists())

    def test_save_allows_overwriting_custom_dataset_when_enabled_but_protects_reports(self):
        result = MonthlyForecastingTrainingDataResult(
            dataset=pd.DataFrame(columns=DATASET_COLUMNS),
            validation_summary=pd.DataFrame(columns=["check", "value", "details"]),
            validation_issues=pd.DataFrame(columns=[
                "source", "row_index", "AppID", "month", "issue", "details",
            ]),
            split_summary=pd.DataFrame(),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "custom_training.csv"
            report_dir = root / "reports"
            dataset_path.write_bytes(b"old dataset")

            save_monthly_forecasting_training_data(
                result,
                dataset_path=dataset_path,
                report_dir=report_dir,
                overwrite_dataset=True,
            )
            self.assertNotEqual(dataset_path.read_bytes(), b"old dataset")
            self.assertTrue((report_dir / "validation_summary.csv").exists())

            dataset_path.write_bytes(b"replace again")
            with self.assertRaises(FileExistsError):
                save_monthly_forecasting_training_data(
                    result,
                    dataset_path=dataset_path,
                    report_dir=report_dir,
                    overwrite_dataset=True,
                )
            self.assertEqual(dataset_path.read_bytes(), b"replace again")

    def test_minimum_history_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            _build(
                _monthly_rows(1, ["Jan-23"], [1]),
                minimum=0,
            )


if __name__ == "__main__":
    unittest.main()
