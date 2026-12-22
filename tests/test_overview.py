"""Focused tests for the lightweight overview service and GET /api/overview."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.steam_ccu.api import app
from src.steam_ccu.overview_service import get_overview_summary


client = TestClient(app)
LOAD_PREDICTOR_PATH = (
    "src.steam_ccu.overview_service.load_production_predictor"
)
OVERVIEW_SERVICE_PATH = "src.steam_ccu.api.get_overview_summary"


class _FakePredictor:
    def __init__(self, metadata):
        self.metadata = metadata


def _sample_metadata():
    return {
        "model_name": "Extra Trees",
        "feature_configuration": "core_prediction_seasonality",
        "feature_columns": [
            "input_avg_players",
            "lag_1_avg_players",
            "change_1m",
            "pct_change_1m",
            "mean_avg_players_2m",
            "mean_avg_players_3m",
            "trend_avg_players_3m",
            "prediction_month_sin",
            "prediction_month_cos",
        ],
        "target_transformation": "log1p",
        "training_row_count": 496360,
        "minimum_history_months": 6,
    }


def _write_valid_fixtures(root: Path):
    integrity = root / "dataset_integrity.csv"
    integrity.write_text(
        "metric,value\n"
        "row_count,590531\n"
        "unique_appids,6649\n"
        "input_month_minimum,2012-07\n"
        "input_month_maximum,2025-08\n"
        "target_month_minimum,2012-08\n"
        "target_month_maximum,2025-09\n"
        "genuine_zero_target_rows,686\n",
        encoding="utf-8",
    )

    distribution = root / "target_distribution.csv"
    distribution.write_text(
        "metric,value\n"
        "count,590531.0\n"
        "zero_count,686.0\n"
        "zero_percent,0.116167\n"
        "mean,606.77\n"
        "median,11.4\n"
        "percentile_25,2.81\n"
        "percentile_75,63.65\n"
        "percentile_95,964.62\n"
        "percentile_99,9815.41\n"
        "maximum,1584886.77\n"
        "skewness,66.67\n"
        "log1p_skewness_nonnegative_values,0.928\n",
        encoding="utf-8",
    )

    monthly = root / "target_month_summary.csv"
    monthly.write_text(
        "pair_count,unique_games,target_average,target_median,input_average_mean,input_average_median,target_month\n"
        "900,900,450.5,14.0,440.0,13.5,2024-02\n"
        "860,860,400.25,12.5,410.0,13.0,2024-01\n",
        encoding="utf-8",
    )

    splits = root / "split_summary.csv"
    splits.write_text(
        "split,target_month_start,target_month_end,row_count,game_count\n"
        "training,,2023-09,451062,6281\n"
        "validation,2023-10,2024-09,45298,3996\n"
        "test,2024-10,2025-09,42375,3817\n",
        encoding="utf-8",
    )

    validation = root / "monthly_forecasting_validation_summary.csv"
    validation.write_text(
        "check,value,details\n"
        "monthly_observation_rows,612265,\n"
        "unique_monthly_appids,6729,\n"
        "dataset1_unique_appids,125855,\n"
        "monthly_appids_matching_dataset1,6372,\n"
        "monthly_appids_without_dataset1_match,357,\n",
        encoding="utf-8",
    )

    return {
        "dataset_integrity_path": integrity,
        "target_distribution_path": distribution,
        "target_month_summary_path": monthly,
        "split_summary_path": splits,
        "validation_summary_path": validation,
    }


class OverviewServiceTests(unittest.TestCase):
    def test_extracts_all_statistics_monthly_splits_and_model_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_valid_fixtures(Path(tmpdir))
            with patch(
                LOAD_PREDICTOR_PATH,
                return_value=_FakePredictor(_sample_metadata()),
            ):
                result = get_overview_summary(**paths)

        self.assertEqual(result.warnings, ())
        self.assertIsNotNone(result.dataset_statistics)
        self.assertEqual(
            result.dataset_statistics.consecutive_monthly_pairs,
            590531,
        )
        self.assertEqual(result.dataset_statistics.distinct_games_with_pairs, 6649)
        self.assertEqual(result.dataset_statistics.input_month_min, "2012-07")
        self.assertEqual(result.dataset_statistics.target_month_max, "2025-09")
        self.assertEqual(
            result.dataset_statistics.raw_monthly_observations,
            612265,
        )
        self.assertEqual(
            result.dataset_statistics.monthly_games_matching_dataset1,
            6372,
        )
        self.assertEqual(
            result.dataset_statistics.monthly_games_without_dataset1_match,
            357,
        )

        self.assertIsNotNone(result.ccu_distribution)
        self.assertAlmostEqual(result.ccu_distribution.mean, 606.77)
        self.assertAlmostEqual(result.ccu_distribution.median, 11.4)
        self.assertAlmostEqual(result.ccu_distribution.iqr, 63.65 - 2.81)
        self.assertAlmostEqual(result.ccu_distribution.percentile_95, 964.62)
        self.assertAlmostEqual(result.ccu_distribution.percentile_99, 9815.41)
        self.assertAlmostEqual(result.ccu_distribution.maximum, 1584886.77)
        self.assertAlmostEqual(result.ccu_distribution.raw_skewness, 66.67)
        self.assertAlmostEqual(result.ccu_distribution.log1p_skewness, 0.928)

        # Monthly activity sorted chronologically
        self.assertEqual(
            [pt.month for pt in result.monthly_activity],
            ["2024-01", "2024-02"],
        )
        self.assertEqual(result.monthly_activity[0].observed_games, 860)

        # Splits preserve missing start date as None
        self.assertEqual(len(result.chronological_splits), 3)
        self.assertEqual(result.chronological_splits[0].split, "training")
        self.assertIsNone(result.chronological_splits[0].target_month_start)
        self.assertEqual(
            result.chronological_splits[0].target_month_end,
            "2023-09",
        )
        self.assertEqual(result.chronological_splits[2].row_count, 42375)

        self.assertIsNotNone(result.production_model)
        self.assertEqual(result.production_model.model_name, "Extra Trees")
        self.assertEqual(result.production_model.feature_count, 9)
        self.assertEqual(result.production_model.target_transformation, "log1p")
        self.assertEqual(result.production_model.training_row_count, 496360)

    def test_handles_missing_and_malformed_files_without_leaking_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_monthly = root / "target_month_summary.csv"
            bad_monthly.write_text(
                "pair_count,unique_games,target_average,target_median,target_month\n"
                "100,100,bad_float,10.0,2024-01\n"
                "200,200,50.0,12.0,2024-02\n",
                encoding="utf-8",
            )
            bad_distribution = root / "target_distribution.csv"
            bad_distribution.write_text("wrong_col\n1\n", encoding="utf-8")

            missing_dir = root / "missing_secret_folder"
            with patch(
                LOAD_PREDICTOR_PATH,
                side_effect=FileNotFoundError(str(missing_dir / "final_model.joblib")),
            ):
                result = get_overview_summary(
                    dataset_integrity_path=missing_dir / "integrity.csv",
                    target_distribution_path=bad_distribution,
                    target_month_summary_path=bad_monthly,
                    split_summary_path=missing_dir / "split.csv",
                    validation_summary_path=missing_dir / "validation.csv",
                )

        self.assertIsNone(result.dataset_statistics)
        self.assertIsNone(result.ccu_distribution)
        self.assertEqual(result.chronological_splits, ())
        self.assertIsNone(result.production_model)
        self.assertEqual(len(result.monthly_activity), 1)
        self.assertEqual(result.monthly_activity[0].month, "2024-02")
        self.assertGreaterEqual(len(result.warnings), 5)
        joined = " | ".join(result.warnings)
        self.assertNotIn("missing_secret_folder", joined)
        self.assertNotIn("final_model.joblib", joined)
        self.assertTrue(
            any("Production forecasting model artifact is unavailable" in w for w in result.warnings)
        )

    def test_preserves_genuine_zero_consecutive_monthly_pairs_from_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paths = _write_valid_fixtures(root)
            paths["dataset_integrity_path"].write_text(
                "metric,value\n"
                "row_count,0\n"
                "unique_appids,0\n",
                encoding="utf-8",
            )
            paths["validation_summary_path"].write_text(
                "check,value,details\n"
                "consecutive_input_target_pairs,999,\n",
                encoding="utf-8",
            )
            with patch(
                LOAD_PREDICTOR_PATH,
                return_value=_FakePredictor(_sample_metadata()),
            ):
                result = get_overview_summary(**paths)

        self.assertIsNotNone(result.dataset_statistics)
        self.assertEqual(result.dataset_statistics.consecutive_monthly_pairs, 0)


class OverviewApiTests(unittest.TestCase):
    def test_overview_endpoint_returns_expected_json_structure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_valid_fixtures(Path(tmpdir))
            with patch(
                LOAD_PREDICTOR_PATH,
                return_value=_FakePredictor(_sample_metadata()),
            ):
                summary = get_overview_summary(**paths)

        with patch(OVERVIEW_SERVICE_PATH, return_value=summary):
            response = client.get("/api/overview")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body.keys()),
            {
                "dataset_statistics",
                "ccu_distribution",
                "monthly_activity",
                "chronological_splits",
                "production_model",
                "warnings",
            },
        )
        self.assertEqual(
            body["dataset_statistics"]["consecutive_monthly_pairs"],
            590531,
        )
        self.assertAlmostEqual(body["ccu_distribution"]["median"], 11.4)
        self.assertEqual(len(body["monthly_activity"]), 2)
        self.assertEqual(len(body["chronological_splits"]), 3)
        self.assertEqual(body["production_model"]["feature_count"], 9)

    def test_health_endpoint_remains_ok_when_overview_sources_are_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing"
            with patch(
                LOAD_PREDICTOR_PATH,
                side_effect=FileNotFoundError("missing model"),
            ):
                unavailable_summary = get_overview_summary(
                    dataset_integrity_path=missing / "a.csv",
                    target_distribution_path=missing / "b.csv",
                    target_month_summary_path=missing / "c.csv",
                    split_summary_path=missing / "d.csv",
                    validation_summary_path=missing / "e.csv",
                )

        with patch(OVERVIEW_SERVICE_PATH, return_value=unavailable_summary):
            overview_resp = client.get("/api/overview")
            health_resp = client.get("/api/health")

        self.assertEqual(overview_resp.status_code, 200)
        self.assertIsNone(overview_resp.json()["production_model"])
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
