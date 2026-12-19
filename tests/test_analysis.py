"""Focused tests for the backend analysis service and GET /api/analysis."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.launch_advisor.analysis_service import (
    clear_analysis_caches,
    get_analysis_summary,
)
from src.launch_advisor.api import app


client = TestClient(app)
LOAD_PREDICTOR_PATH = (
    "src.launch_advisor.overview_service.load_production_predictor"
)
ANALYSIS_SERVICE_PATH = "src.launch_advisor.api.get_analysis_summary"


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


def _write_analysis_fixtures(root: Path):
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

    dataset_val = root / "dataset_validation_summary.csv"
    dataset_val.write_text(
        "check,value,details\n"
        "monthly_observation_rows,612265,\n"
        "unique_monthly_appids,6729,\n"
        "dataset1_unique_appids,125855,\n"
        "monthly_appids_matching_dataset1,6372,\n"
        "monthly_appids_without_dataset1_match,357,\n",
        encoding="utf-8",
    )

    train_val = root / "training_validation_summary.csv"
    train_val.write_text(
        "check,value,details\n"
        "monthly_observation_rows,612265,\n"
        "valid_average_observations,612265,\n"
        "games_with_valid_average_observations,6729,\n"
        "inputs_meeting_minimum_consecutive_history,546900,\n"
        "inputs_below_minimum_consecutive_history,65365,\n"
        "eligible_training_examples,538735,\n"
        "unique_training_games,6317,\n"
        "zero_target_count,250,\n"
        "metadata_matched_games,6372,\n"
        "games_without_metadata_match,357,\n"
        "internal_missing_next_month_inputs,4382,\n"
        "final_observations_without_next_month_target,3783,\n"
        "duplicate_appid_month_groups,0,\n"
        "invalid_monthly_appid_rows,0,\n"
        "invalid_month_rows,0,\n",
        encoding="utf-8",
    )

    dist = root / "target_distribution.csv"
    dist.write_text(
        "metric,value\n"
        "count,590531\n"
        "zero_count,686\n"
        "zero_percent,0.116\n"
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

    ccu_groups = root / "ccu_groups.csv"
    ccu_groups.write_text(
        "input_ccu_group,boundary,lower_tertile_cut,upper_tertile_cut,row_count,target_count,input_ccu_minimum,input_ccu_maximum,target_mean,target_median,target_25th_percentile,target_75th_percentile,analysis_split\n"
        "Low,input_avg_players <= 3.93,3.93,31.86,166053,166053,0.0,3.93,3.76,1.29,0.41,2.42,Training only\n"
        "Medium,3.93 < input_avg_players <= 31.86,3.93,31.86,165728,165728,3.94,31.86,15.42,10.31,6.16,17.59,Training only\n"
        "High,input_avg_players > 31.86,3.93,31.86,165883,165883,31.87,1584886.77,1635.61,132.36,58.49,433.94,Training only\n",
        encoding="utf-8",
    )

    missingness = root / "missingness.csv"
    missingness.write_text(
        "feature,missing_count,missing_percent,dtype\n"
        "input_avg_players,0,0.0,float64\n"
        "lag_1_avg_players,14042,2.38,float64\n",
        encoding="utf-8",
    )

    retention = root / "retention.csv"
    retention.write_text(
        "scenario,rows_available,percent_of_dataset,rows_not_available\n"
        "All dataset rows retained,590531,100.0,0\n"
        "Complete across historical feature candidates,533455,90.33,57076\n",
        encoding="utf-8",
    )

    monthly = root / "monthly.csv"
    monthly.write_text(
        "pair_count,unique_games,target_average,target_median,input_average_mean,input_average_median,target_month\n"
        "1000,1000,500.0,14.0,490.0,13.0,2024-01\n"
        "1200,1200,600.0,16.0,580.0,15.0,2025-01\n"
        "1100,1100,450.0,12.0,440.0,11.5,2024-02\n",
        encoding="utf-8",
    )

    correlations = root / "correlations.csv"
    correlations.write_text(
        "feature,pair_count,pearson_with_target,spearman_with_target,analysis_split\n"
        "input_avg_players,497664,0.989,0.976,Training only\n"
        "mean_avg_players_3m,475608,0.974,0.977,Training only\n",
        encoding="utf-8",
    )

    splits = root / "splits.csv"
    splits.write_text(
        "split,target_month_start,target_month_end,row_count,game_count\n"
        "training,,2023-09,451062,6281\n"
        "validation,2023-10,2024-09,45298,3996\n"
        "test,2024-10,2025-09,42375,3817\n",
        encoding="utf-8",
    )

    meta_comp = root / "meta_comp.csv"
    meta_comp.write_text(
        "configuration,variant,train_mae,validation_mae,validation_rmse,validation_r2,validation_median_absolute_error,training_row_count,training_game_count,validation_row_count,validation_game_count,absolute_mae_improvement,percent_mae_improvement,selected_for_final_test,test_mae,test_rmse,test_r2,test_median_absolute_error\n"
        "baseline,baseline,75.2,104.9,1501.3,0.9901,1.82,451062,6281,45298,3996,,,False,,,,\n"
        "price_f2p,baseline,78.8,108.85,1591.0,0.9894,1.89,424815,5942,43219,3807,,,True,107.99,1242.6,0.9951,2.16\n",
        encoding="utf-8",
    )

    meta_groups = root / "meta_groups.csv"
    meta_groups.write_text(
        "candidate_id,model_name,split,ccu_group,boundary,row_count,mae,rmse,r2,median_absolute_error,configuration,variant,evaluation_cohort\n"
        "baseline,Extra Trees,Validation,Low,target <= 3.93,6979,0.57,1.18,-1.78,0.38,baseline,baseline,configuration_eligible_validation\n"
        "price_f2p,Extra Trees,Test,High,target > 31.86,16903,257.0,1926.6,0.995,14.86,price_f2p,baseline,untouched_test\n",
        encoding="utf-8",
    )

    meta_preds = root / "meta_preds.csv"
    meta_preds.write_text(
        "AppID,target_month,actual_target,predicted_target,configuration,variant\n"
        "1,2024-10,2.0,2.5,price_f2p,baseline\n"
        "2,2024-10,15.0,13.0,price_f2p,baseline\n"
        "3,2024-11,100.0,112.0,price_f2p,baseline\n"
        "4,2024-11,1000.0,920.0,price_f2p,baseline\n"
        "5,2024-11,1000.0,999.0,price_f2p,metadata\n",
        encoding="utf-8",
    )

    feat_metrics = root / "feat_metrics.csv"
    feat_metrics.write_text(
        "candidate_id,feature_configuration,model_name,split,mae,rmse,r2,median_absolute_error,candidate_error\n"
        "core_prediction_seasonality__extra_trees_moderate_direct,core_prediction_seasonality,Extra Trees,Validation,108.66,1649.1,0.9881,2.54,\n"
        "core_prediction_seasonality__extra_trees_moderate_direct,core_prediction_seasonality,Extra Trees,Test,112.26,1197.9,0.9953,2.82,\n"
        "persistence__core_prediction_seasonality,core_prediction_seasonality,Persistence,Test,107.95,1178.9,0.9954,2.25,\n",
        encoding="utf-8",
    )

    feat_groups = root / "feat_groups.csv"
    feat_groups.write_text(
        "candidate_id,model_name,split,ccu_group,boundary,row_count,mae,rmse,r2,median_absolute_error,feature_configuration\n"
        "core_prediction_seasonality__extra_trees_moderate_direct,Extra Trees,Test,Low,target <= 3.93,5006,1.30,2.39,-11.27,1.00,core_prediction_seasonality\n",
        encoding="utf-8",
    )

    feat_imp = root / "feat_imp.csv"
    feat_imp.write_text(
        "feature,importance,model_name,feature_configuration\n"
        "mean_avg_players_3m,0.245,Extra Trees,core_prediction_seasonality\n"
        "input_avg_players,0.332,Extra Trees,core_prediction_seasonality\n",
        encoding="utf-8",
    )

    return {
        "dataset_integrity_path": integrity,
        "target_distribution_path": dist,
        "target_month_summary_path": monthly,
        "ccu_group_summary_path": ccu_groups,
        "missingness_path": missingness,
        "row_retention_path": retention,
        "feature_correlations_path": correlations,
        "split_summary_path": splits,
        "training_validation_summary_path": train_val,
        "dataset_validation_summary_path": dataset_val,
        "metadata_model_comparison_path": meta_comp,
        "metadata_ccu_group_metrics_path": meta_groups,
        "metadata_test_predictions_path": meta_preds,
        "feature_exp_metrics_path": feat_metrics,
        "feature_exp_ccu_group_metrics_path": feat_groups,
        "feature_exp_importance_path": feat_imp,
    }


class AnalysisServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_analysis_caches()

    def tearDown(self) -> None:
        clear_analysis_caches()

    def test_extracts_all_sections_seasonality_and_compact_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_analysis_fixtures(Path(tmpdir))
            with patch(
                LOAD_PREDICTOR_PATH,
                return_value=_FakePredictor(_sample_metadata()),
            ):
                result = get_analysis_summary(**paths)

        self.assertEqual(result.warnings, ())
        self.assertEqual(result.dataset_statistics.consecutive_monthly_pairs, 590531)
        self.assertEqual(result.training_eligibility.eligible_training_examples, 538735)
        self.assertEqual(result.training_eligibility.internal_missing_next_month_gaps, 4382)
        self.assertEqual(len(result.ccu_groups), 3)
        self.assertEqual(len(result.missingness), 2)
        self.assertEqual(len(result.row_retention), 2)
        self.assertEqual(len(result.feature_correlations), 2)

        # Calendar seasonality aggregates Jan (2024-01 & 2025-01) and Feb (2024-02)
        self.assertEqual(
            [(p.month_label, p.years_observed) for p in result.calendar_seasonality],
            [("Jan", 2), ("Feb", 1)],
        )
        self.assertAlmostEqual(result.calendar_seasonality[0].avg_observed_games, 1100.0)
        self.assertAlmostEqual(result.calendar_seasonality[0].mean_of_monthly_means, 550.0)
        self.assertAlmostEqual(result.calendar_seasonality[0].mean_of_monthly_medians, 15.0)

        # Experimental evaluations clearly preserve target_transformation & source
        self.assertEqual(len(result.experimental_evaluations), 5)
        log1p_rows = [
            r for r in result.experimental_evaluations
            if r.target_transformation == "log1p"
        ]
        direct_rows = [
            r for r in result.experimental_evaluations
            if r.target_transformation == "direct"
        ]
        self.assertEqual(len(log1p_rows), 2)
        self.assertEqual(len(direct_rows), 2)

        # Feature importance sorted descending
        self.assertEqual(
            [item.feature for item in result.feature_importance],
            ["input_avg_players", "mean_avg_players_3m"],
        )

        # CCU group errors keep log1p and direct separate
        self.assertEqual(len(result.ccu_group_errors), 3)

        # Prediction comparison aggregates only price_f2p baseline rows (n=4, excluding metadata row)
        comp = result.prediction_comparison
        self.assertIsNotNone(comp)
        self.assertEqual(comp.total_observations, 4)
        self.assertEqual(comp.target_transformation, "log1p")
        self.assertEqual([m.month for m in comp.monthly_series], ["2024-10", "2024-11"])
        self.assertEqual(len(comp.ccu_bands), 4)
        self.assertEqual(sum(b.observation_count for b in comp.residual_buckets), 4)

    def test_handles_missing_and_malformed_artifacts_without_leaking_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_missingness = root / "bad_missingness.csv"
            bad_missingness.write_text("bad_header\nx\n", encoding="utf-8")

            bad_corr = root / "bad_corr.csv"
            bad_corr.write_text(
                "feature,pair_count,pearson_with_target,spearman_with_target,analysis_split\n"
                "input_avg_players,not_int,0.9,0.9,Training only\n"
                "lag_1_avg_players,100,0.95,0.96,Training only\n",
                encoding="utf-8",
            )

            secret = root / "secret_dir"
            with patch(
                LOAD_PREDICTOR_PATH,
                side_effect=FileNotFoundError(str(secret / "final_model.joblib")),
            ):
                result = get_analysis_summary(
                    dataset_integrity_path=secret / "a.csv",
                    target_distribution_path=secret / "b.csv",
                    target_month_summary_path=secret / "c.csv",
                    ccu_group_summary_path=secret / "d.csv",
                    missingness_path=bad_missingness,
                    row_retention_path=secret / "e.csv",
                    feature_correlations_path=bad_corr,
                    split_summary_path=secret / "f.csv",
                    training_validation_summary_path=secret / "g.csv",
                    dataset_validation_summary_path=secret / "h.csv",
                    metadata_model_comparison_path=secret / "i.csv",
                    metadata_ccu_group_metrics_path=secret / "j.csv",
                    metadata_test_predictions_path=secret / "k.csv",
                    feature_exp_metrics_path=secret / "l.csv",
                    feature_exp_ccu_group_metrics_path=secret / "m.csv",
                    feature_exp_importance_path=secret / "n.csv",
                )

        self.assertIsNone(result.dataset_statistics)
        self.assertIsNone(result.training_eligibility)
        self.assertIsNone(result.ccu_distribution)
        self.assertIsNone(result.production_model)
        self.assertIsNone(result.prediction_comparison)
        self.assertEqual(result.missingness, ())
        self.assertEqual(len(result.feature_correlations), 1)
        joined = " | ".join(result.warnings)
        self.assertNotIn("secret_dir", joined)
        self.assertNotIn("final_model.joblib", joined)


class AnalysisApiTests(unittest.TestCase):
    def test_analysis_endpoint_returns_complete_json_structure(self) -> None:
        clear_analysis_caches()
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_analysis_fixtures(Path(tmpdir))
            with patch(
                LOAD_PREDICTOR_PATH,
                return_value=_FakePredictor(_sample_metadata()),
            ):
                summary = get_analysis_summary(**paths)

        with patch(ANALYSIS_SERVICE_PATH, return_value=summary):
            response = client.get("/api/analysis")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body.keys()),
            {
                "dataset_statistics",
                "training_eligibility",
                "ccu_distribution",
                "ccu_groups",
                "missingness",
                "row_retention",
                "monthly_activity",
                "calendar_seasonality",
                "feature_correlations",
                "chronological_splits",
                "production_model",
                "experimental_evaluations",
                "feature_importance",
                "ccu_group_errors",
                "prediction_comparison",
                "warnings",
            },
        )
        self.assertEqual(body["prediction_comparison"]["total_observations"], 4)
        self.assertEqual(len(body["experimental_evaluations"]), 5)
        self.assertEqual(len(body["calendar_seasonality"]), 2)

    def test_health_remains_ok_when_analysis_sources_unavailable(self) -> None:
        clear_analysis_caches()
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing"
            with patch(
                LOAD_PREDICTOR_PATH,
                side_effect=FileNotFoundError("missing"),
            ):
                summary = get_analysis_summary(
                    dataset_integrity_path=missing / "a.csv",
                    target_distribution_path=missing / "b.csv",
                    target_month_summary_path=missing / "c.csv",
                    ccu_group_summary_path=missing / "d.csv",
                    missingness_path=missing / "e.csv",
                    row_retention_path=missing / "f.csv",
                    feature_correlations_path=missing / "g.csv",
                    split_summary_path=missing / "h.csv",
                    training_validation_summary_path=missing / "i.csv",
                    dataset_validation_summary_path=missing / "j.csv",
                    metadata_model_comparison_path=missing / "k.csv",
                    metadata_ccu_group_metrics_path=missing / "l.csv",
                    metadata_test_predictions_path=missing / "m.csv",
                    feature_exp_metrics_path=missing / "n.csv",
                    feature_exp_ccu_group_metrics_path=missing / "o.csv",
                    feature_exp_importance_path=missing / "p.csv",
                )

        with patch(ANALYSIS_SERVICE_PATH, return_value=summary):
            analysis_resp = client.get("/api/analysis")
            health_resp = client.get("/api/health")

        self.assertEqual(analysis_resp.status_code, 200)
        self.assertIsNone(analysis_resp.json()["prediction_comparison"])
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
