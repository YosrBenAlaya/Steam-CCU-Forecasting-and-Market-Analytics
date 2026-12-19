"""Focused tests for monthly forecasting EDA calculations."""

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.launch_advisor.monthly_forecasting_eda import (
    build_eda_tables,
)


def _synthetic_data():
    target_months = [
        "2023-07",
        "2023-08",
        "2023-09",
        "2023-10",
        "2024-01",
        "2024-09",
        "2024-10",
        "2025-09",
        "2025-10",
    ]
    input_months = [
        "2023-06",
        "2023-07",
        "2023-08",
        "2023-09",
        "2023-12",
        "2024-08",
        "2024-09",
        "2025-08",
        "2025-09",
    ]
    row_count = len(target_months)
    values = {
        "AppID": list(range(1, row_count + 1)),
        "Name": [f"Game {number}" for number in range(1, row_count + 1)],
        "input_month": input_months,
        "target_month": target_months,
        "target_avg_players": [0, 10, 20, 30, 40, 50, 60, 70, 80],
        "metadata_match": [True, True, False, True, False, True, True, False, True],
        "Release date": [
            "Aug 1, 2023",
            "Jan 1, 2023",
            None,
            "Aug 1, 2023",
            "Jan 1, 2024",
            "Jan 1, 2020",
            "Jan 1, 2020",
            "Jan 1, 2020",
            "Jan 1, 2020",
        ],
        "first_observed_month": [
            "2023-06",
            "2023-07",
            "2023-08",
            "2023-09",
            "2023-12",
            "2024-08",
            "2024-09",
            "2025-08",
            "2025-09",
        ],
        "input_avg_players": list(range(1, row_count + 1)),
        "lag_1_avg_players": [None, 1, 2, 3, 4, 5, 6, 7, 8],
        "change_1m": [None, 1, 1, 1, 1, 1, 1, 1, 1],
        "pct_change_1m": [None, 1, 0.5, 1 / 3, 0.25, 0.2, 1 / 6, 1 / 7, 0.125],
        "mean_avg_players_2m": [None, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
        "mean_avg_players_3m": [None, None, 2, 3, 4, 5, 6, 7, 8],
        "trend_avg_players_3m": [None, None, 1, 1, 1, 1, 1, 1, 1],
        "historical_max_peak_players": list(range(2, row_count + 2)),
        "game_age_months": [-2, 6, None, 1, 0, 55, 56, 67, 68],
        "months_since_first_observed_ccu": list(range(row_count)),
        "input_month_sin": [0.1] * row_count,
        "input_month_cos": [0.9] * row_count,
        "release_year": [2023, 2023, None, 2023, 2024, 2020, 2020, 2020, 2020],
        "Genres": ["Action"] * row_count,
        "Categories": ["Single-player"] * row_count,
        "Price": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "Windows": [True] * row_count,
        "Mac": [False] * row_count,
        "Linux": [False] * row_count,
        "Required age": [0] * row_count,
        "Supported languages": ["English"] * row_count,
        "Full audio languages": ["English"] * row_count,
        "Developers": ["Studio"] * row_count,
        "Developer count": [1] * row_count,
        "Publishers": ["Publisher"] * row_count,
        "Publisher count": [1] * row_count,
    }
    return pd.DataFrame(values)


def _metric_value(tables, table_name, metric):
    table = tables[table_name].set_index("metric")
    return table.loc[metric, "value"]


class MonthlyForecastingEdaTests(unittest.TestCase):
    def test_calendar_month_alignment_includes_december_to_january(self):
        data = _synthetic_data()
        tables = build_eda_tables(data)

        self.assertEqual(
            _metric_value(tables, "dataset_integrity", "month_alignment_error_rows"),
            0,
        )
        self.assertEqual(data.loc[4, "input_month"], "2023-12")
        self.assertEqual(data.loc[4, "target_month"], "2024-01")

        data.loc[4, "target_month"] = "2024-02"
        misaligned_tables = build_eda_tables(data)
        self.assertEqual(
            _metric_value(
                misaligned_tables,
                "dataset_integrity",
                "month_alignment_error_rows",
            ),
            1,
        )

    def test_duplicate_appid_input_month_pairs_are_reported(self):
        data = _synthetic_data()
        data.loc[1, ["AppID", "input_month"]] = data.loc[
            0, ["AppID", "input_month"]
        ].values

        tables = build_eda_tables(data)

        self.assertEqual(
            _metric_value(
                tables,
                "dataset_integrity",
                "duplicate_appid_input_month_groups",
            ),
            1,
        )
        self.assertEqual(
            _metric_value(
                tables,
                "dataset_integrity",
                "duplicate_appid_input_month_rows",
            ),
            2,
        )

    def test_missing_values_are_summarized_without_imputation(self):
        data = _synthetic_data()
        tables = build_eda_tables(data)
        missingness = tables["missingness_by_feature"].set_index("feature")

        self.assertEqual(missingness.loc["lag_1_avg_players", "missing_count"], 1)
        self.assertAlmostEqual(
            missingness.loc["lag_1_avg_players", "missing_percent"],
            100 / len(data),
        )
        self.assertTrue(pd.isna(data.loc[0, "lag_1_avg_players"]))

    def test_zero_targets_and_target_distribution_statistics_are_retained(self):
        data = _synthetic_data()
        tables = build_eda_tables(data)
        target = tables["target_distribution"].set_index("metric")["value"]

        self.assertEqual(target["zero_count"], 1)
        self.assertEqual(target["mean"], 40)
        self.assertEqual(target["median"], 40)
        self.assertEqual(target["minimum"], 0)
        self.assertEqual(target["maximum"], 80)
        self.assertEqual(target["percentile_50"], 40)

    def test_negative_and_missing_game_ages_are_reported(self):
        tables = build_eda_tables(_synthetic_data())

        self.assertEqual(
            _metric_value(tables, "dataset_integrity", "negative_game_age_rows"),
            1,
        )
        self.assertEqual(
            _metric_value(
                tables,
                "dataset_integrity",
                "missing_or_non_finite_game_age_rows",
            ),
            1,
        )

    def test_missing_first_observation_is_reported_as_missing_coverage(self):
        data = _synthetic_data()
        data.loc[0, "first_observed_month"] = None
        data.loc[0, "months_since_first_observed_ccu"] = None

        tables = build_eda_tables(data)
        age_diagnostics = tables["age_diagnostics"].set_index("measure")

        self.assertEqual(
            age_diagnostics.loc[
                "first_observed_month",
                "missing_rows",
            ],
            1,
        )
        self.assertEqual(
            age_diagnostics.loc[
                "months_since_first_observed_ccu",
                "missing_rows",
            ],
            1,
        )
        self.assertIn(
            "not actual game age",
            age_diagnostics.loc[
                "months_since_first_observed_ccu",
                "description",
            ],
        )

    def test_chronological_split_boundaries_are_inclusive_as_specified(self):
        tables = build_eda_tables(_synthetic_data())
        splits = tables["chronological_split_summary"].set_index("split")

        self.assertEqual(splits.loc["Training", "row_count"], 3)
        self.assertEqual(splits.loc["Validation", "row_count"], 3)
        self.assertEqual(splits.loc["Test", "row_count"], 2)
        self.assertEqual(splits.loc["Unassigned", "row_count"], 1)
        self.assertEqual(splits.loc["Training", "maximum_target_month"], "2023-09")
        self.assertEqual(splits.loc["Validation", "minimum_target_month"], "2023-10")
        self.assertEqual(splits.loc["Validation", "maximum_target_month"], "2024-09")
        self.assertEqual(splits.loc["Test", "minimum_target_month"], "2024-10")
        self.assertEqual(splits.loc["Test", "maximum_target_month"], "2025-09")

    def test_feature_correlations_use_training_rows(self):
        tables = build_eda_tables(_synthetic_data())
        correlations = tables["feature_correlations_train_only"].set_index("feature")

        self.assertEqual(
            correlations.loc["input_avg_players", "analysis_split"],
            "Training only",
        )
        self.assertEqual(
            correlations.loc["input_avg_players", "pair_count"],
            3,
        )
        self.assertAlmostEqual(
            correlations.loc["input_avg_players", "spearman_with_target"],
            1.0,
        )

    def test_eda_table_build_does_not_modify_input(self):
        data = _synthetic_data()
        original = data.copy(deep=True)

        build_eda_tables(data)

        assert_frame_equal(data, original)


if __name__ == "__main__":
    unittest.main()
