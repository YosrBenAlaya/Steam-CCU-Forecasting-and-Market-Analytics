"""Focused tests for monthly CCU forecast rows and past-only features."""

import unittest

import pandas as pd

from src.launch_advisor.monthly_forecasting_data import (
    _calendar_month_age,
    build_monthly_forecasting_dataset,
)


MONTHLY_COLUMNS = [
    "steam_appid",
    "month",
    "avg_players",
    "peak_players",
    "name",
]
GAME_COLUMNS = [
    "AppID",
    "Name",
    "Release date",
    "Genres",
    "Categories",
    "Price",
    "Windows",
    "Mac",
    "Linux",
    "Required age",
    "Supported languages",
    "Full audio languages",
    "Developers",
    "Publishers",
]


def _monthly(app_id, month, average, peak=0, name=None):
    return {
        "steam_appid": app_id,
        "month": month,
        "avg_players": average,
        "peak_players": peak,
        "name": name or f"Game {app_id}",
    }


def _game(app_id, release_date="Jan 1, 2020", **values):
    game = {
        "AppID": app_id,
        "Name": f"Metadata Game {app_id}",
        "Release date": release_date,
        "Genres": "Action,Indie",
        "Categories": "Single-player",
        "Price": 9.99,
        "Windows": True,
        "Mac": False,
        "Linux": False,
        "Required age": 0,
        "Supported languages": "['English']",
        "Full audio languages": "[]",
        "Developers": "Studio One, Studio Two",
        "Publishers": "Publisher One",
    }
    game.update(values)
    return game


def _build(monthly_rows, games=None):
    monthly = pd.DataFrame(monthly_rows, columns=MONTHLY_COLUMNS)
    metadata = pd.DataFrame(games or [], columns=GAME_COLUMNS)
    return build_monthly_forecasting_dataset(monthly, metadata)


class MonthlyForecastingDataTests(unittest.TestCase):
    def test_pairs_consecutive_months_only(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 12),
                _monthly(1, "Mar-24", 15),
            ],
            [_game(1)],
        )

        dataset = result.dataset
        self.assertEqual(dataset["input_month"].tolist(), ["2024-01", "2024-02"])
        self.assertEqual(dataset["target_month"].tolist(), ["2024-02", "2024-03"])
        self.assertEqual(dataset["target_avg_players"].tolist(), [12, 15])

    def test_december_pairs_with_january_of_next_year(self):
        result = _build([
            _monthly(1, "Dec-24", 10),
            _monthly(1, "Jan-25", 11),
        ])

        row = result.dataset.iloc[0]
        self.assertEqual(row["input_month"], "2024-12")
        self.assertEqual(row["target_month"], "2025-01")
        self.assertEqual(row["target_avg_players"], 11)

    def test_missing_next_month_is_not_skipped(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Mar-24", 15),
        ])

        self.assertTrue(result.dataset.empty)
        summary = result.validation_summary.set_index("check")["value"]
        self.assertEqual(summary["internal_missing_next_month_inputs"], 1)

    def test_gap_breaks_lag_and_rolling_features(self):
        result = _build([
            _monthly(1, "Jan-24", 5),
            _monthly(1, "Mar-24", 20),
            _monthly(1, "Apr-24", 25),
        ])

        row = result.dataset.loc[result.dataset["input_month"] == "2024-03"].iloc[0]
        self.assertTrue(pd.isna(row["lag_1_avg_players"]))
        self.assertTrue(pd.isna(row["change_1m"]))
        self.assertTrue(pd.isna(row["mean_avg_players_2m"]))
        self.assertTrue(pd.isna(row["mean_avg_players_3m"]))
        self.assertTrue(pd.isna(row["trend_avg_players_3m"]))

    def test_genuine_zero_target_is_retained(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Feb-24", 0),
        ])

        self.assertEqual(result.dataset.iloc[0]["target_avg_players"], 0)
        summary = result.validation_summary.set_index("check")["value"]
        self.assertEqual(summary["genuine_zero_target_count"], 1)

    def test_duplicate_month_key_is_excluded_as_ambiguous(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Feb-24", 20),
            _monthly(1, "Feb-24", 30),
            _monthly(1, "Mar-24", 40),
            _monthly(1, "Apr-24", 50),
        ])

        self.assertEqual(result.dataset["input_month"].tolist(), ["2024-03"])
        self.assertIn(
            "duplicate_appid_month",
            result.validation_issues["issue"].tolist(),
        )
        self.assertIn(
            "duplicate_target_month",
            result.validation_issues["issue"].tolist(),
        )

    def test_invalid_appid_is_reported_without_losing_valid_pair(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Feb-24", 12),
            _monthly("not-an-id", "Jan-24", 8),
        ])

        self.assertEqual(len(result.dataset), 1)
        self.assertIn("invalid_appid", result.validation_issues["issue"].tolist())

    def test_invalid_month_is_reported_and_not_used(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Feb-24", 12),
            _monthly(1, "2024-03-01", 15),
        ])

        self.assertEqual(result.dataset["target_month"].tolist(), ["2024-02"])
        self.assertIn("invalid_month", result.validation_issues["issue"].tolist())

    def test_negative_and_non_finite_average_values_are_rejected(self):
        for value in (-1, float("inf"), float("-inf")):
            with self.subTest(value=value):
                result = _build([
                    _monthly(1, "Jan-24", 10),
                    _monthly(1, "Feb-24", value),
                ])
                self.assertTrue(result.dataset.empty)
                self.assertIn(
                    "invalid_avg_players",
                    result.validation_issues["issue"].tolist(),
                )

    def test_lags_changes_rolling_means_and_three_month_trend(self):
        result = _build([
            _monthly(1, "Jan-24", 10),
            _monthly(1, "Feb-24", 20),
            _monthly(1, "Mar-24", 30),
            _monthly(1, "Apr-24", 50),
        ])

        row = result.dataset.loc[result.dataset["input_month"] == "2024-03"].iloc[0]
        self.assertEqual(row["input_avg_players"], 30)
        self.assertEqual(row["lag_1_avg_players"], 20)
        self.assertEqual(row["change_1m"], 10)
        self.assertAlmostEqual(row["pct_change_1m"], 0.5)
        self.assertEqual(row["mean_avg_players_2m"], 25)
        self.assertEqual(row["mean_avg_players_3m"], 20)
        self.assertEqual(row["trend_avg_players_3m"], 10)

    def test_percentage_change_is_missing_when_previous_average_is_zero(self):
        result = _build([
            _monthly(1, "Jan-24", 0),
            _monthly(1, "Feb-24", 10),
            _monthly(1, "Mar-24", 11),
        ])

        row = result.dataset.loc[result.dataset["input_month"] == "2024-02"].iloc[0]
        self.assertEqual(row["change_1m"], 10)
        self.assertTrue(pd.isna(row["pct_change_1m"]))

    def test_historical_peak_stops_at_input_month(self):
        result = _build([
            _monthly(1, "Jan-24", 10, peak=15),
            _monthly(1, "Feb-24", 12, peak=25),
            _monthly(1, "Mar-24", 13, peak=20),
            _monthly(1, "Apr-24", 14, peak=500),
        ])

        row = result.dataset.loc[result.dataset["input_month"] == "2024-03"].iloc[0]
        self.assertEqual(row["historical_max_peak_players"], 25)
        self.assertNotEqual(row["historical_max_peak_players"], 500)

    def test_game_age_and_release_year_use_input_month(self):
        result = _build(
            [
                _monthly(1, "Feb-24", 10),
                _monthly(1, "Mar-24", 12),
            ],
            [_game(1, "Nov 15, 2023")],
        )

        row = result.dataset.iloc[0]
        self.assertEqual(row["game_age_months"], 3)
        self.assertEqual(row["release_year"], 2023)
        self.assertFalse(row["input_before_release_month"])
        self.assertAlmostEqual(row["input_month_sin"], 0.5)

    def test_first_observation_before_listed_release_keeps_anchors_separate(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 20),
                _monthly(1, "Mar-24", 30),
            ],
            [_game(1, "Mar 15, 2024")],
        )

        dataset = result.dataset
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset["target_month"].tolist(), ["2024-02", "2024-03"])
        self.assertEqual(dataset["target_avg_players"].tolist(), [20, 30])
        first_row = dataset.iloc[0]
        self.assertEqual(first_row["first_observed_month"], "2024-01")
        self.assertEqual(first_row["game_age_months"], -2)
        self.assertEqual(first_row["months_since_first_observed_ccu"], 0)
        self.assertEqual(first_row["Release date"], "Mar 15, 2024")
        self.assertEqual(first_row["release_year"], 2024)
        self.assertTrue(first_row["input_before_release_month"])
        self.assertNotIn("effective_release_month", dataset.columns)
        self.assertNotIn("effective_release_source", dataset.columns)

    def test_first_observation_after_listed_release_uses_separate_anchors(self):
        result = _build(
            [
                _monthly(1, "Feb-24", 10),
                _monthly(1, "Mar-24", 12),
            ],
            [_game(1, "Jan 15, 2024")],
        )

        row = result.dataset.iloc[0]
        self.assertEqual(row["first_observed_month"], "2024-02")
        self.assertEqual(row["game_age_months"], 1)
        self.assertEqual(row["months_since_first_observed_ccu"], 0)
        self.assertFalse(row["input_before_release_month"])

    def test_both_month_counters_are_zero_at_their_shared_anchor(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 12),
            ],
            [_game(1, "Jan 15, 2024")],
        )

        row = result.dataset.iloc[0]
        self.assertEqual(row["game_age_months"], 0)
        self.assertEqual(row["months_since_first_observed_ccu"], 0)

    def test_missing_listed_release_date_leaves_game_age_missing(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 12),
            ],
            [_game(1, None)],
        )

        row = result.dataset.iloc[0]
        self.assertEqual(row["first_observed_month"], "2024-01")
        self.assertTrue(pd.isna(row["game_age_months"]))
        self.assertEqual(row["months_since_first_observed_ccu"], 0)
        self.assertTrue(pd.isna(row["Release date"]))
        self.assertTrue(pd.isna(row["release_year"]))
        self.assertTrue(pd.isna(row["input_before_release_month"]))

    def test_missing_first_observation_leaves_coverage_age_missing(self):
        input_month = pd.Series(pd.PeriodIndex(["2024-02"], freq="M"))
        listed_release_month = pd.Series(pd.PeriodIndex(["2024-01"], freq="M"))
        first_observed_month = pd.Series(pd.PeriodIndex([None], freq="M"))

        game_age = _calendar_month_age(input_month, listed_release_month)
        months_since_observed = _calendar_month_age(
            input_month,
            first_observed_month,
        )

        self.assertEqual(game_age.iloc[0], 1)
        self.assertTrue(pd.isna(months_since_observed.iloc[0]))

    def test_pre_release_input_is_flagged_not_dropped(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 12),
            ],
            [_game(1, "Mar 15, 2024")],
        )

        self.assertEqual(len(result.dataset), 1)
        self.assertTrue(result.dataset.iloc[0]["input_before_release_month"])
        self.assertEqual(
            result.validation_summary.set_index("check").loc[
                "input_before_release_month_pairs", "value"
            ],
            1,
        )

    def test_future_observations_do_not_change_past_features(self):
        base_rows = [
            _monthly(1, "Jan-24", 10, peak=15),
            _monthly(1, "Feb-24", 12, peak=20),
        ]
        with_future = base_rows + [
            _monthly(1, "Mar-24", 100, peak=500),
        ]

        base = _build(base_rows).dataset.iloc[0]
        extended = _build(with_future).dataset.iloc[0]
        feature_columns = [
            "input_avg_players",
            "lag_1_avg_players",
            "historical_max_peak_players",
        ]
        for column in feature_columns:
            if pd.isna(base[column]):
                self.assertTrue(pd.isna(extended[column]))
            else:
                self.assertEqual(base[column], extended[column])

    def test_metadata_is_joined_and_entity_counts_are_added(self):
        result = _build(
            [
                _monthly(1, "Jan-24", 10),
                _monthly(1, "Feb-24", 12),
            ],
            [_game(1)],
        )

        row = result.dataset.iloc[0]
        self.assertTrue(row["metadata_match"])
        self.assertEqual(row["Name"], "Metadata Game 1")
        self.assertEqual(row["Genres"], "Action,Indie")
        self.assertEqual(row["Developer count"], 2)
        self.assertEqual(row["Publisher count"], 1)

    def test_unmatched_metadata_does_not_remove_valid_pair(self):
        result = _build(
            [
                _monthly(2, "Jan-24", 10, name="Monthly Name"),
                _monthly(2, "Feb-24", 12, name="Monthly Name"),
            ],
            [_game(1)],
        )

        self.assertEqual(len(result.dataset), 1)
        self.assertFalse(result.dataset.iloc[0]["metadata_match"])
        self.assertEqual(result.dataset.iloc[0]["Name"], "Monthly Name")
        self.assertIn(
            "metadata_not_found",
            result.validation_issues["issue"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
