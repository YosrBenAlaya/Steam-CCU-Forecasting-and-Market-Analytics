"""Tests for the shared monthly CCU feature builder."""

import unittest

import numpy as np
import pandas as pd

from src.launch_advisor.monthly_forecasting_features import (
    ALL_FEATURES,
    CORE_FEATURES,
    FEATURE_CONFIGURATIONS,
    build_monthly_features,
    build_monthly_feature_history,
)


def _observations(rows, **extra_columns):
    data = pd.DataFrame(rows, columns=["month", "avg_players"])
    for column, values in extra_columns.items():
        data[column] = values
    return data


class MonthlyForecastingFeaturesTests(unittest.TestCase):
    def test_builds_core_features_and_automatic_next_month(self):
        result = build_monthly_features(
            _observations(
                [
                    ("Jan-24", 10),
                    ("2024-02", 20),
                    ("2024-03", 30),
                ]
            ),
            launch_date="2023-12-15",
        )

        self.assertEqual(result.input_month, pd.Period("2024-03", freq="M"))
        self.assertEqual(result.prediction_month, pd.Period("2024-04", freq="M"))
        self.assertEqual(result.total_available_ccu_months, 3)
        self.assertEqual(result.available_ccu_history_months, 3)
        self.assertEqual(result.features["input_avg_players"], 30)
        self.assertEqual(result.features["lag_1_avg_players"], 20)
        self.assertEqual(result.features["change_1m"], 10)
        self.assertAlmostEqual(result.features["pct_change_1m"], 0.5)
        self.assertEqual(result.features["mean_avg_players_2m"], 25)
        self.assertEqual(result.features["mean_avg_players_3m"], 20)
        self.assertEqual(result.features["trend_avg_players_3m"], 10)
        self.assertAlmostEqual(result.features["input_month_sin"], np.sqrt(3) / 2)
        self.assertAlmostEqual(result.features["input_month_cos"], 0.5)
        self.assertAlmostEqual(result.features["prediction_month_sin"], 1.0)
        self.assertAlmostEqual(result.features["prediction_month_cos"], 0.0, places=12)
        self.assertEqual(result.features["game_age_months"], 3)
        self.assertEqual(tuple(result.features.index), ALL_FEATURES)

    def test_gap_breaks_consecutive_features_but_not_total_count(self):
        result = build_monthly_features(
            _observations(
                [
                    ("2024-09", 500),
                    ("2024-10", 600),
                    ("2024-12", 800),
                ]
            )
        )

        self.assertEqual(result.total_available_ccu_months, 3)
        self.assertEqual(result.available_ccu_history_months, 1)
        for feature in (
            "lag_1_avg_players",
            "change_1m",
            "pct_change_1m",
            "mean_avg_players_2m",
            "mean_avg_players_3m",
            "trend_avg_players_3m",
        ):
            with self.subTest(feature=feature):
                self.assertTrue(pd.isna(result.features[feature]))

    def test_missing_value_breaks_history_without_becoming_zero(self):
        result = build_monthly_features(
            _observations(
                [
                    ("2024-09", 500),
                    ("2024-10", 600),
                    ("2024-11", np.nan),
                    ("2024-12", 800),
                ]
            )
        )

        self.assertEqual(result.total_available_ccu_months, 3)
        self.assertEqual(result.available_ccu_history_months, 1)
        self.assertEqual(result.features["input_avg_players"], 800)
        self.assertTrue(pd.isna(result.features["lag_1_avg_players"]))

    def test_total_and_consecutive_history_are_distinct(self):
        result = build_monthly_features(
            _observations(
                [
                    ("2024-01", 10),
                    ("2024-03", 30),
                    ("2024-04", 40),
                    ("2024-05", 50),
                ]
            )
        )

        self.assertEqual(result.total_available_ccu_months, 4)
        self.assertEqual(result.available_ccu_history_months, 3)

    def test_explicit_input_month_ignores_future_observations(self):
        base = _observations(
            [
                ("2024-01", 10),
                ("2024-02", 20),
                ("2024-03", 30),
            ]
        )
        with_future = pd.concat(
            [
                base,
                _observations([("2024-04", 100000), ("2024-05", 200000)]),
            ],
            ignore_index=True,
        )

        earlier = build_monthly_features(base, input_month="2024-03")
        later_data = build_monthly_features(
            with_future,
            input_month="2024-03",
        )

        pd.testing.assert_series_equal(earlier.features, later_data.features)
        self.assertEqual(later_data.total_available_ccu_months, 3)
        self.assertEqual(later_data.prediction_month, pd.Period("2024-04", freq="M"))

    def test_explicit_input_month_ignores_invalid_future_ccu_values(self):
        result = build_monthly_features(
            _observations(
                [
                    ("2024-01", 10),
                    ("2024-02", 20),
                    ("2024-03", 30),
                    ("2024-04", -100),
                ]
            ),
            input_month="2024-03",
        )

        self.assertEqual(result.features["input_avg_players"], 30)
        self.assertEqual(result.total_available_ccu_months, 3)

    def test_bulk_history_matches_single_input_feature_builder(self):
        observations = _observations(
            [
                ("2024-01", 0),
                ("2024-02", 20),
                ("2024-04", 40),
                ("2024-05", 50),
            ]
        )
        history = build_monthly_feature_history(
            observations,
            launch_date="2023-12-01",
        )

        self.assertEqual(len(history), 4)
        for _, row in history.iterrows():
            single = build_monthly_features(
                observations,
                launch_date="2023-12-01",
                input_month=row["input_month"],
            )
            pd.testing.assert_series_equal(
                row.loc[list(ALL_FEATURES)].astype("float64"),
                single.features,
            )
            self.assertEqual(
                int(row["total_available_ccu_months"]),
                single.total_available_ccu_months,
            )

    def test_zero_is_valid_but_percentage_change_is_missing(self):
        result = build_monthly_features(
            _observations([("2024-01", 0), ("2024-02", 10)])
        )

        self.assertEqual(result.total_available_ccu_months, 2)
        self.assertEqual(result.available_ccu_history_months, 2)
        self.assertEqual(result.features["change_1m"], 10)
        self.assertTrue(pd.isna(result.features["pct_change_1m"]))
        self.assertEqual(result.features["mean_avg_players_2m"], 5)

    def test_missing_launch_date_leaves_age_missing(self):
        result = build_monthly_features(
            _observations([("2024-01", 10)]),
        )

        self.assertTrue(pd.isna(result.features["game_age_months"]))

    def test_negative_game_age_is_preserved(self):
        result = build_monthly_features(
            _observations([("2024-01", 10)]),
            launch_date="2024-03-15",
        )

        self.assertEqual(result.features["game_age_months"], -2)

    def test_duplicate_months_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at most one"):
            build_monthly_features(
                _observations([("2024-01", 10), ("Jan-24", 12)])
            )

    def test_negative_or_non_finite_ccu_is_rejected(self):
        for invalid_value in (-1, np.inf, -np.inf):
            with self.subTest(value=invalid_value):
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    build_monthly_features(
                        _observations([("2024-01", invalid_value)])
                    )

    def test_extra_identification_and_peak_columns_are_not_features(self):
        result = build_monthly_features(
            _observations(
                [("2024-01", 10)],
                game_name=["Display only"],
                AppID=[123],
                peak_players=[999],
            )
        )

        self.assertEqual(tuple(result.features.index), ALL_FEATURES)
        self.assertNotIn("game_name", result.features.index)
        self.assertNotIn("AppID", result.features.index)
        self.assertNotIn("peak_players", result.features.index)
        self.assertNotIn("total_available_ccu_months", result.features.index)

    def test_feature_configurations_match_the_approved_schema(self):
        self.assertEqual(len(CORE_FEATURES), 9)
        self.assertEqual(
            FEATURE_CONFIGURATIONS["core_plus_history"],
            CORE_FEATURES + ("available_ccu_history_months",),
        )
        self.assertEqual(
            FEATURE_CONFIGURATIONS["core_plus_game_age"],
            CORE_FEATURES + ("game_age_months",),
        )
        self.assertEqual(
            FEATURE_CONFIGURATIONS["core_plus_history_and_game_age"],
            CORE_FEATURES
            + ("available_ccu_history_months", "game_age_months"),
        )
        for features in FEATURE_CONFIGURATIONS.values():
            self.assertNotIn("historical_max_peak_players", features)
            self.assertNotIn("months_since_first_observed_ccu", features)

    def test_december_prediction_seasonality_uses_january(self):
        result = build_monthly_features(
            _observations([("Dec-24", 10)])
        )

        self.assertAlmostEqual(result.features["input_month_sin"], -0.5)
        self.assertAlmostEqual(result.features["input_month_cos"], np.sqrt(3) / 2)
        self.assertAlmostEqual(result.features["prediction_month_sin"], 0.0, places=12)
        self.assertAlmostEqual(result.features["prediction_month_cos"], 1.0)


if __name__ == "__main__":
    unittest.main()
