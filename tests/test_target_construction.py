"""Focused tests for the following-calendar-month CCU target."""

import unittest

import pandas as pd

from src.launch_advisor.target_construction import build_targets


def _game(app_id, release_date, name=None):
    """Create one metadata row using the original games.csv column names."""
    return {
        "AppID": app_id,
        "Name": name or f"Game {app_id}",
        "Release date": release_date,
    }


def _monthly_row(app_id, month, avg_players):
    """Create one Dataset 2 observation."""
    return {
        "steam_appid": app_id,
        "month": month,
        "avg_players": avg_players,
    }


def _build(games, monthly):
    """Run target construction with small test DataFrames."""
    return build_targets(
        pd.DataFrame(monthly, columns=["steam_appid", "month", "avg_players"]),
        pd.DataFrame(games, columns=["AppID", "Name", "Release date"]),
    )


class TargetConstructionTests(unittest.TestCase):
    def test_release_day_does_not_change_following_month_target(self):
        games = [
            _game(101, "Mar 1, 2024"),
            _game(102, "Mar 15, 2024"),
            _game(103, "Mar 31, 2024"),
        ]
        monthly = [
            _monthly_row(101, "Apr-24", 10),
            _monthly_row(102, "Apr-24", 20),
            _monthly_row(103, "Apr-24", 30),
        ]

        result = _build(games, monthly)

        targets = result.eligible_targets.set_index("AppID")
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets.loc[101, "target_month"], "2024-04")
        self.assertEqual(targets.loc[102, "target_month"], "2024-04")
        self.assertEqual(targets.loc[103, "target_month"], "2024-04")
        self.assertEqual(targets.loc[101, "target_avg_ccu"], 10)
        self.assertEqual(targets.loc[102, "target_avg_ccu"], 20)
        self.assertEqual(targets.loc[103, "target_avg_ccu"], 30)

    def test_december_release_targets_january_of_next_year(self):
        result = _build(
            [_game(201, "Dec 20, 2024")],
            [_monthly_row(201, "Jan-25", 7.5)],
        )

        target = result.eligible_targets.iloc[0]
        self.assertEqual(target["target_month"], "2025-01")
        self.assertEqual(target["target_avg_ccu"], 7.5)

    def test_zero_and_positive_targets_are_retained(self):
        result = _build(
            [
                _game(301, "Jan 1, 2024"),
                _game(302, "Jan 1, 2024"),
            ],
            [
                _monthly_row(301, "Feb-24", 0),
                _monthly_row(302, "Feb-24", 4.25),
            ],
        )

        targets = result.eligible_targets.set_index("AppID")
        self.assertEqual(targets.loc[301, "target_avg_ccu"], 0)
        self.assertEqual(targets.loc[302, "target_avg_ccu"], 4.25)
        self.assertEqual(
            result.population_status["population_status"].tolist(),
            ["eligible", "eligible"],
        )

    def test_missing_target_month_is_excluded_not_converted_to_zero(self):
        result = _build(
            [_game(401, "Jan 15, 2024")],
            [
                _monthly_row(401, "Jan-24", 99),
                _monthly_row(401, "Mar-24", 12),
            ],
        )

        self.assertTrue(result.eligible_targets.empty)
        status = result.population_status.iloc[0]
        self.assertEqual(status["target_month"], "2024-02")
        self.assertEqual(status["population_status"], "missing_target_month")
        self.assertFalse(
            (result.eligible_targets["target_avg_ccu"] == 0).any()
        )

    def test_negative_target_value_is_rejected(self):
        result = _build(
            [_game(501, "Jan 15, 2024")],
            [_monthly_row(501, "Feb-24", -0.1)],
        )

        self.assertTrue(result.eligible_targets.empty)
        self.assertEqual(
            result.population_status.iloc[0]["population_status"],
            "invalid_target_value",
        )
        self.assertIn("invalid_target_value", result.validation_issues["issue"].tolist())

    def test_non_finite_target_value_is_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                result = _build(
                    [_game(601, "Jan 15, 2024")],
                    [_monthly_row(601, "Feb-24", value)],
                )

                self.assertTrue(result.eligible_targets.empty)
                self.assertEqual(
                    result.population_status.iloc[0]["population_status"],
                    "invalid_target_value",
                )
                self.assertIn(
                    "invalid_target_value",
                    result.validation_issues["issue"].tolist(),
                )

    def test_invalid_release_date_cannot_produce_a_target(self):
        result = _build(
            [_game(701, "2024-01-15")],
            [_monthly_row(701, "Feb-24", 2)],
        )

        self.assertTrue(result.eligible_targets.empty)
        self.assertEqual(
            result.population_status.iloc[0]["population_status"],
            "invalid_release_date",
        )
        self.assertIn("invalid_release_date", result.validation_issues["issue"].tolist())

    def test_duplicate_target_month_records_are_excluded_as_ambiguous(self):
        result = _build(
            [_game(801, "Jan 15, 2024")],
            [
                _monthly_row(801, "Feb-24", 2),
                _monthly_row(801, "Feb-24", 20),
            ],
        )

        self.assertTrue(result.eligible_targets.empty)
        self.assertEqual(
            result.population_status.iloc[0]["population_status"],
            "duplicate_target_observation",
        )
        self.assertIn(
            "duplicate_monthly_observation",
            result.validation_issues["issue"].tolist(),
        )
        self.assertIn(
            "duplicate_target_observation",
            result.validation_issues["issue"].tolist(),
        )

    def test_each_eligible_appid_appears_once(self):
        games = [
            _game(901, "Jan 1, 2024"),
            _game(902, "Jan 1, 2024"),
        ]
        monthly = [
            _monthly_row(901, "Feb-24", 1),
            _monthly_row(902, "Feb-24", 2),
        ]

        result = _build(games, monthly)

        self.assertEqual(len(result.eligible_targets), 2)
        self.assertFalse(result.eligible_targets["AppID"].duplicated().any())
        self.assertEqual(
            result.eligible_targets["AppID"].tolist(),
            [901, 902],
        )


if __name__ == "__main__":
    unittest.main()
