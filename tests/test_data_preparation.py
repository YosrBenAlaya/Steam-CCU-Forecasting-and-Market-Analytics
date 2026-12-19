"""Focused tests for raw-data loading and prepared output files."""

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.launch_advisor.data_preparation import load_games, run_preparation


class DataPreparationTests(unittest.TestCase):
    def test_load_games_splits_the_malformed_discount_header(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            games_path = Path(temporary_directory) / "games.csv"
            with games_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "AppID",
                    "Name",
                    "Release date",
                    "DiscountDLC count",
                ])
                writer.writerow([
                    101,
                    "Example Game",
                    "Jan 15, 2024",
                    "10%",
                    2,
                ])

            games = load_games(games_path)

        self.assertIn("Discount", games.columns)
        self.assertIn("DLC count", games.columns)
        self.assertEqual(games.loc[0, "Discount"], "10%")
        self.assertEqual(games.loc[0, "DLC count"], 2)

    def test_preparation_saves_eligible_targets_and_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            games_path = root / "games.csv"
            monthly_path = root / "steam_monthly_players.csv"
            output_path = root / "processed"

            with games_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "AppID",
                    "Name",
                    "Release date",
                    "DiscountDLC count",
                ])
                writer.writerows([
                    [201, "Zero Target", "Jan 15, 2024", "0%", 0],
                    [202, "Missing Target", "Jan 31, 2024", "0%", 0],
                ])

            pd.DataFrame([
                {"steam_appid": 201, "month": "Feb-24", "avg_players": 0},
                {"steam_appid": 202, "month": "Mar-24", "avg_players": 5},
            ]).to_csv(monthly_path, index=False)

            result = run_preparation(
                games_path=games_path,
                monthly_path=monthly_path,
                output_dir=output_path,
            )

            targets_path = output_path / "eligible_target_games.csv"
            summary_path = output_path / "target_validation_summary.csv"
            issues_path = output_path / "target_validation_issues.csv"
            self.assertTrue(targets_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(issues_path.is_file())

            saved_targets = pd.read_csv(targets_path)
            saved_summary = pd.read_csv(summary_path)

        self.assertEqual(saved_targets["AppID"].tolist(), [201])
        self.assertEqual(saved_targets.loc[0, "target_avg_ccu"], 0)
        eligible_count = saved_summary.loc[
            saved_summary["check"] == "eligible_target_rows", "value"
        ].iloc[0]
        self.assertEqual(int(eligible_count), 1)
        missing_status_count = result.population_status[
            "population_status"
        ].eq("missing_target_month").sum()
        self.assertEqual(missing_status_count, 1)


if __name__ == "__main__":
    unittest.main()
