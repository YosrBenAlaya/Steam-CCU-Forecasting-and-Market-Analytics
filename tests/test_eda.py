"""Focused tests for EDA joins, list parsing, and descriptive calculations."""

import unittest

import numpy as np
import pandas as pd

from src.launch_advisor.eda import (
    build_eda_tables,
    calculate_iqr_outliers,
    calculate_target_distribution,
    join_eligible_targets,
    parse_list_items,
)


class EdaTests(unittest.TestCase):
    def test_left_join_preserves_targets_and_reports_unmatched_metadata(self):
        metadata = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Game One",
                "Release date": "Jan 15, 2024",
                "Price": 2.99,
            },
        ])
        targets = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Game One",
                "Release date": "Jan 15, 2024",
                "target_month": "2024-02",
                "target_avg_ccu": 0,
            },
            {
                "AppID": 2,
                "Name": "Missing Metadata",
                "Release date": "Feb 15, 2024",
                "target_month": "2024-03",
                "target_avg_ccu": 5,
            },
        ])

        joined, summary = join_eligible_targets(metadata, targets)

        self.assertEqual(len(joined), 2)
        self.assertEqual(joined["AppID"].nunique(), 2)
        self.assertEqual(joined.loc[0, "target_avg_ccu"], 0)
        unmatched = summary.loc[
            summary["check"] == "unmatched_eligible_records", "value"
        ].iloc[0]
        self.assertEqual(unmatched, 1)

    def test_duplicate_metadata_appids_stop_the_join(self):
        metadata = pd.DataFrame([
            {"AppID": 1, "Name": "Game", "Release date": "Jan 1, 2024"},
            {"AppID": 1, "Name": "Duplicate", "Release date": "Jan 1, 2024"},
        ])
        targets = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Game",
                "Release date": "Jan 1, 2024",
                "target_month": "2024-02",
                "target_avg_ccu": 1,
            },
        ])

        with self.assertRaisesRegex(ValueError, "prevent row multiplication"):
            join_eligible_targets(metadata, targets)

    def test_list_parser_handles_bracketed_and_comma_separated_values(self):
        self.assertEqual(
            parse_list_items("['English', 'French']"),
            ["English", "French"],
        )
        self.assertEqual(
            parse_list_items("Action,Indie"),
            ["Action", "Indie"],
        )
        self.assertEqual(parse_list_items("[]"), [])
        self.assertEqual(parse_list_items(np.nan), [])
        self.assertEqual(
            parse_list_items("['K'iche', 'English']", "Supported languages"),
            ["K'iche", "English"],
        )
        self.assertEqual(
            parse_list_items("[OneManBand]", "Developers"),
            ["[OneManBand]"],
        )

    def test_target_summary_keeps_zero_and_reports_skew_statistics(self):
        summary = calculate_target_distribution(pd.Series([0.0, 1.0, 3.0]))
        metrics = summary.set_index("metric")["value"]

        self.assertEqual(metrics["count"], 3)
        self.assertEqual(metrics["zero_target_count"], 1)
        self.assertAlmostEqual(metrics["zero_target_percent"], 100 / 3)
        self.assertAlmostEqual(metrics["median"], 1.0)
        self.assertEqual(metrics["maximum"], 3.0)

    def test_iqr_flags_are_reported_without_removing_observations(self):
        data = pd.DataFrame({"target_avg_ccu": [0.0, 1.0, 2.0, 100.0]})

        flags = calculate_iqr_outliers(data, ["target_avg_ccu"])

        self.assertEqual(len(data), 4)
        self.assertEqual(flags.loc[0, "upper_flag_count"], 1)
        self.assertEqual(
            flags.loc[0, "decision"],
            "Flag for inspection only; keep valid observations.",
        )

    def test_target_associations_exclude_forbidden_fields(self):
        data = pd.DataFrame({
            "AppID": [1, 2, 3],
            "Name": ["One", "Two", "Three"],
            "Release date": ["Jan 1, 2022", "Jan 1, 2023", "Jan 1, 2024"],
            "target_month": ["2022-02", "2023-02", "2024-02"],
            "target_avg_ccu": [0.0, 4.0, 100.0],
            "Price": [0.0, 2.99, 9.99],
            "Required age": [0, 13, 18],
            "Developers": ["Studio A", "Studio A, Studio B", "Studio C"],
            "Publishers": ["Pub A", "Pub B", "Pub C"],
            "Genres": ["Action,Indie", "Indie", "Action"],
            "Categories": ["Single-player", "Multi-player", "Single-player"],
            "Windows": [True, True, True],
            "Mac": [False, True, False],
            "Linux": [False, False, True],
            "Peak CCU": [10, 20, 30],
            "Tags": ["Action", "Indie", "Action"],
        })

        tables = build_eda_tables(data, pd.DataFrame())
        associated_fields = set(tables["spearman_associations"]["field"])

        self.assertIn("Price", associated_fields)
        self.assertNotIn("Peak CCU", associated_fields)
        self.assertNotIn("Tags", associated_fields)
        register = tables["feature_availability_register"].set_index("field")
        self.assertEqual(register.loc["Peak CCU", "classification"], "A — forbidden")
        self.assertEqual(
            register.loc["Name", "classification"],
            "C — descriptive/display-only",
        )


if __name__ == "__main__":
    unittest.main()
