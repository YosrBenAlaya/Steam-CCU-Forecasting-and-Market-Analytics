"""Focused synthetic tests for controlled metadata experiments."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.launch_advisor.monthly_forecasting_metadata_experiments import (
    BASELINE_FEATURES,
    CONFIGURATION_METADATA_FIELDS,
    add_metadata_features,
    build_shared_validation_comparison,
    chronological_split,
    configuration_coverage,
    join_metadata,
    parse_multilabel,
    parse_release_month,
    select_metadata_configuration,
)


def _training_frame(months, target_values):
    rows = []
    for index, (month, target) in enumerate(zip(months, target_values)):
        input_month = pd.Period(month, freq="M") - 1
        row = {
            "AppID": 100 + index % 2,
            "Name": f"Game {index % 2}",
            "input_month": str(input_month),
            "target_month": month,
            "target_avg_players": target,
        }
        row.update({
            feature: float(index + 1)
            for feature in BASELINE_FEATURES
        })
        rows.append(row)
    return pd.DataFrame(rows)


class MonthlyForecastingMetadataExperimentsTests(unittest.TestCase):
    def test_join_uses_appid_not_name(self):
        training = pd.DataFrame({
            "AppID": [10, 20],
            "Name": ["Same Name", "Same Name"],
        })
        games = pd.DataFrame({
            "AppID": [10, 20],
            "Name": ["One", "Two"],
            "Price": [9.99, 0.0],
        })

        joined = join_metadata(training, games)
        self.assertEqual(joined["Price"].tolist(), [9.99, 0.0])
        self.assertTrue(joined["metadata_match"].all())

    def test_join_leaves_unmatched_games_missing(self):
        training = pd.DataFrame({
            "AppID": [10, 999],
            "Name": ["A", "B"],
        })
        games = pd.DataFrame({
            "AppID": [10],
            "Name": ["A"],
            "Price": [9.99],
        })

        joined = join_metadata(training, games)
        self.assertFalse(joined.loc[joined["AppID"].eq(999), "metadata_match"].iloc[0])

    def test_multilabel_parser_handles_missing_and_comma_lists(self):
        self.assertEqual(parse_multilabel(None), ())
        self.assertEqual(
            parse_multilabel("Action, Adventure, Indie"),
            ("Action", "Adventure", "Indie"),
        )

    def test_release_age_is_calendar_month_difference(self):
        frame = pd.DataFrame({
            "AppID": [1],
            "Name": ["A"],
            "input_month": ["2024-03"],
            "Release date": ["Nov 15, 2023"],
        })
        joined = join_metadata(frame, pd.DataFrame({
            "AppID": [1],
            "Name": ["A"],
            "Release date": ["Nov 15, 2023"],
        }))
        self.assertEqual(joined["game_age_months"].iloc[0], 4)

    def test_missing_release_date_leaves_age_missing(self):
        self.assertIsNone(parse_release_month(None))
        self.assertIsNone(parse_release_month("TBA"))

    def test_all_configurations_have_explicit_metadata_fields(self):
        self.assertEqual(
            tuple(CONFIGURATION_METADATA_FIELDS),
            (
                "baseline",
                "genres",
                "price_f2p",
                "categories",
                "genres_price_f2p_categories",
                "all_useful_metadata",
                "release_date_game_age",
            ),
        )

    def test_metadata_coverage_removes_only_missing_required_fields(self):
        data = pd.DataFrame({
            "AppID": [1, 2, 3],
            "Genres": ["Action", np.nan, "RPG"],
            "Categories": ["Single-player", "Multi-player", np.nan],
            "Price": [10.0, np.nan, 0.0],
            "Windows": [1.0, 1.0, 1.0],
            "Mac": [0.0, 0.0, np.nan],
            "Linux": [0.0, 0.0, 0.0],
            "Required age": [0.0, 0.0, 0.0],
            "game_age_months": [1.0, np.nan, 3.0],
        })

        genres, genre_mask = configuration_coverage(data, "genres")
        standard, standard_mask = configuration_coverage(
            data,
            "genres_price_f2p_categories",
        )
        age, age_mask = configuration_coverage(
            data,
            "release_date_game_age",
        )

        self.assertEqual(genres["AppID"].tolist(), [1, 3])
        self.assertEqual(standard["AppID"].tolist(), [1])
        self.assertEqual(age["AppID"].tolist(), [1, 3])
        self.assertTrue(np.isfinite(genre_mask.sum()))

    def test_metadata_feature_encoding_is_training_vocabulary_only(self):
        training = pd.DataFrame({
            "Genres": ["Action, Indie", "RPG"],
            "Categories": ["Single-player", "Multi-player"],
            "Price": [10.0, 20.0],
            "free_to_play": [0.0, 0.0],
        })
        validation = pd.DataFrame({
            "Genres": ["Future Genre"],
            "Categories": ["Unknown Category"],
            "Price": [0.0],
            "free_to_play": [1.0],
        })
        for column in BASELINE_FEATURES:
            training[column] = 1.0
            validation[column] = 1.0

        genres = tuple(sorted({
            label
            for value in training["Genres"]
            for label in parse_multilabel(value)
        }))
        categories = tuple(sorted({
            label
            for value in training["Categories"]
            for label in parse_multilabel(value)
        }))
        validation_features = add_metadata_features(
            validation,
            "genres_price_f2p_categories",
            genres,
            categories,
        )
        self.assertNotIn("Genre=Future Genre", validation_features)
        self.assertNotIn("Category=Unknown Category", validation_features)
        self.assertIn("Genre=Action", validation_features)
        self.assertIn("Category=Single-player", validation_features)
        self.assertEqual(validation_features["free_to_play"].iloc[0], 1.0)

    def test_chronological_split_reuses_boundaries_and_alignment(self):
        frame = _training_frame(
            [
                "2023-09",
                "2023-10",
                "2024-09",
                "2024-10",
                "2025-09",
            ],
            [10, 20, 30, 40, 50],
        )
        splits = chronological_split(frame)
        self.assertEqual(len(splits["training"]), 1)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 2)

        misaligned = frame.copy()
        misaligned.loc[0, "input_month"] = "2023-07"
        with self.assertRaisesRegex(ValueError, "one calendar month"):
            chronological_split(misaligned)

    def test_baseline_features_do_not_include_metadata(self):
        forbidden = {
            "AppID",
            "Name",
            "Release date",
            "Genres",
            "Categories",
            "Tags",
            "Price",
            "game_age_months",
            "Windows",
            "Mac",
            "Linux",
        }
        self.assertTrue(forbidden.isdisjoint(set(BASELINE_FEATURES)))

    def test_paired_comparison_uses_intersection_and_reports_group_counts(self):
        prediction_rows = []
        for config_index, configuration in enumerate(
            tuple(CONFIGURATION_METADATA_FIELDS)[1:]
        ):
            row_ids = [1, 2, 3] if config_index == 0 else [1, 2]
            for variant in ("baseline", "metadata"):
                for row_id in row_ids:
                    actual = {1: 1.0, 2: 10.0, 3: 50.0}[row_id]
                    offset = 5.0 if variant == "baseline" else 3.0
                    prediction_rows.append({
                        "_experiment_row_id": row_id,
                        "AppID": 100 + row_id,
                        "target_month": "2024-01",
                        "actual_target": actual,
                        "predicted_target": actual + offset,
                        "configuration": configuration,
                        "variant": variant,
                    })

        coverage = pd.DataFrame([
            {
                "configuration": configuration,
                "validation_rows": 3 if index == 0 else 2,
                "validation_games": 3 if index == 0 else 2,
            }
            for index, configuration in enumerate(
                CONFIGURATION_METADATA_FIELDS
            )
        ])
        paired, cohort, groups = build_shared_validation_comparison(
            pd.DataFrame(prediction_rows),
            coverage,
            min_rows=2,
            min_games=2,
        )

        self.assertEqual(len(paired), 6)
        self.assertEqual(cohort["_experiment_row_id"].tolist(), [1, 2])
        self.assertTrue(paired["shared_validation_row_count"].eq(2).all())
        self.assertTrue(paired["shared_validation_game_count"].eq(2).all())
        self.assertTrue(paired["absolute_mae_improvement"].eq(2.0).all())
        self.assertEqual(set(groups["ccu_group"]), {"Low", "Medium", "High"})
        self.assertTrue(groups["row_count"].between(0, 2).all())

    def test_shared_cohort_must_meet_minimum_size(self):
        prediction_rows = []
        for configuration in tuple(CONFIGURATION_METADATA_FIELDS)[1:]:
            for variant in ("baseline", "metadata"):
                prediction_rows.append({
                    "_experiment_row_id": 1,
                    "AppID": 101,
                    "target_month": "2024-01",
                    "actual_target": 10.0,
                    "predicted_target": 11.0,
                    "configuration": configuration,
                    "variant": variant,
                })
        coverage = pd.DataFrame([
            {
                "configuration": configuration,
                "validation_rows": 1,
                "validation_games": 1,
            }
            for configuration in CONFIGURATION_METADATA_FIELDS
        ])

        with self.assertRaisesRegex(ValueError, "too small"):
            build_shared_validation_comparison(
                pd.DataFrame(prediction_rows),
                coverage,
                min_rows=2,
                min_games=2,
            )

    def test_selection_uses_paired_gain_then_coverage_tie_breakers(self):
        comparison = pd.DataFrame([
            {
                "configuration": "genres",
                "percent_mae_improvement": 10.0,
                "absolute_mae_improvement": 1.0,
                "metadata_validation_row_coverage_percent": 90.0,
                "metadata_validation_game_coverage_percent": 90.0,
                "shared_validation_row_count": 100,
                "shared_validation_game_count": 40,
            },
            {
                "configuration": "categories",
                "percent_mae_improvement": 10.0,
                "absolute_mae_improvement": 1.0,
                "metadata_validation_row_coverage_percent": 95.0,
                "metadata_validation_game_coverage_percent": 92.0,
                "shared_validation_row_count": 100,
                "shared_validation_game_count": 40,
            },
            {
                "configuration": "price_f2p",
                "percent_mae_improvement": 9.0,
                "absolute_mae_improvement": 5.0,
                "metadata_validation_row_coverage_percent": 100.0,
                "metadata_validation_game_coverage_percent": 100.0,
                "shared_validation_row_count": 100,
                "shared_validation_game_count": 40,
            },
        ])

        selected, reason = select_metadata_configuration(comparison)

        self.assertEqual(selected, "categories")
        self.assertIn("paired validation percentage", reason)


if __name__ == "__main__":
    unittest.main()
