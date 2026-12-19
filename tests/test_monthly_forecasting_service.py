"""Focused tests for the production monthly CCU prediction service."""

from datetime import date
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.launch_advisor.monthly_forecasting_service import (
    MINIMUM_HISTORY_MONTHS,
    predict_next_month_ccu,
)


class _Predictor:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, feature_result):
        return np.asarray([self.prediction], dtype=float)


def _recent_months(count=6, reference_date=None):
    anchor = pd.Period(reference_date or date.today(), freq="M")
    return [str(anchor - offset) for offset in range(count - 1, -1, -1)]


def _history(values, months=None, reference_date=None):
    if months is None:
        months = _recent_months(len(values), reference_date=reference_date)
    return pd.DataFrame({
        "month": months,
        "avg_players": values,
    })


class MonthlyForecastingServiceTests(unittest.TestCase):
    def test_growing_history_success(self):
        predictor = _Predictor(75.0)
        months = _recent_months(6)
        expected_target = str(pd.Period(months[-1], freq="M") + 1)
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            result = predict_next_month_ccu(
                "Growing Game",
                _history([10, 20, 30, 40, 50, 60], months=months),
            )

        self.assertEqual(result["game_name"], "Growing Game")
        self.assertEqual(result["input_month"], months[-1])
        self.assertEqual(result["prediction_month"], expected_target)
        self.assertEqual(result["consecutive_history_months"], 6)
        self.assertAlmostEqual(result["predicted_avg_ccu"], 75.0)

    def test_declining_history_success(self):
        predictor = _Predictor(35.0)
        months = _recent_months(6)
        expected_target = str(pd.Period(months[-1], freq="M") + 1)
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            result = predict_next_month_ccu(
                "Declining Game",
                _history([60, 50, 40, 30, 20, 10], months=months),
            )

        self.assertEqual(result["input_month"], months[-1])
        self.assertEqual(result["prediction_month"], expected_target)
        self.assertAlmostEqual(result["predicted_avg_ccu"], 35.0)

    def test_rejects_past_month_prediction_window(self):
        predictor = _Predictor(75.0)
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            with self.assertRaisesRegex(ValueError, "future calendar month"):
                predict_next_month_ccu(
                    "Old History Game",
                    _history(
                        [10, 20, 30, 40, 50, 60],
                        months=[
                            "2020-01",
                            "2020-02",
                            "2020-03",
                            "2020-04",
                            "2020-05",
                            "2020-06",
                        ],
                    ),
                )

    def test_rejects_observations_beyond_current_month(self):
        anchor = pd.Period(date.today(), freq="M")
        future_months = [str(anchor - 4 + offset) for offset in range(6)]
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=_Predictor(75.0),
        ):
            with self.assertRaisesRegex(ValueError, "cannot extend beyond"):
                predict_next_month_ccu(
                    "Future Input Game",
                    _history([10, 20, 30, 40, 50, 60], months=future_months),
                )

    def test_latest_zero_history_is_valid(self):
        predictor = _Predictor(0.0)
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            result = predict_next_month_ccu(
                "Zero Game",
                _history([10, 8, 6, 4, 2, 0]),
            )

        self.assertEqual(result["predicted_avg_ccu"], 0.0)
        self.assertEqual(result["consecutive_history_months"], 6)

    def test_fewer_than_six_consecutive_observations_is_rejected(self):
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=_Predictor(10.0),
        ):
            with self.assertRaisesRegex(ValueError, "six consecutive"):
                predict_next_month_ccu(
                    "Short Game",
                    _history([10, 20, 30, 40, 50]),
                )

    def test_missing_month_breaks_history_and_is_rejected(self):
        observations = _history(
            [10, 20, 30, 40, 50, 60],
            ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-07"],
        )
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=_Predictor(60.0),
        ):
            with self.assertRaisesRegex(ValueError, "six consecutive"):
                predict_next_month_ccu("Gap Game", observations)

    def test_duplicate_month_is_rejected(self):
        observations = _history(
            [10, 20, 30, 40, 50, 60],
            ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-05"],
        )
        with self.assertRaisesRegex(ValueError, "at most one"):
            predict_next_month_ccu("Duplicate Game", observations)

    def test_negative_ccu_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            predict_next_month_ccu(
                "Negative Game",
                _history([10, 20, 30, 40, 50, -1]),
            )

    def test_infinite_ccu_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            predict_next_month_ccu(
                "Infinite Game",
                _history([10, 20, 30, 40, 50, np.inf]),
            )

    def test_missing_ccu_does_not_count_toward_history(self):
        observations = _history(
            [10, 20, 30, 40, 50, np.nan],
        )
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=_Predictor(50.0),
        ):
            with self.assertRaisesRegex(ValueError, "six consecutive"):
                predict_next_month_ccu("Missing CCU Game", observations)

    def test_empty_game_name_is_rejected(self):
        for game_name in ("", "   ", None):
            with self.subTest(game_name=game_name):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    predict_next_month_ccu(
                        game_name,
                        _history([10, 20, 30, 40, 50, 60]),
                    )

    def test_next_month_and_result_fields_are_correct(self):
        predictor = _Predictor(88.0)
        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            result = predict_next_month_ccu(
                "  December Game  ",
                _history(
                    [100, 110, 120, 130, 140, 150],
                    ["2024-07", "2024-08", "2024-09", "2024-10", "2024-11", "2024-12"],
                ),
                reference_date=date(2024, 12, 15),
            )

        self.assertEqual(set(result), {
            "game_name",
            "input_month",
            "prediction_month",
            "predicted_avg_ccu",
            "consecutive_history_months",
        })
        self.assertEqual(result["game_name"], "December Game")
        self.assertEqual(result["input_month"], "2024-12")
        self.assertEqual(result["prediction_month"], "2025-01")
        self.assertEqual(result["consecutive_history_months"], 6)
        self.assertTrue(np.isfinite(result["predicted_avg_ccu"]))
        self.assertGreaterEqual(result["predicted_avg_ccu"], 0)

    def test_service_does_not_require_appid_or_external_match(self):
        predictor = _Predictor(44.0)
        observations = _history([10, 20, 30, 40, 50, 60])

        with patch(
            "src.launch_advisor.monthly_forecasting_service.load_production_predictor",
            return_value=predictor,
        ):
            result = predict_next_month_ccu("Unknown Steam Game", observations)

        self.assertNotIn("AppID", result)
        self.assertNotIn("release_date", result)
        self.assertEqual(result["game_name"], "Unknown Steam Game")


if __name__ == "__main__":
    unittest.main()
