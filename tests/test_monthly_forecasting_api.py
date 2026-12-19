"""Focused tests for the client-facing FastAPI endpoints."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.launch_advisor.api import app


client = TestClient(app)
SERVICE_PATH = "src.launch_advisor.api.predict_next_month_ccu"


def _request_body():
    return {
        "game_name": "Example Game",
        "observations": [
            {"month": f"2024-{month:02d}", "avg_players": month * 10}
            for month in range(1, 7)
        ],
    }


class MonthlyForecastingApiTests(unittest.TestCase):
    def test_health_endpoint(self):
        response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_successful_prediction_delegates_to_service(self):
        result = {
            "game_name": "Example Game",
            "input_month": "2024-06",
            "prediction_month": "2024-07",
            "predicted_avg_ccu": 72.5,
            "consecutive_history_months": 6,
        }
        body = _request_body()

        with patch(SERVICE_PATH, return_value=result) as predict:
            response = client.post("/api/predict", json=body)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        predict.assert_called_once()
        self.assertEqual(predict.call_args.args[0], body["game_name"])
        self.assertEqual(
            predict.call_args.args[1],
            body["observations"],
        )

    def test_missing_or_blank_game_name_is_rejected(self):
        for game_name in (None, "", "   "):
            with self.subTest(game_name=game_name):
                body = _request_body()
                if game_name is None:
                    body.pop("game_name")
                else:
                    body["game_name"] = game_name
                response = client.post("/api/predict", json=body)
                self.assertEqual(response.status_code, 422)

    def test_missing_observation_fields_are_rejected(self):
        for observation in (
            {"avg_players": 10},
            {"month": "2024-01"},
        ):
            with self.subTest(observation=observation):
                body = _request_body()
                body["observations"][0] = observation
                response = client.post("/api/predict", json=body)
                self.assertEqual(response.status_code, 422)

    def test_invalid_observation_types_are_rejected(self):
        invalid_observations = (
            {"month": 202401, "avg_players": 10},
            {"month": "2024-01", "avg_players": "not-a-number"},
        )
        for observation in invalid_observations:
            with self.subTest(observation=observation):
                body = _request_body()
                body["observations"][0] = observation
                response = client.post("/api/predict", json=body)
                self.assertEqual(response.status_code, 422)

    def test_service_validation_error_returns_422(self):
        with patch(
            SERVICE_PATH,
            side_effect=ValueError(
                "At least six consecutive monthly observations are required."
            ),
        ):
            response = client.post("/api/predict", json=_request_body())

        self.assertEqual(response.status_code, 422)
        self.assertIn("six consecutive", response.json()["detail"])

    def test_invalid_ccu_values_return_422_from_service_validation(self):
        body = _request_body()
        body["observations"][-1]["avg_players"] = -1
        with patch(
            SERVICE_PATH,
            side_effect=ValueError(
                "Observed avg_players values must be finite and nonnegative."
            ),
        ):
            response = client.post("/api/predict", json=body)
        self.assertEqual(response.status_code, 422)

    def test_missing_model_returns_generic_503_without_path(self):
        private_path = "C:\\private\\models\\final_model.joblib"
        with patch(
            SERVICE_PATH,
            side_effect=FileNotFoundError(private_path),
        ):
            response = client.post("/api/predict", json=_request_body())

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "Production prediction model is unavailable.",
        )
        self.assertNotIn(private_path, response.text)

    def test_cors_allows_local_react_origins(self):
        for origin in (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ):
            with self.subTest(origin=origin):
                response = client.get(
                    "/api/health",
                    headers={"Origin": origin},
                )
                self.assertEqual(
                    response.headers["access-control-allow-origin"],
                    origin,
                )


    def test_historical_past_observations_return_422_from_service(self):
        body = {
            "game_name": "Historical Game",
            "observations": [
                {"month": f"2020-{month:02d}", "avg_players": month * 10}
                for month in range(1, 7)
            ],
        }
        response = client.post("/api/predict", json=body)
        self.assertEqual(response.status_code, 422)
        self.assertIn("future calendar month", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
