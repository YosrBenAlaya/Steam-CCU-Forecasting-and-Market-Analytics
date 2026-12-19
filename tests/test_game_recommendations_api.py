"""Focused FastAPI tests for game search and recommendation endpoints."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

from src.launch_advisor.api import app
from src.launch_advisor.game_recommendations import build_recommendation_catalog


client = TestClient(app)
CATALOG_PATH = "src.launch_advisor.api.get_recommendation_catalog"
PREDICT_PATH = "src.launch_advisor.api.predict_next_month_ccu"


def _synthetic_catalog():
    games = pd.DataFrame([
        {
            "AppID": 100,
            "Name": "Starlight Tactical",
            "Genres": "Strategy, RPG",
            "Categories": "Single-player, Steam Cloud",
            "Tags": "Tactical, Turn-Based, Sci-Fi",
        },
        {
            "AppID": 101,
            "Name": "Orbital Command",
            "Genres": "Strategy, RPG",
            "Categories": "Single-player, Steam Cloud",
            "Tags": "Tactical, Turn-Based, Space",
        },
        {
            "AppID": 102,
            "Name": "Duplicate Title",
            "Genres": "Action",
            "Categories": "Single-player",
            "Tags": "Shooter",
        },
        {
            "AppID": 103,
            "Name": "Duplicate Title",
            "Genres": "Puzzle",
            "Categories": "Single-player",
            "Tags": "Logic",
        },
        {
            "AppID": 104,
            "Name": "Sparse Title",
            "Genres": "Strategy",
            "Categories": None,
            "Tags": None,
        },
    ])
    monthly = pd.DataFrame([
        {"steam_appid": 100, "month": "Nov-25", "avg_players": 500.0},
        # Dec-25 omitted -> None (JSON null) in aligned comparison
        {"steam_appid": 100, "month": "Jan-26", "avg_players": 0.0},
        # Conflicting duplicate for 2026-02 -> excluded with warning
        {"steam_appid": 100, "month": "Feb-26", "avg_players": 40.0},
        {"steam_appid": 100, "month": "Feb-26", "avg_players": 90.0},
        {"steam_appid": 101, "month": "Nov-25", "avg_players": 300.0},
        {"steam_appid": 101, "month": "Dec-25", "avg_players": 350.0},
        {"steam_appid": 101, "month": "Jan-26", "avg_players": 400.0},
    ])
    return build_recommendation_catalog(games, monthly)


class GameRecommendationsApiTests(unittest.TestCase):
    def test_successful_exact_and_case_insensitive_search(self) -> None:
        catalog = _synthetic_catalog()
        with patch(CATALOG_PATH, return_value=catalog):
            exact = client.get("/api/games/search", params={"q": "Starlight Tactical"})
            insensitive = client.get(
                "/api/games/search",
                params={"q": "  starlight tactical "},
            )

        self.assertEqual(exact.status_code, 200)
        payload = exact.json()
        self.assertEqual(payload["status"], "matched")
        self.assertEqual(payload["game"]["app_id"], 100)
        self.assertEqual(payload["game"]["name"], "Starlight Tactical")
        self.assertEqual(len(payload["candidates"]), 1)

        self.assertEqual(insensitive.status_code, 200)
        self.assertEqual(insensitive.json()["status"], "matched")
        self.assertEqual(insensitive.json()["game"]["app_id"], 100)

    def test_ambiguous_and_not_found_searches_and_blank_query(self) -> None:
        catalog = _synthetic_catalog()
        with patch(CATALOG_PATH, return_value=catalog):
            ambiguous = client.get(
                "/api/games/search",
                params={"q": "Duplicate Title"},
            )
            missing = client.get(
                "/api/games/search",
                params={"q": "Unknown Title"},
            )
            blank = client.get("/api/games/search", params={"q": "   "})
            empty = client.get("/api/games/search", params={"q": ""})

        self.assertEqual(ambiguous.status_code, 200)
        ambiguous_body = ambiguous.json()
        self.assertEqual(ambiguous_body["status"], "ambiguous")
        self.assertIsNone(ambiguous_body["game"])
        self.assertEqual(
            [c["app_id"] for c in ambiguous_body["candidates"]],
            [102, 103],
        )

        self.assertEqual(missing.status_code, 200)
        missing_body = missing.json()
        self.assertEqual(missing_body["status"], "not_found")
        self.assertIsNone(missing_body["game"])
        self.assertEqual(missing_body["candidates"], [])

        self.assertEqual(blank.status_code, 422)
        self.assertEqual(empty.status_code, 422)

    def test_successful_recommendations_with_ccu_null_zero_and_warnings(self) -> None:
        catalog = _synthetic_catalog()
        with patch(CATALOG_PATH, return_value=catalog):
            response = client.get(
                "/api/games/100/recommendations",
                params={"limit": 1},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["selected_game"]["app_id"], 100)
        self.assertEqual(len(body["recommendations"]), 1)

        rec = body["recommendations"][0]
        self.assertEqual(rec["app_id"], 101)
        self.assertEqual(rec["name"], "Orbital Command")
        self.assertGreater(rec["similarity_score"], 0.0)
        self.assertEqual(rec["shared_genres"], ["Strategy", "RPG"])
        self.assertEqual(rec["shared_categories"], ["Single-player", "Steam Cloud"])
        self.assertEqual(rec["shared_tags"], ["Tactical", "Turn-Based"])
        self.assertIn("Shared genres: Strategy, RPG", rec["explanation"])

        comparison = body["ccu_comparison"]
        self.assertEqual(comparison["months"], ["2025-11", "2025-12", "2026-01"])
        series_by_id = {s["app_id"]: s for s in comparison["series"]}
        self.assertEqual(series_by_id[100]["values"], [500.0, None, 0.0])
        self.assertEqual(series_by_id[101]["values"], [300.0, 350.0, 400.0])

        self.assertTrue(
            any("2026-02" in warning for warning in body["warnings"])
        )

    def test_sparse_metadata_warning_exposed_in_recommendations_endpoint(self) -> None:
        catalog = _synthetic_catalog()
        with patch(CATALOG_PATH, return_value=catalog):
            response = client.get("/api/games/104/recommendations")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(
            any("Low-confidence similarity" in w for w in body["warnings"])
        )
        self.assertTrue(
            any("No historical monthly CCU data" in w for w in body["warnings"])
        )

    def test_unknown_invalid_appid_and_invalid_limit(self) -> None:
        catalog = _synthetic_catalog()
        with patch(CATALOG_PATH, return_value=catalog):
            unknown = client.get("/api/games/999999/recommendations")
            negative_id = client.get("/api/games/-1/recommendations")
            non_int_id = client.get("/api/games/abc/recommendations")
            zero_limit = client.get(
                "/api/games/100/recommendations",
                params={"limit": 0},
            )
            excess_limit = client.get(
                "/api/games/100/recommendations",
                params={"limit": 100},
            )

        self.assertEqual(unknown.status_code, 404)
        self.assertIn("999999", unknown.json()["detail"])
        self.assertEqual(negative_id.status_code, 422)
        self.assertEqual(non_int_id.status_code, 422)
        self.assertEqual(zero_limit.status_code, 422)
        self.assertEqual(excess_limit.status_code, 422)

    def test_service_exceptions_return_503_and_422_without_leaking_paths(self) -> None:
        private_path = "C:\\private\\data\\games.csv"
        with patch(CATALOG_PATH, side_effect=FileNotFoundError(private_path)):
            search_503 = client.get("/api/games/search", params={"q": "Alpha"})
            rec_503 = client.get("/api/games/100/recommendations")

        self.assertEqual(search_503.status_code, 503)
        self.assertEqual(
            search_503.json()["detail"],
            "Game recommendation catalog is unavailable.",
        )
        self.assertNotIn(private_path, search_503.text)

        self.assertEqual(rec_503.status_code, 503)
        self.assertEqual(
            rec_503.json()["detail"],
            "Game recommendation catalog is unavailable.",
        )
        self.assertNotIn(private_path, rec_503.text)

        with patch(CATALOG_PATH, side_effect=ValueError("Invalid catalog column")):
            rec_422 = client.get("/api/games/100/recommendations")
        self.assertEqual(rec_422.status_code, 422)
        self.assertEqual(rec_422.json()["detail"], "Invalid catalog column")

    def test_existing_health_and_predict_endpoints_remain_functional(self) -> None:
        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        expected = {
            "game_name": "Example Game",
            "input_month": "2024-06",
            "prediction_month": "2024-07",
            "predicted_avg_ccu": 72.5,
            "consecutive_history_months": 6,
        }
        body = {
            "game_name": "Example Game",
            "observations": [
                {"month": f"2024-{month:02d}", "avg_players": month * 10}
                for month in range(1, 7)
            ],
        }
        with patch(PREDICT_PATH, return_value=expected):
            predict = client.post("/api/predict", json=body)

        self.assertEqual(predict.status_code, 200)
        self.assertEqual(predict.json(), expected)

    def test_metadata_options_and_profile_recommendations_endpoints(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": i,
                "Name": f"Peer {i}",
                "Release date": f"Jan 1, {2020 + i}",
                "Price": float(i * 5),
                "Genres": "Strategy, Indie",
                "Categories": "Single-player",
                "Tags": "Tactical, Turn-Based",
            }
            for i in range(1, 7)
        ])
        monthly = pd.DataFrame([
            {"steam_appid": 1, "month": "Jan-21", "avg_players": 100.0},
            {"steam_appid": 1, "month": "Mar-21", "avg_players": 0.0},
            {"steam_appid": 2, "month": "Jan-22", "avg_players": 250.0},
            {"steam_appid": 3, "month": "Jan-23", "avg_players": 180.0},
            {"steam_appid": 4, "month": "Jan-24", "avg_players": 90.0},
            {"steam_appid": 5, "month": "Jan-25", "avg_players": 60.0},
            # Peer 6 has no CCU history and must be excluded
        ])
        catalog = build_recommendation_catalog(games, monthly)

        valid_ccu = [
            {"month": f"2025-{m:02d}", "avg_players": 0 if m == 2 else m * 15}
            for m in range(1, 7)
        ]

        with patch(CATALOG_PATH, return_value=catalog):
            options_resp = client.get("/api/games/metadata-options")
            profile_resp = client.post(
                "/api/recommendations/profile",
                json={
                    "game_name": "Concept Tactics",
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": ["Strategy"],
                    "categories": ["Single-player"],
                    "tags": ["Tactical", "Turn-Based"],
                    "monthly_ccu": valid_ccu,
                    "comparison_period": "6m",
                },
            )
            bad_period = client.post(
                "/api/recommendations/profile",
                json={
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": ["Strategy"],
                    "categories": ["Single-player"],
                    "tags": ["Tactical"],
                    "monthly_ccu": valid_ccu,
                    "comparison_period": "invalid",
                },
            )
            empty_meta = client.post(
                "/api/recommendations/profile",
                json={
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": [],
                    "categories": [],
                    "tags": [],
                    "monthly_ccu": valid_ccu,
                },
            )
            custom_meta = client.post(
                "/api/recommendations/profile",
                json={
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": ["Invented Genre"],
                    "categories": ["Single-player"],
                    "tags": ["Tactical"],
                    "monthly_ccu": valid_ccu,
                    "comparison_period": "6m",
                },
            )
            missing_ccu = client.post(
                "/api/recommendations/profile",
                json={
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": ["Strategy"],
                    "categories": ["Single-player"],
                    "tags": ["Tactical"],
                    "monthly_ccu": valid_ccu[:-1],
                    "comparison_period": "6m",
                },
            )

        self.assertEqual(options_resp.status_code, 200)
        self.assertEqual(options_resp.json()["genres"], ["Indie", "Strategy"])
        self.assertEqual(options_resp.json()["tags"], ["Tactical", "Turn-Based"])

        self.assertEqual(profile_resp.status_code, 200)
        body = profile_resp.json()
        self.assertEqual(body["comparison_period"], "6m")
        self.assertEqual(len(body["recommendations"]), 5)
        self.assertEqual(body["input_profile"]["game_name"], "Concept Tactics")
        self.assertEqual(len(body["input_profile"]["monthly_ccu"]), 6)
        self.assertEqual(body["input_profile"]["monthly_ccu"][1]["avg_players"], 0.0)
        self.assertEqual(
            body["recommendations"][0]["extra_in_recommended_genres"],
            ["Indie"],
        )
        self.assertEqual(
            body["recommendations"][0]["price_comparison"]["direction"],
            "lower",
        )
        self.assertEqual(
            body["recommendations"][0]["launch_date_comparison"]["relation"],
            "earlier",
        )
        lifecycle = body["lifecycle_ccu_comparison"]
        self.assertEqual(lifecycle["month_offsets"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(lifecycle["series"][0]["role"], "client")
        self.assertEqual(lifecycle["client_month_count"], 6)
        self.assertIn("coverage_note", lifecycle)
        s1 = next(s for s in lifecycle["series"] if s["app_id"] == 1)
        self.assertEqual(s1["values"], [100.0, None, 0.0, None, None, None])

        self.assertEqual(bad_period.status_code, 422)
        self.assertEqual(empty_meta.status_code, 422)
        self.assertEqual(custom_meta.status_code, 422)
        self.assertEqual(missing_ccu.status_code, 422)

        with patch(CATALOG_PATH, side_effect=FileNotFoundError("secret")):
            missing_503 = client.get("/api/games/metadata-options")
            prof_503 = client.post(
                "/api/recommendations/profile",
                json={
                    "launch_date": "2026-06-01",
                    "price": 10.0,
                    "genres": ["Action"],
                },
            )
        self.assertEqual(missing_503.status_code, 503)
        self.assertEqual(prof_503.status_code, 503)

    def test_profile_recommendations_fewer_than_five_eligible_and_metadata_preservation(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Eligible One",
                "Release date": "Jan 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy, Indie",
                "Categories": "Single-player",
                "Tags": "Tactical, Turn-Based",
            },
            {
                "AppID": 2,
                "Name": "Eligible Two",
                "Release date": "Jan 1, 2024",
                "Price": 20.0,
                "Genres": "Strategy",
                "Categories": "Single-player",
                "Tags": "Tactical",
            },
            {
                "AppID": 3,
                "Name": "Ineligible No CCU",
                "Release date": "Jan 1, 2024",
                "Price": 15.0,
                "Genres": "Strategy, Indie",
                "Categories": "Single-player",
                "Tags": "Tactical, Turn-Based",
            },
            {
                "AppID": 4,
                "Name": "Ineligible Prelaunch",
                "Release date": "Jun 1, 2024",
                "Price": 15.0,
                "Genres": "Strategy, Indie",
                "Categories": "Single-player",
                "Tags": "Tactical, Turn-Based",
            },
        ])
        monthly = pd.DataFrame([
            {"steam_appid": 1, "month": "Jan-24", "avg_players": 0.0},
            {"steam_appid": 2, "month": "Jan-24", "avg_players": 75.0},
            {"steam_appid": 4, "month": "May-24", "avg_players": 300.0},
        ])
        catalog = build_recommendation_catalog(games, monthly)
        valid_ccu = [
            {"month": f"2025-{m:02d}", "avg_players": m * 10}
            for m in range(1, 7)
        ]

        with patch(CATALOG_PATH, return_value=catalog):
            resp = client.post(
                "/api/recommendations/profile",
                json={
                    "game_name": "Metadata API Check",
                    "launch_date": "2025-01-15",
                    "price": 15.0,
                    "genres": ["Strategy", "Indie"],
                    "categories": ["Single-player"],
                    "tags": ["Tactical", "Turn-Based"],
                    "monthly_ccu": valid_ccu,
                    "comparison_period": "6m",
                },
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["input_profile"]["genres"], ["Strategy", "Indie"])
        self.assertEqual(body["input_profile"]["categories"], ["Single-player"])
        self.assertEqual(body["input_profile"]["tags"], ["Tactical", "Turn-Based"])
        self.assertEqual([r["app_id"] for r in body["recommendations"]], [1, 2])
        self.assertEqual(body["recommendations"][0]["similarity_score"], 1.0)
        self.assertEqual(
            body["recommendations"][1]["similarity_score"],
            round(0.5 * 0.5 + 0.3 * 0.5 + 0.2 * 1.0, 6),
        )
        self.assertTrue(
            any(
                "Only 2 similar games with usable historical post-launch CCU data" in w
                for w in body["warnings"]
            )
        )


if __name__ == "__main__":
    unittest.main()
