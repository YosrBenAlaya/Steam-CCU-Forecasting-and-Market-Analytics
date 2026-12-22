"""Focused unit tests for the standalone game recommendation service."""

from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.steam_ccu.game_recommendations import (
    GameProfileInput,
    MonthlyCcuPoint,
    build_recommendation_catalog,
    clear_recommendation_catalog_cache,
    get_recommendation_catalog,
    lookup_game,
    recommend_for_profile,
    recommend_similar_games,
)


def _sample_games() -> pd.DataFrame:
    return pd.DataFrame([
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
            "Name": "Fleet Tactics",
            "Genres": "Strategy",
            "Categories": "Single-player",
            "Tags": "Tactical, Space",
        },
        {
            "AppID": 103,
            "Name": "Cozy Bakery",
            "Genres": "Casual, Simulation",
            "Categories": "Single-player",
            "Tags": "Relaxing, Cooking",
        },
        {
            "AppID": 104,
            "Name": "Duplicate Title",
            "Genres": "Action",
            "Categories": "Multi-player",
            "Tags": "Shooter",
        },
        {
            "AppID": 105,
            "Name": "Duplicate Title",
            "Genres": "Indie, Puzzle",
            "Categories": "Single-player",
            "Tags": "Logic",
        },
        {
            "AppID": 106,
            "Name": "Missing Tags Quest",
            "Genres": "Strategy, RPG",
            "Categories": "Single-player",
            "Tags": None,
        },
        {
            "AppID": 107,
            "Name": "No Metadata Game",
            "Genres": None,
            "Categories": float("nan"),
            "Tags": "",
        },
    ])


def _sample_monthly() -> pd.DataFrame:
    return pd.DataFrame([
        {"steam_appid": 100, "month": "Nov-25", "avg_players": 500.0},
        # Dec-25 intentionally omitted to test missing month handling
        {"steam_appid": 100, "month": "Jan-26", "avg_players": 0.0},
        {"steam_appid": 101, "month": "Nov-25", "avg_players": 300.0},
        {"steam_appid": 101, "month": "Dec-25", "avg_players": 350.0},
        {"steam_appid": 101, "month": "Jan-26", "avg_players": 400.0},
        # AppID 102 intentionally has no CCU history
        {"steam_appid": 103, "month": "Dec-25", "avg_players": 80.0},
    ])


class GameRecommendationsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = build_recommendation_catalog(
            _sample_games(),
            _sample_monthly(),
        )

    def test_exact_game_lookup(self) -> None:
        result = lookup_game(self.catalog, "Starlight Tactical")
        self.assertEqual(result.status, "matched")
        self.assertIsNotNone(result.game)
        self.assertEqual(result.game.app_id, 100)

    def test_case_insensitive_lookup(self) -> None:
        result = lookup_game(self.catalog, "  starlight tactical  ")
        self.assertEqual(result.status, "matched")
        self.assertIsNotNone(result.game)
        self.assertEqual(result.game.app_id, 100)
        self.assertEqual(result.game.name, "Starlight Tactical")

    def test_duplicate_game_names_return_ambiguous_candidates(self) -> None:
        result = lookup_game(self.catalog, "Duplicate Title")
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.game)
        self.assertEqual(
            [candidate.app_id for candidate in result.candidates],
            [104, 105],
        )

        rec_result = recommend_similar_games(self.catalog, "Duplicate Title")
        self.assertEqual(rec_result.lookup.status, "ambiguous")
        self.assertEqual(rec_result.recommendations, ())

        resolved = recommend_similar_games(self.catalog, app_id=104, limit=2)
        self.assertEqual(resolved.lookup.status, "matched")
        self.assertEqual(resolved.lookup.game.app_id, 104)

    def test_unknown_game_name_returns_not_found(self) -> None:
        result = recommend_similar_games(self.catalog, "Nonexistent Game 999")
        self.assertEqual(result.lookup.status, "not_found")
        self.assertIsNone(result.lookup.game)
        self.assertEqual(result.recommendations, ())
        self.assertIn("Nonexistent Game 999", result.lookup.message)

    def test_similarity_ranking_and_shared_attribute_explanations(self) -> None:
        result = recommend_similar_games(
            self.catalog,
            "Starlight Tactical",
            limit=3,
        )
        self.assertEqual(result.lookup.status, "matched")
        rec_ids = [rec.game.app_id for rec in result.recommendations]
        self.assertEqual(rec_ids[0], 101)
        self.assertIn(102, rec_ids)

        top = result.recommendations[0]
        self.assertGreater(top.similarity_score, result.recommendations[1].similarity_score)
        self.assertEqual(top.shared_genres, ("Strategy", "RPG"))
        self.assertEqual(top.shared_categories, ("Single-player", "Steam Cloud"))
        self.assertEqual(top.shared_tags, ("Tactical", "Turn-Based"))
        self.assertIn("Shared genres: Strategy, RPG", top.explanation)
        self.assertIn("Shared tags: Tactical, Turn-Based", top.explanation)

    def test_excludes_selected_game_and_respects_configurable_limit(self) -> None:
        result = recommend_similar_games(
            self.catalog,
            "Starlight Tactical",
            limit=2,
        )
        self.assertEqual(len(result.recommendations), 2)
        self.assertNotIn(
            100,
            [rec.game.app_id for rec in result.recommendations],
        )

        with self.assertRaises(ValueError):
            recommend_similar_games(self.catalog, "Starlight Tactical", limit=0)

    def test_handles_missing_genres_categories_or_tags_gracefully(self) -> None:
        missing_tags_result = recommend_similar_games(
            self.catalog,
            "Missing Tags Quest",
            limit=2,
        )
        self.assertEqual(missing_tags_result.lookup.status, "matched")
        self.assertGreater(len(missing_tags_result.recommendations), 0)
        self.assertEqual(missing_tags_result.recommendations[0].game.app_id, 100)
        self.assertEqual(
            missing_tags_result.recommendations[0].shared_tags,
            (),
        )

        no_metadata_result = recommend_similar_games(
            self.catalog,
            "No Metadata Game",
            limit=3,
        )
        self.assertEqual(no_metadata_result.recommendations, ())
        self.assertTrue(
            any("no genres, categories, or tags" in w for w in no_metadata_result.warnings)
        )

    def test_historical_ccu_preserves_months_zeroes_and_missing_values(self) -> None:
        result = recommend_similar_games(
            self.catalog,
            "Starlight Tactical",
            limit=2,
        )

        self.assertEqual(
            [(p.month, p.avg_players) for p in result.selected_ccu_history],
            [("2025-11", 500.0), ("2026-01", 0.0)],
        )

        comparison = result.ccu_comparison
        self.assertEqual(comparison.months, ("2025-11", "2025-12", "2026-01"))

        series_by_id = {series.app_id: series for series in comparison.series}
        self.assertEqual(
            series_by_id[100].values,
            (500.0, None, 0.0),
        )
        self.assertIsNone(series_by_id[100].values[1])
        self.assertEqual(series_by_id[100].values[2], 0.0)
        self.assertIsNotNone(series_by_id[100].values[2])

        self.assertEqual(
            series_by_id[101].values,
            (300.0, 350.0, 400.0),
        )

    def test_handles_games_without_ccu_history(self) -> None:
        selected_no_ccu = recommend_similar_games(
            self.catalog,
            "Fleet Tactics",
            limit=2,
        )
        self.assertEqual(selected_no_ccu.selected_ccu_history, ())
        self.assertTrue(
            any("No historical monthly CCU data" in w for w in selected_no_ccu.warnings)
        )

        series_by_id = {
            series.app_id: series
            for series in selected_no_ccu.ccu_comparison.series
        }
        self.assertFalse(series_by_id[102].has_ccu_history)
        self.assertEqual(series_by_id[102].observed_months, 0)
        self.assertTrue(all(val is None for val in series_by_id[102].values))

    def test_catalog_caching_loads_files_once_and_handles_games_header(self) -> None:
        clear_recommendation_catalog_cache()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                games_csv = tmp / "games.csv"
                monthly_csv = tmp / "steam_monthly_players.csv"

                games_csv.write_text(
                    "AppID,Name,DiscountDLC count,Genres,Categories,Tags\n"
                    '1,"Alpha",0,0,"Action","Single-player","Sci-Fi"\n'
                    '2,"Beta",0,0,"Action","Single-player","Sci-Fi, Indie"\n',
                    encoding="utf-8",
                )
                monthly_csv.write_text(
                    "steam_appid,month,avg_players\n"
                    "1,Jan-25,42.5\n",
                    encoding="utf-8",
                )

                with patch(
                    "src.steam_ccu.game_recommendations._load_games_for_catalog",
                    wraps=__import__(
                        "src.steam_ccu.game_recommendations",
                        fromlist=["_load_games_for_catalog"],
                    )._load_games_for_catalog,
                ) as load_games_spy:
                    first = get_recommendation_catalog(games_csv, monthly_csv)
                    second = get_recommendation_catalog(games_csv, monthly_csv)
                    clear_recommendation_catalog_cache()
                    third = get_recommendation_catalog(games_csv, monthly_csv)

                self.assertIs(first, second)
                self.assertIsNot(first, third)
                self.assertEqual(load_games_spy.call_count, 2)
                self.assertEqual(first.game_count, 2)
                self.assertEqual(first.games_with_ccu_count, 1)
        finally:
            clear_recommendation_catalog_cache()

    def test_rejects_negative_boolean_and_invalid_appids(self) -> None:
        games = pd.DataFrame([
            {"AppID": -5, "Name": "Negative ID", "Genres": "Action", "Categories": None, "Tags": None},
            {"AppID": True, "Name": "Bool True ID", "Genres": "Action", "Categories": None, "Tags": None},
            {"AppID": False, "Name": "Bool False ID", "Genres": "Action", "Categories": None, "Tags": None},
            {"AppID": 12.5, "Name": "Float ID", "Genres": "Action", "Categories": None, "Tags": None},
            {"AppID": "not-an-id", "Name": "Text ID", "Genres": "Action", "Categories": None, "Tags": None},
            {"AppID": 200, "Name": "Valid Game", "Genres": "Action", "Categories": None, "Tags": None},
        ])
        monthly = pd.DataFrame([
            {"steam_appid": -5, "month": "Jan-25", "avg_players": 10.0},
            {"steam_appid": True, "month": "Jan-25", "avg_players": 20.0},
            {"steam_appid": 200, "month": "Jan-25", "avg_players": 30.0},
        ])

        catalog = build_recommendation_catalog(games, monthly)
        self.assertEqual(catalog.game_count, 1)
        self.assertEqual(catalog.games_with_ccu_count, 1)
        self.assertIsNotNone(catalog.get_game(200))
        self.assertIsNone(catalog.get_game(-5))
        self.assertIsNone(catalog.get_game(1))
        self.assertIsNone(catalog.get_game(0))

        with self.assertRaises(ValueError):
            lookup_game(catalog, "", app_id=-1)
        with self.assertRaises(ValueError):
            lookup_game(catalog, "", app_id=True)
        with self.assertRaises(ValueError):
            lookup_game(catalog, "   ")
        with self.assertRaises(ValueError):
            recommend_similar_games(catalog, "Valid Game", limit=True)

        missing_id = lookup_game(catalog, "", app_id=99999)
        self.assertEqual(missing_id.status, "not_found")

    def test_skips_malformed_monthly_rows_without_inventing_zeroes(self) -> None:
        games = pd.DataFrame([
            {"AppID": 300, "Name": "Clean Game", "Genres": "Action", "Categories": "Single-player", "Tags": "Arcade"},
        ])
        monthly = pd.DataFrame([
            {"steam_appid": 300, "month": "Jan-25", "avg_players": -10.0},
            {"steam_appid": 300, "month": "Feb-25", "avg_players": "bad"},
            {"steam_appid": 300, "month": "Mar-25", "avg_players": float("inf")},
            {"steam_appid": 300, "month": "BadMonth", "avg_players": 50.0},
            {"steam_appid": 300, "month": "Apr-25", "avg_players": 0.0},
        ])

        catalog = build_recommendation_catalog(games, monthly)
        history = catalog.get_ccu_history(300)
        self.assertEqual([(p.month, p.avg_players) for p in history], [("2025-04", 0.0)])

    def test_handles_identical_and_conflicting_duplicate_ccu_rows(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": 400,
                "Name": "Target Game",
                "Genres": "Action, Indie",
                "Categories": "Single-player",
                "Tags": "Roguelike, Fast-Paced",
            },
            {
                "AppID": 401,
                "Name": "Peer Game",
                "Genres": "Action, Indie",
                "Categories": "Single-player",
                "Tags": "Roguelike",
            },
        ])
        monthly = pd.DataFrame([
            # Identical duplicate for 2025-01 -> retained once
            {"steam_appid": 400, "month": "Jan-25", "avg_players": 100.0},
            {"steam_appid": 400, "month": "Jan-25", "avg_players": 100.0},
            # Invalid NaN row + valid row for 2025-02 -> retains valid row
            {"steam_appid": 400, "month": "Feb-25", "avg_players": None},
            {"steam_appid": 400, "month": "Feb-25", "avg_players": 120.0},
            # Conflicting valid rows for 2025-03 -> excluded, not silently chosen
            {"steam_appid": 400, "month": "Mar-25", "avg_players": 150.0},
            {"steam_appid": 400, "month": "Mar-25", "avg_players": 260.0},
            # Conflicting valid row on recommended game for 2025-02
            {"steam_appid": 401, "month": "Feb-25", "avg_players": 80.0},
            {"steam_appid": 401, "month": "Feb-25", "avg_players": 95.0},
        ])

        catalog = build_recommendation_catalog(games, monthly)
        result = recommend_similar_games(catalog, "Target Game", limit=1)

        self.assertEqual(
            [(p.month, p.avg_players) for p in result.selected_ccu_history],
            [("2025-01", 100.0), ("2025-02", 120.0)],
        )
        self.assertEqual(catalog.get_ccu_conflicts(400), ("2025-03",))
        self.assertEqual(catalog.get_ccu_conflicts(401), ("2025-02",))

        series_by_id = {s.app_id: s for s in result.ccu_comparison.series}
        self.assertEqual(result.ccu_comparison.months, ("2025-01", "2025-02"))
        self.assertEqual(series_by_id[400].values, (100.0, 120.0))
        self.assertEqual(series_by_id[401].values, (None, None))
        self.assertFalse(series_by_id[401].has_ccu_history)
        self.assertTrue(
            any("Target Game" in w and "2025-03" in w for w in result.warnings)
        )
        self.assertTrue(
            any("Peer Game" in w and "2025-02" in w for w in result.warnings)
        )

    def test_sparse_metadata_emits_low_confidence_warning_without_changing_score(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": 500,
                "Name": "Sparse Title",
                "Genres": "Action",
                "Categories": None,
                "Tags": "Action",
            },
            {
                "AppID": 501,
                "Name": "Matching Action Title",
                "Genres": "Action",
                "Categories": "Single-player",
                "Tags": "Action",
            },
        ])
        monthly = pd.DataFrame(columns=["steam_appid", "month", "avg_players"])

        catalog = build_recommendation_catalog(games, monthly)
        result = recommend_similar_games(catalog, "Sparse Title", limit=2)

        self.assertEqual(len(result.recommendations), 1)
        self.assertEqual(result.recommendations[0].similarity_score, 1.0)
        self.assertTrue(
            any("Low-confidence similarity" in w and "1 distinct metadata token" in w for w in result.warnings)
        )

    def test_case_insensitive_duplicate_collision_tie_breaking_and_normalization(self) -> None:
        games = pd.DataFrame([
            {"AppID": 600, "Name": "CaseTitle", "Genres": "Action,  action , RPG", "Categories": "[]", "Tags": "Indie, indie"},
            {"AppID": 601, "Name": "casetitle", "Genres": "Action, RPG", "Categories": None, "Tags": "Indie"},
            {"AppID": 602, "Name": "Tied No CCU", "Genres": "Action, RPG", "Categories": None, "Tags": "Indie"},
            {"AppID": 603, "Name": "Tied With CCU", "Genres": "Action, RPG", "Categories": None, "Tags": "Indie"},
        ])
        monthly = pd.DataFrame([
            {"steam_appid": 603, "month": "Jan-24", "avg_players": 50.0},
            {"steam_appid": 601, "month": "Jan-26", "avg_players": 75.0},
        ])

        catalog = build_recommendation_catalog(games, monthly)

        # Case-insensitive query across "CaseTitle" & "casetitle" must be ambiguous
        ambiguous = lookup_game(catalog, "CASETITLE")
        self.assertEqual(ambiguous.status, "ambiguous")
        self.assertEqual([c.app_id for c in ambiguous.candidates], [601, 600])

        # Exact case-sensitive query resolves to AppID 600 and deduplicates normalized tokens
        result = recommend_similar_games(catalog, "CaseTitle", limit=3)
        self.assertEqual(result.lookup.status, "matched")
        self.assertEqual(result.lookup.game.genres, ("Action", "RPG"))
        self.assertEqual(result.lookup.game.categories, ())
        self.assertEqual(result.lookup.game.tags, ("Indie",))

        # Candidates 601, 603 (with CCU) rank ahead of 602 (without CCU) on exact score ties,
        # and non-overlapping CCU months (2024-01 and 2026-01) preserve None gaps.
        rec_ids = [r.game.app_id for r in result.recommendations]
        self.assertEqual(rec_ids, [601, 603, 602])
        self.assertEqual(result.ccu_comparison.months, ("2024-01", "2026-01"))
        series_by_id = {s.app_id: s for s in result.ccu_comparison.series}
        self.assertEqual(series_by_id[601].values, (None, 75.0))
        self.assertEqual(series_by_id[603].values, (50.0, None))
        self.assertEqual(series_by_id[602].values, (None, None))

        with self.assertRaises(ValueError):
            build_recommendation_catalog(pd.DataFrame({"AppID": [1]}), monthly)

    def test_profile_recommendations_top_five_weights_diffs_and_comparisons(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Match 1",
                "Release date": "Jan 10, 2024",
                "Price": 9.99,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player",
                "Tags": "Tactical, Sci-Fi",
            },
            {
                "AppID": 2,
                "Name": "Match 2",
                "Release date": "Jun 1, 2025",
                "Price": 24.99,
                "Genres": "Strategy",
                "Categories": "Single-player",
                "Tags": "Tactical, Sci-Fi",
            },
            {
                "AppID": 3,
                "Name": "Match 3",
                "Release date": "Mar 1, 2025",
                "Price": 14.99,
                "Genres": "Strategy, RPG",
                "Categories": "Co-op",
                "Tags": "Tactical",
            },
            {
                "AppID": 4,
                "Name": "Match 4",
                "Release date": "Dec 1, 2024",
                "Price": 0.0,
                "Genres": "Strategy",
                "Categories": "Single-player",
                "Tags": "Space",
            },
            {
                "AppID": 5,
                "Name": "Match 5",
                "Release date": "Feb 1, 2024",
                "Price": None,
                "Genres": "RPG",
                "Categories": "Single-player",
                "Tags": "Turn-Based",
            },
            {
                "AppID": 6,
                "Name": "Match 6",
                "Release date": "Jan 1, 2020",
                "Price": 4.99,
                "Genres": "RPG",
                "Categories": None,
                "Tags": None,
            },
            {
                "AppID": 7,
                "Name": "No CCU Perfect Match",
                "Release date": "Jan 1, 2025",
                "Price": 14.99,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player",
                "Tags": "Tactical, Sci-Fi",
            },
        ])
        monthly = pd.DataFrame([
            # Pre-launch observation (offset -1) for AppID 1 -> excluded from lifecycle with warning
            {"steam_appid": 1, "month": "Dec-23", "avg_players": 15.0},
            {"steam_appid": 1, "month": "Jan-24", "avg_players": 200.0},
            # Feb-24 (offset 1) missing -> None
            {"steam_appid": 1, "month": "Mar-24", "avg_players": 0.0},
            # Aug-24 (offset 7) outside 6m window, inside 12m window
            {"steam_appid": 1, "month": "Aug-24", "avg_players": 90.0},
            {"steam_appid": 2, "month": "Jun-25", "avg_players": 120.0},
            {"steam_appid": 2, "month": "Jul-25", "avg_players": 140.0},
            {"steam_appid": 3, "month": "Mar-25", "avg_players": 80.0},
            {"steam_appid": 3, "month": "Apr-25", "avg_players": 90.0},
            {"steam_appid": 4, "month": "Dec-24", "avg_players": 50.0},
            {"steam_appid": 4, "month": "Jan-25", "avg_players": 55.0},
            {"steam_appid": 5, "month": "Feb-24", "avg_players": 30.0},
            {"steam_appid": 5, "month": "Mar-24", "avg_players": 35.0},
            {"steam_appid": 6, "month": "Jan-20", "avg_players": 10.0},
        ])
        catalog = build_recommendation_catalog(games, monthly)

        options = catalog.get_metadata_options()
        self.assertEqual(options.genres, ("RPG", "Strategy"))
        self.assertEqual(options.categories, ("Co-op", "Single-player"))
        self.assertEqual(options.tags, ("Sci-Fi", "Space", "Tactical", "Turn-Based"))

        client_ccu_6m = tuple(
            MonthlyCcuPoint(month=f"2025-{m:02d}", avg_players=float(0 if m == 5 else m * 20))
            for m in range(3, 9)
        )
        client_ccu_12m = client_ccu_6m + (
            MonthlyCcuPoint(month="2025-09", avg_players=180.0),
            MonthlyCcuPoint(month="2025-10", avg_players=190.0),
            MonthlyCcuPoint(month="2025-11", avg_players=200.0),
            MonthlyCcuPoint(month="2025-12", avg_players=210.0),
            MonthlyCcuPoint(month="2026-01", avg_players=220.0),
            MonthlyCcuPoint(month="2026-02", avg_players=230.0),
        )
        ref_date = date(2026, 4, 15)

        profile_6m = GameProfileInput(
            game_name="My Unreleased Game",
            launch_date="2025-03-01",
            price=14.99,
            genres=("Strategy", "RPG"),
            categories=("Single-player",),
            tags=("Tactical", "Sci-Fi"),
            monthly_ccu=client_ccu_6m,
        )
        res_6m = recommend_for_profile(
            catalog,
            profile_6m,
            comparison_period="6m",
            reference_date=ref_date,
        )
        self.assertEqual(len(res_6m.recommendations), 5)
        self.assertEqual(res_6m.recommendations[0].game.app_id, 1)
        self.assertEqual(res_6m.recommendations[0].similarity_score, 1.0)
        self.assertEqual(res_6m.recommendations[0].price_comparison.direction, "lower")
        self.assertEqual(res_6m.recommendations[0].price_comparison.difference, -5.0)
        self.assertEqual(res_6m.recommendations[0].launch_date_comparison.relation, "earlier")
        self.assertEqual(res_6m.recommendations[0].launch_date_comparison.difference_months, -14)

        # Match 2 differs by missing RPG genre and is higher priced, later launch
        rec2 = res_6m.recommendations[1]
        self.assertEqual(rec2.game.app_id, 2)
        self.assertEqual(rec2.similarity_score, round(0.50 * 1.0 + 0.30 * 0.5 + 0.20 * 1.0, 6))
        self.assertEqual(rec2.missing_from_recommended_genres, ("RPG",))
        self.assertEqual(rec2.extra_in_recommended_genres, ())
        self.assertEqual(rec2.price_comparison.direction, "higher")
        self.assertEqual(rec2.launch_date_comparison.relation, "later")

        # Match 3 has same price and same launch date
        rec3 = res_6m.recommendations[2]
        self.assertEqual(rec3.price_comparison.direction, "same")
        self.assertEqual(rec3.launch_date_comparison.relation, "same")
        self.assertEqual(rec3.extra_in_recommended_categories, ("Co-op",))
        self.assertEqual(rec3.missing_from_recommended_categories, ("Single-player",))

        # Match 5 has unknown price (eligible because it has post-launch CCU)
        rec5 = next(r for r in res_6m.recommendations if r.game.app_id == 5)
        self.assertEqual(rec5.price_comparison.direction, "unknown")
        self.assertEqual(rec5.launch_date_comparison.relation, "earlier")
        # Perfect metadata match without CCU (AppID 7) must be excluded
        self.assertNotIn(7, [r.game.app_id for r in res_6m.recommendations])

        # Lifecycle alignment in 6m window includes client series first, preserves gaps (None) and genuine 0.0
        self.assertEqual(res_6m.lifecycle_ccu_comparison.month_offsets, (0, 1, 2, 3, 4, 5))
        self.assertEqual(res_6m.lifecycle_ccu_comparison.series[0].role, "client")
        self.assertEqual(res_6m.lifecycle_ccu_comparison.series[0].values[2], 0.0)
        series_by_id = {s.app_id: s for s in res_6m.lifecycle_ccu_comparison.series}
        self.assertEqual(series_by_id[1].values, (200.0, None, 0.0, None, None, None))
        self.assertEqual(series_by_id[1].skipped_pre_launch_months, 1)
        self.assertEqual(series_by_id[2].values, (120.0, 140.0, None, None, None, None))
        self.assertTrue(any("Pre-launch CCU" in w for w in res_6m.warnings))

        # 12m window includes offset 7 (Aug-24: 90.0) for AppID 1
        profile_12m = GameProfileInput(
            game_name="My Unreleased Game",
            launch_date="2025-03-01",
            price=14.99,
            genres=("Strategy", "RPG"),
            categories=("Single-player",),
            tags=("Tactical", "Sci-Fi"),
            monthly_ccu=client_ccu_12m,
        )
        res_12m = recommend_for_profile(
            catalog,
            profile_12m,
            comparison_period="12m",
            reference_date=ref_date,
        )
        series_12m = {s.app_id: s for s in res_12m.lifecycle_ccu_comparison.series}
        self.assertEqual(len(res_12m.lifecycle_ccu_comparison.month_offsets), 12)
        self.assertEqual(series_12m[1].values[7], 90.0)

        # "all" uses the MINIMUM max offset across the client and all eligible
        # recommended games with usable post-launch CCU:
        # client=12, AppID 1=7, AppID 2=1, AppID 3=1, AppID 4=1, AppID 5=1
        # -> common window must be M+0 .. M+1 (not M+0 .. M+7)
        profile_all = GameProfileInput(
            game_name="My Unreleased Game",
            launch_date="2025-03-01",
            price=14.99,
            genres=("Strategy", "RPG"),
            categories=("Single-player",),
            tags=("Tactical", "Sci-Fi"),
            monthly_ccu=client_ccu_12m + (MonthlyCcuPoint(month="2026-03", avg_players=240.0),),
        )
        res_all = recommend_for_profile(
            catalog,
            profile_all,
            comparison_period="all",
            reference_date=ref_date,
        )
        self.assertEqual(res_all.lifecycle_ccu_comparison.month_offsets, (0, 1))
        self.assertIn("minimum available span", res_all.lifecycle_ccu_comparison.coverage_note)
        self.assertNotIn("no usable post-launch CCU history", res_all.lifecycle_ccu_comparison.coverage_note)
        series_all = {s.app_id: s for s in res_all.lifecycle_ccu_comparison.series}
        self.assertEqual(series_all[1].values, (200.0, None))
        self.assertEqual(series_all[2].values, (120.0, 140.0))
        self.assertTrue(series_all[3].has_ccu_history)
        self.assertEqual(series_all[3].values, (80.0, 90.0))

        # Validation errors: bad date, future date, negative price, empty/custom metadata, bad CCU
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "bad-date", 10.0, ("Strategy",), ("Single-player",), ("Tactical",), client_ccu_6m), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2026-04-10", 10.0, ("Strategy",), ("Single-player",), ("Tactical",), ()), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-12-01", 10.0, ("Strategy",), ("Single-player",), ("Tactical",), ()), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", -1.0, ("Strategy",), ("Single-player",), ("Tactical",), client_ccu_6m), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", 0.0, (), ("Single-player",), ("Tactical",), client_ccu_6m), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", 0.0, ("NotACatalogGenre",), ("Single-player",), ("Tactical",), client_ccu_6m), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", 0.0, ("Strategy",), ("Single-player",), ("Tactical",), client_ccu_6m[:-1]), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", 0.0, ("Strategy",), ("Single-player",), ("Tactical",), client_ccu_6m + (client_ccu_6m[0],)), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, GameProfileInput(None, "2025-03-01", 0.0, ("Strategy",), ("Single-player",), ("Tactical",), (MonthlyCcuPoint("2025-03", -5.0),) + client_ccu_6m[1:]), comparison_period="6m", reference_date=ref_date)
        with self.assertRaises(ValueError):
            recommend_for_profile(catalog, profile_6m, comparison_period="99m", reference_date=ref_date)  # type: ignore[arg-type]

    def test_all_period_uses_minimum_common_offset_and_preserves_none_and_zero(self) -> None:
        games = pd.DataFrame([
            {
                "AppID": i,
                "Name": f"Peer {i}",
                "Release date": "Jan 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy",
                "Categories": "Single-player",
                "Tags": "Tactical",
            }
            for i in range(1, 6)
        ])
        monthly = pd.DataFrame([
            # Peer 1: M+0..M+5, missing M+1, genuine zero at M+2
            {"steam_appid": 1, "month": "Jan-24", "avg_players": 100.0},
            {"steam_appid": 1, "month": "Mar-24", "avg_players": 0.0},
            {"steam_appid": 1, "month": "Jun-24", "avg_players": 80.0},
            # Peer 2: M+0..M+3 (shortest eligible peer -> bounds window to M+0..M+3)
            {"steam_appid": 2, "month": "Jan-24", "avg_players": 200.0},
            {"steam_appid": 2, "month": "Feb-24", "avg_players": 210.0},
            {"steam_appid": 2, "month": "Apr-24", "avg_players": 190.0},
            # Peer 3: M+0..M+10 (must be truncated to M+0..M+3)
            {"steam_appid": 3, "month": "Jan-24", "avg_players": 300.0},
            {"steam_appid": 3, "month": "Nov-24", "avg_players": 400.0},
            # Peer 4: only pre-launch observation -> excluded, must not shrink window
            {"steam_appid": 4, "month": "Dec-23", "avg_players": 50.0},
            # Peer 5: no CCU history -> excluded, must not shrink window
        ])
        catalog = build_recommendation_catalog(games, monthly)
        client_ccu = tuple(
            MonthlyCcuPoint(month=f"2025-{m:02d}", avg_players=float(0 if m == 3 else m * 10))
            for m in range(1, 9)
        )
        profile = GameProfileInput(
            game_name="Client Game",
            launch_date="2025-01-01",
            price=10.0,
            genres=("Strategy",),
            categories=("Single-player",),
            tags=("Tactical",),
            monthly_ccu=client_ccu,
        )
        result = recommend_for_profile(
            catalog,
            profile,
            comparison_period="all",
            reference_date=date(2025, 9, 15),
        )
        lc = result.lifecycle_ccu_comparison
        self.assertEqual([r.game.app_id for r in result.recommendations], [1, 2, 3])
        self.assertTrue(
            any("Only 3 similar games with usable historical post-launch CCU data" in w for w in result.warnings)
        )
        self.assertEqual(lc.month_offsets, (0, 1, 2, 3))
        by_id = {s.app_id: s for s in lc.series}
        self.assertEqual(by_id[-1].values, (10.0, 20.0, 0.0, 40.0))
        self.assertEqual(by_id[1].values, (100.0, None, 0.0, None))
        self.assertEqual(by_id[2].values, (200.0, 210.0, None, 190.0))
        self.assertEqual(by_id[3].values, (300.0, None, None, None))
        self.assertNotIn(4, by_id)
        self.assertNotIn(5, by_id)

    def test_profile_recommendations_excludes_ineligible_and_preserves_metadata(self) -> None:
        games = pd.DataFrame([
            # Ineligible: no CCU at all (perfect metadata match)
            {
                "AppID": 10,
                "Name": "No CCU",
                "Release date": "Jan 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player, Co-op",
                "Tags": "Tactical, Sci-Fi",
            },
            # Ineligible: only pre-launch CCU (perfect metadata match)
            {
                "AppID": 11,
                "Name": "Prelaunch Only",
                "Release date": "Jun 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player, Co-op",
                "Tags": "Tactical, Sci-Fi",
            },
            # Ineligible: missing release date (even with CCU rows)
            {
                "AppID": 12,
                "Name": "Missing Release Date",
                "Release date": None,
                "Price": 10.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player, Co-op",
                "Tags": "Tactical, Sci-Fi",
            },
            # Ineligible: only conflicting duplicate CCU row
            {
                "AppID": 13,
                "Name": "Conflicting Only",
                "Release date": "Jan 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player, Co-op",
                "Tags": "Tactical, Sci-Fi",
            },
            # Eligible #1: exact match on tags (0.50), genres (0.30), categories (0.20) = 1.0
            {
                "AppID": 21,
                "Name": "Eligible Zero CCU",
                "Release date": "Jan 1, 2024",
                "Price": 10.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player, Co-op",
                "Tags": "Tactical, Sci-Fi",
            },
            # Eligible #2: tags=0.5 (1/2), genres=1.0, categories=0.5 (1/2) -> 0.25 + 0.30 + 0.10 = 0.65
            {
                "AppID": 22,
                "Name": "Eligible Mid",
                "Release date": "Feb 1, 2024",
                "Price": 15.0,
                "Genres": "Strategy, RPG",
                "Categories": "Single-player",
                "Tags": "Tactical",
            },
            # Eligible #3: tags=0.0, genres=0.5 (1/2), categories=0.5 (1/2) -> 0.15 + 0.10 = 0.25
            {
                "AppID": 23,
                "Name": "Eligible Low",
                "Release date": "Mar 1, 2024",
                "Price": 20.0,
                "Genres": "Strategy",
                "Categories": "Co-op",
                "Tags": "Horror",
            },
        ])
        monthly = pd.DataFrame([
            {"steam_appid": 11, "month": "May-24", "avg_players": 500.0},
            {"steam_appid": 12, "month": "Jan-24", "avg_players": 500.0},
            {"steam_appid": 13, "month": "Jan-24", "avg_players": 10.0},
            {"steam_appid": 13, "month": "Jan-24", "avg_players": 90.0},
            # Genuine zero at M+0 counts as usable post-launch observation
            {"steam_appid": 21, "month": "Jan-24", "avg_players": 0.0},
            {"steam_appid": 22, "month": "Feb-24", "avg_players": 50.0},
            {"steam_appid": 23, "month": "Mar-24", "avg_players": 25.0},
        ])
        catalog = build_recommendation_catalog(games, monthly)
        client_ccu = tuple(
            MonthlyCcuPoint(month=f"2025-{m:02d}", avg_players=float(m * 10))
            for m in range(1, 7)
        )
        profile = GameProfileInput(
            game_name="Client Metadata Check",
            launch_date="2025-01-01",
            price=12.0,
            genres=("Strategy", "RPG"),
            categories=("Single-player", "Co-op"),
            tags=("Tactical", "Sci-Fi"),
            monthly_ccu=client_ccu,
        )
        result = recommend_for_profile(
            catalog,
            profile,
            comparison_period="6m",
            reference_date=date(2025, 8, 15),
        )
        # All selected metadata preserved
        self.assertEqual(result.input_profile.genres, ("Strategy", "RPG"))
        self.assertEqual(result.input_profile.categories, ("Single-player", "Co-op"))
        self.assertEqual(result.input_profile.tags, ("Tactical", "Sci-Fi"))

        # Only the 3 eligible games are returned, ranked by exact weighted Jaccard
        self.assertEqual([r.game.app_id for r in result.recommendations], [21, 22, 23])
        self.assertEqual(
            [r.similarity_score for r in result.recommendations],
            [1.0, 0.65, 0.25],
        )
        self.assertTrue(
            any("Only 3 similar games with usable historical post-launch CCU data" in w for w in result.warnings)
        )
        # Genuine zero at M+0 preserved for AppID 21
        series_by_id = {s.app_id: s for s in result.lifecycle_ccu_comparison.series}
        self.assertEqual(series_by_id[21].values[0], 0.0)
        self.assertIsNone(series_by_id[21].values[1])

        # Zero eligible matches for Horror + no matching eligible game? Build a no-eligible catalog:
        no_eligible_catalog = build_recommendation_catalog(
            games.iloc[:2].copy(),
            monthly.iloc[:1].copy(),
        )
        empty_result = recommend_for_profile(
            no_eligible_catalog,
            profile,
            comparison_period="6m",
            reference_date=date(2025, 8, 15),
        )
        self.assertEqual(empty_result.recommendations, ())
        self.assertTrue(
            any("No games with usable historical post-launch CCU data" in w for w in empty_result.warnings)
        )

    def test_load_games_for_catalog_rejects_empty_csv(self) -> None:
        from src.steam_ccu.game_recommendations import _load_games_for_catalog

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_csv = Path(tmpdir) / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty or missing a header row"):
                _load_games_for_catalog(empty_csv)

            blank_csv = Path(tmpdir) / "blank.csv"
            blank_csv.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty or missing a header row"):
                _load_games_for_catalog(blank_csv)

    def test_score_weighted_jaccard_returns_empty_for_zero_active_weight(self) -> None:
        from src.steam_ccu.game_recommendations import _score_weighted_jaccard

        games = pd.DataFrame([
            {
                "AppID": 1,
                "Name": "Alpha",
                "Genres": "Action",
                "Categories": "Single-player",
                "Tags": "Indie",
            },
        ])
        monthly = pd.DataFrame(columns=["steam_appid", "month", "avg_players"])
        catalog = build_recommendation_catalog(games, monthly)

        self.assertEqual(
            _score_weighted_jaccard(catalog, [("tags", 0.0, ("indie",))]),
            [],
        )
        self.assertEqual(_score_weighted_jaccard(catalog, []), [])


if __name__ == "__main__":
    unittest.main()
