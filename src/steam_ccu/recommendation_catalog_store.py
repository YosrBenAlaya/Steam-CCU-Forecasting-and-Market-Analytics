"""Compact SQLite copy of the recommendation catalog.

The raw games file is hundreds of megabytes because it includes descriptions,
languages, screenshots, and other columns the recommender never reads. This
module stores only the values the existing recommendation code already
computed, then reads those values per request.

The parsers, similarity weights, and ranking rules stay in
``game_recommendations.py``. This file only saves and reloads their results.
"""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.steam_ccu.data_preparation import PROCESSED_PATH
from src.steam_ccu.game_recommendations import (
    GameRecord,
    MetadataOptions,
    MonthlyCcuPoint,
)


# Runtime file used by the API when it is present.
RECOMMENDATION_CATALOG_DB = PROCESSED_PATH / "recommendation_catalog.sqlite"
SCHEMA_VERSION = 1

# Unit-separator-free JSON keeps token order and characters such as commas.
_TOKEN_FIELDS = ("genres", "categories", "tags")


class RecommendationCatalogMissing(FileNotFoundError):
    """Raised when production cannot find the compact runtime catalog.

    ``public_detail`` is safe to show in an API response: it names the
    artifact but does not include the machine-specific absolute path.
    """

    public_detail = (
        "Recommendation runtime catalog is missing: "
        "data/processed/recommendation_catalog.sqlite. "
        "The production API does not fall back to the raw CSV files."
    )

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"{self.public_detail} Expected file: {path}.")


def is_production_runtime() -> bool:
    """Return True on Render or when the app is explicitly marked production.

    Render sets the ``RENDER`` environment variable to ``true``. A missing
    runtime catalog must fail in that environment instead of loading the raw
    CSV files into memory.
    """
    app_env = os.environ.get("STEAM_CCU_ENV", "").strip().lower()
    if app_env == "production":
        return True
    render = os.environ.get("RENDER", "").strip().lower()
    return render in {"1", "true", "yes", "on"}


def _pack_float(value: float) -> bytes:
    """Store one IEEE-754 double exactly as Python already computed it."""
    return struct.pack("<d", float(value))


def _unpack_float(value: object) -> float:
    """Read a float stored by ``_pack_float``."""
    if not isinstance(value, (bytes, bytearray)):
        raise TypeError("Expected an exact float blob in the runtime catalog.")
    return struct.unpack("<d", bytes(value))[0]


def _encode_tokens(values: Sequence[str]) -> str:
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))


def _decode_tokens(value: object) -> Tuple[str, ...]:
    if not isinstance(value, str):
        raise TypeError("Expected a JSON token list in the runtime catalog.")
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise TypeError("Runtime catalog token list is invalid.")
    return tuple(parsed)


def _connect_writer(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode = OFF")
    connection.execute("PRAGMA synchronous = OFF")
    connection.execute("PRAGMA temp_store = MEMORY")
    return connection


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE catalog_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE games (
            app_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            genres TEXT NOT NULL,
            genres_norm TEXT NOT NULL,
            categories TEXT NOT NULL,
            categories_norm TEXT NOT NULL,
            tags TEXT NOT NULL,
            tags_norm TEXT NOT NULL,
            release_date TEXT,
            price BLOB,
            has_ccu_history INTEGER NOT NULL,
            n_genres INTEGER NOT NULL,
            n_categories INTEGER NOT NULL,
            n_tags INTEGER NOT NULL
        );

        CREATE TABLE monthly_ccu (
            app_id INTEGER NOT NULL,
            month TEXT NOT NULL,
            avg_players BLOB NOT NULL,
            PRIMARY KEY (app_id, month)
        ) WITHOUT ROWID;

        CREATE TABLE ccu_conflicts (
            app_id INTEGER NOT NULL,
            month TEXT NOT NULL,
            position INTEGER NOT NULL,
            PRIMARY KEY (app_id, position)
        ) WITHOUT ROWID;

        CREATE TABLE token_postings (
            field TEXT NOT NULL,
            token TEXT NOT NULL,
            app_id INTEGER NOT NULL,
            PRIMARY KEY (field, token, app_id)
        ) WITHOUT ROWID;

        CREATE TABLE name_exact (
            name TEXT NOT NULL,
            app_id INTEGER NOT NULL,
            PRIMARY KEY (name, app_id)
        ) WITHOUT ROWID;

        CREATE TABLE name_casefold (
            name_key TEXT NOT NULL,
            app_id INTEGER NOT NULL,
            PRIMARY KEY (name_key, app_id)
        ) WITHOUT ROWID;

        CREATE TABLE post_launch_ccu (
            app_id INTEGER PRIMARY KEY
        ) WITHOUT ROWID;

        CREATE TABLE metadata_options (
            field TEXT NOT NULL,
            position INTEGER NOT NULL,
            label TEXT NOT NULL,
            PRIMARY KEY (field, position)
        ) WITHOUT ROWID;
        """
    )


def write_runtime_catalog(catalog: object, destination: Path) -> None:
    """Write a prepared catalog to SQLite without changing its values.

    The write goes to a temporary file first and then replaces the destination,
    so a failed build does not leave a half-written database in place.
    """
    snapshot = catalog.export_runtime_snapshot()
    games: Dict[int, GameRecord] = snapshot["games"]  # type: ignore[assignment]
    ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]] = snapshot["ccu_by_id"]  # type: ignore[assignment]
    conflicts_by_id: Dict[int, Tuple[str, ...]] = snapshot["conflicts_by_id"]  # type: ignore[assignment]
    post_launch_ids: Iterable[int] = snapshot["post_launch_ids"]  # type: ignore[assignment]
    options: MetadataOptions = snapshot["metadata_options"]  # type: ignore[assignment]

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".building")
    if temporary_path.exists():
        temporary_path.unlink()

    connection = _connect_writer(temporary_path)
    try:
        _create_schema(connection)
        connection.execute("BEGIN")
        connection.execute(
            "INSERT INTO catalog_meta (key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        _insert_games(connection, games)
        _insert_monthly(connection, ccu_by_id)
        _insert_conflicts(connection, conflicts_by_id)
        _insert_post_launch(connection, post_launch_ids)
        _insert_metadata_options(connection, options)
        connection.commit()
    except Exception:
        connection.close()
        if temporary_path.exists():
            temporary_path.unlink()
        raise
    else:
        connection.close()

    temporary_path.replace(destination)


def _insert_games(
    connection: sqlite3.Connection,
    games: Dict[int, GameRecord],
) -> None:
    game_rows = []
    exact_rows = []
    casefold_rows = []
    posting_rows = []

    for record in games.values():
        game_rows.append((
            record.app_id,
            record.name,
            _encode_tokens(record.genres),
            _encode_tokens(record._norm_genres),
            _encode_tokens(record.categories),
            _encode_tokens(record._norm_categories),
            _encode_tokens(record.tags),
            _encode_tokens(record._norm_tags),
            record.release_date,
            None if record.price is None else _pack_float(record.price),
            1 if record.has_ccu_history else 0,
            len(record._norm_genres),
            len(record._norm_categories),
            len(record._norm_tags),
        ))
        exact_name = record.name.strip()
        exact_rows.append((exact_name, record.app_id))
        casefold_rows.append((exact_name.casefold(), record.app_id))
        for field, tokens in (
            ("genres", record._norm_genres),
            ("categories", record._norm_categories),
            ("tags", record._norm_tags),
        ):
            for token in tokens:
                posting_rows.append((field, token, record.app_id))

    connection.executemany(
        """
        INSERT INTO games (
            app_id, name, genres, genres_norm, categories, categories_norm,
            tags, tags_norm, release_date, price, has_ccu_history,
            n_genres, n_categories, n_tags
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        game_rows,
    )
    connection.executemany(
        "INSERT INTO name_exact (name, app_id) VALUES (?, ?)",
        exact_rows,
    )
    connection.executemany(
        "INSERT INTO name_casefold (name_key, app_id) VALUES (?, ?)",
        casefold_rows,
    )
    connection.executemany(
        "INSERT INTO token_postings (field, token, app_id) VALUES (?, ?, ?)",
        posting_rows,
    )


def _insert_monthly(
    connection: sqlite3.Connection,
    ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]],
) -> None:
    rows = [
        (app_id, point.month, _pack_float(point.avg_players))
        for app_id, history in ccu_by_id.items()
        for point in history
    ]
    connection.executemany(
        "INSERT INTO monthly_ccu (app_id, month, avg_players) VALUES (?, ?, ?)",
        rows,
    )


def _insert_conflicts(
    connection: sqlite3.Connection,
    conflicts_by_id: Dict[int, Tuple[str, ...]],
) -> None:
    rows = [
        (app_id, month, position)
        for app_id, months in conflicts_by_id.items()
        for position, month in enumerate(months)
    ]
    connection.executemany(
        "INSERT INTO ccu_conflicts (app_id, month, position) VALUES (?, ?, ?)",
        rows,
    )


def _insert_post_launch(
    connection: sqlite3.Connection,
    post_launch_ids: Iterable[int],
) -> None:
    connection.executemany(
        "INSERT INTO post_launch_ccu (app_id) VALUES (?)",
        [(int(app_id),) for app_id in post_launch_ids],
    )


def _insert_metadata_options(
    connection: sqlite3.Connection,
    options: MetadataOptions,
) -> None:
    rows = []
    for field, labels in (
        ("genres", options.genres),
        ("categories", options.categories),
        ("tags", options.tags),
    ):
        rows.extend((field, position, label) for position, label in enumerate(labels))
    connection.executemany(
        "INSERT INTO metadata_options (field, position, label) VALUES (?, ?, ?)",
        rows,
    )


class SqliteRecommendationCatalog:
    """Recommendation catalog that reads one SQLite file on demand.

    Game text and monthly histories stay in the database. Scoring loads only
    the small per-game counts and the post-launch id set, which is enough to
    keep the existing weighted Jaccard formula.
    """

    def __init__(self, path: Path) -> None:
        resolved = path.resolve()
        if not resolved.is_file():
            raise RecommendationCatalogMissing(resolved)
        connection = sqlite3.connect(
            f"{resolved.as_uri()}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        version_row = connection.execute(
            "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
        ).fetchone()
        if version_row is None or int(version_row["value"]) != SCHEMA_VERSION:
            connection.close()
            raise ValueError(
                f"{resolved.name} is not a readable recommendation runtime "
                f"catalog (expected schema version {SCHEMA_VERSION})."
            )
        self.path = resolved
        self._conn = connection
        self._lock = threading.Lock()
        self._closed = False
        self._game_count: Optional[int] = None
        self._games_with_ccu_count: Optional[int] = None
        self._options: Optional[MetadataOptions] = None
        self._profiles: Optional[Dict[int, Tuple[bool, Tuple[int, int, int]]]] = None
        self._post_launch_ids: Optional[set[int]] = None

    def close(self) -> None:
        """Close the database so temporary test files can be deleted."""
        if self._closed:
            return
        self._closed = True
        self._conn.close()

    @property
    def game_count(self) -> int:
        if self._game_count is None:
            with self._lock:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM games").fetchone()
            self._game_count = int(row["n"])
        return self._game_count

    @property
    def games_with_ccu_count(self) -> int:
        if self._games_with_ccu_count is None:
            with self._lock:
                row = self._conn.execute(
                    "SELECT COUNT(DISTINCT app_id) AS n FROM monthly_ccu"
                ).fetchone()
            self._games_with_ccu_count = int(row["n"])
        return self._games_with_ccu_count

    def has_usable_post_launch_ccu(self, app_id: int) -> bool:
        self._ensure_scoring_index()
        assert self._post_launch_ids is not None
        return app_id in self._post_launch_ids

    def get_game(self, app_id: int) -> Optional[GameRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM games WHERE app_id = ?",
                (app_id,),
            ).fetchone()
        if row is None:
            return None
        return _game_from_row(row)

    def get_ccu_history(self, app_id: int) -> Tuple[MonthlyCcuPoint, ...]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT month, avg_players
                FROM monthly_ccu
                WHERE app_id = ?
                ORDER BY month
                """,
                (app_id,),
            ).fetchall()
        return tuple(
            MonthlyCcuPoint(month=str(row["month"]), avg_players=_unpack_float(row["avg_players"]))
            for row in rows
        )

    def get_ccu_conflicts(self, app_id: int) -> Tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT month
                FROM ccu_conflicts
                WHERE app_id = ?
                ORDER BY position
                """,
                (app_id,),
            ).fetchall()
        return tuple(str(row["month"]) for row in rows)

    def exact_matches(self, name: str) -> Tuple[GameRecord, ...]:
        return self._matches("name_exact", "name", name.strip())

    def casefold_matches(self, name: str) -> Tuple[GameRecord, ...]:
        return self._matches("name_casefold", "name_key", name.strip().casefold())

    def candidate_ids_for_token(self, field: str, norm_token: str) -> Tuple[int, ...]:
        if field not in _TOKEN_FIELDS:
            return ()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT app_id
                FROM token_postings
                WHERE field = ? AND token = ?
                """,
                (field, norm_token),
            ).fetchall()
        return tuple(int(row["app_id"]) for row in rows)

    def get_metadata_options(self) -> MetadataOptions:
        if self._options is not None:
            return self._options
        grouped: Dict[str, List[str]] = {field: [] for field in _TOKEN_FIELDS}
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT field, label
                FROM metadata_options
                ORDER BY field, position
                """
            ).fetchall()
        for row in rows:
            grouped[str(row["field"])].append(str(row["label"]))
        self._options = MetadataOptions(
            genres=tuple(grouped["genres"]),
            categories=tuple(grouped["categories"]),
            tags=tuple(grouped["tags"]),
        )
        return self._options

    def scoring_profile(
        self,
        app_id: int,
    ) -> Optional[Tuple[bool, Tuple[int, int, int]]]:
        self._ensure_scoring_index()
        assert self._profiles is not None
        return self._profiles.get(app_id)

    def _matches(
        self,
        table: str,
        column: str,
        key: str,
    ) -> Tuple[GameRecord, ...]:
        if table not in {"name_exact", "name_casefold"}:
            raise ValueError(f"Unsupported name table: {table}")
        if column not in {"name", "name_key"}:
            raise ValueError(f"Unsupported name column: {column}")
        with self._lock:
            rows = self._conn.execute(
                f"SELECT app_id FROM {table} WHERE {column} = ?",
                (key,),
            ).fetchall()
        records = []
        for row in rows:
            record = self.get_game(int(row["app_id"]))
            if record is not None:
                records.append(record)
        records.sort(key=lambda item: (not item.has_ccu_history, item.app_id))
        return tuple(records)

    def _ensure_scoring_index(self) -> None:
        """Load compact scoring rows once.

        Each row is a boolean and three small counts. The full genre, tag,
        and CCU text stays in SQLite until a specific game is requested.
        """
        if self._profiles is not None:
            return
        with self._lock:
            if self._profiles is not None:
                return
            profiles: Dict[int, Tuple[bool, Tuple[int, int, int]]] = {}
            for row in self._conn.execute(
                """
                SELECT app_id, has_ccu_history, n_genres, n_categories, n_tags
                FROM games
                """
            ):
                profiles[int(row["app_id"])] = (
                    bool(row["has_ccu_history"]),
                    (
                        int(row["n_genres"]),
                        int(row["n_categories"]),
                        int(row["n_tags"]),
                    ),
                )
            post_launch = {
                int(row["app_id"])
                for row in self._conn.execute("SELECT app_id FROM post_launch_ccu")
            }
        self._profiles = profiles
        self._post_launch_ids = post_launch


def _game_from_row(row: sqlite3.Row) -> GameRecord:
    price = None if row["price"] is None else _unpack_float(row["price"])
    return GameRecord(
        app_id=int(row["app_id"]),
        name=str(row["name"]),
        genres=_decode_tokens(row["genres"]),
        categories=_decode_tokens(row["categories"]),
        tags=_decode_tokens(row["tags"]),
        has_ccu_history=bool(row["has_ccu_history"]),
        _norm_genres=_decode_tokens(row["genres_norm"]),
        _norm_categories=_decode_tokens(row["categories_norm"]),
        _norm_tags=_decode_tokens(row["tags_norm"]),
        release_date=None if row["release_date"] is None else str(row["release_date"]),
        price=price,
    )


def open_runtime_catalog(path: Path) -> SqliteRecommendationCatalog:
    """Open a compact recommendation catalog for read-only use."""
    return SqliteRecommendationCatalog(path)


def build_runtime_catalog_from_csv(
    destination: Path = RECOMMENDATION_CATALOG_DB,
    games_path: Optional[Path] = None,
    monthly_path: Optional[Path] = None,
) -> object:
    """Build the runtime database from the original raw CSV files.

    This uses the same loaders and ``build_recommendation_catalog`` function
    as the in-memory path. It is a one-time build step, not the production
    request path.
    """
    from src.steam_ccu.data_preparation import GAMES_PATH, MONTHLY_PATH
    from src.steam_ccu.game_recommendations import (
        _load_games_for_catalog,
        _load_monthly_for_catalog,
        build_recommendation_catalog,
    )

    games = _load_games_for_catalog(Path(games_path) if games_path else GAMES_PATH)
    monthly = _load_monthly_for_catalog(
        Path(monthly_path) if monthly_path else MONTHLY_PATH
    )
    catalog = build_recommendation_catalog(games, monthly)
    # The DataFrames are only needed to build the catalog. Drop them before
    # writing so the build process does not keep a second full copy alive.
    del games, monthly
    write_runtime_catalog(catalog, destination)
    return catalog


def verify_runtime_catalog(memory_catalog: object, database_path: Path) -> Dict[str, int]:
    """Compare a prepared in-memory catalog with its SQLite copy.

    Raises ``RuntimeError`` on the first behavioral or stored-value difference.
    """
    from datetime import date

    from src.steam_ccu.game_recommendations import (
        GameProfileInput,
        lookup_game,
        recommend_for_profile,
        recommend_similar_games,
    )

    runtime = open_runtime_catalog(database_path)
    try:
        snapshot = memory_catalog.export_runtime_snapshot()
        games: Dict[int, GameRecord] = snapshot["games"]
        ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]] = snapshot["ccu_by_id"]
        conflicts_by_id: Dict[int, Tuple[str, ...]] = snapshot["conflicts_by_id"]
        post_launch_ids = set(snapshot["post_launch_ids"])
        options: MetadataOptions = snapshot["metadata_options"]

        if runtime.game_count != len(games):
            raise RuntimeError(
                f"Game count mismatch: memory={len(games)} sqlite={runtime.game_count}."
            )
        if runtime.games_with_ccu_count != len(ccu_by_id):
            raise RuntimeError(
                "Monthly CCU app-id count mismatch: "
                f"memory={len(ccu_by_id)} sqlite={runtime.games_with_ccu_count}."
            )
        if runtime.get_metadata_options() != options:
            raise RuntimeError("Metadata options differ between memory and SQLite catalogs.")

        for app_id, record in games.items():
            loaded = runtime.get_game(app_id)
            if loaded != record:
                raise RuntimeError(
                    f"Game record mismatch for AppID {app_id}: "
                    f"memory={record!r} sqlite={loaded!r}."
                )
            if runtime.has_usable_post_launch_ccu(app_id) != (app_id in post_launch_ids):
                raise RuntimeError(f"Post-launch CCU flag mismatch for AppID {app_id}.")
            if runtime.scoring_profile(app_id) != memory_catalog.scoring_profile(app_id):
                raise RuntimeError(f"Scoring profile mismatch for AppID {app_id}.")

        for app_id, history in ccu_by_id.items():
            loaded_history = runtime.get_ccu_history(app_id)
            if loaded_history != history:
                raise RuntimeError(
                    f"CCU history mismatch for AppID {app_id}: "
                    f"memory={history!r} sqlite={loaded_history!r}."
                )

        for app_id, months in conflicts_by_id.items():
            loaded_conflicts = runtime.get_ccu_conflicts(app_id)
            if loaded_conflicts != months:
                raise RuntimeError(
                    f"CCU conflict mismatch for AppID {app_id}: "
                    f"memory={months!r} sqlite={loaded_conflicts!r}."
                )

        with runtime._lock:
            stored_post_launch = {
                int(row["app_id"])
                for row in runtime._conn.execute("SELECT app_id FROM post_launch_ccu")
            }
            stored_conflict_ids = {
                int(row["app_id"])
                for row in runtime._conn.execute(
                    "SELECT DISTINCT app_id FROM ccu_conflicts"
                )
            }
        if stored_post_launch != post_launch_ids:
            raise RuntimeError("Post-launch AppID set differs from the in-memory catalog.")
        if stored_conflict_ids != set(conflicts_by_id):
            raise RuntimeError("Conflicting CCU AppID set differs from the in-memory catalog.")

        _verify_behavior_samples(
            memory_catalog,
            runtime,
            games,
            ccu_by_id,
            conflicts_by_id,
            options,
            lookup_game,
            recommend_similar_games,
            recommend_for_profile,
            GameProfileInput,
            date,
        )
    finally:
        runtime.close()

    return {
        "games": len(games),
        "ccu_apps": len(ccu_by_id),
        "ccu_points": sum(len(history) for history in ccu_by_id.values()),
        "conflicts": sum(len(months) for months in conflicts_by_id.values()),
        "post_launch_games": len(post_launch_ids),
        "genres": len(options.genres),
        "categories": len(options.categories),
        "tags": len(options.tags),
    }


def _verify_behavior_samples(
    memory_catalog: object,
    runtime: SqliteRecommendationCatalog,
    games: Dict[int, GameRecord],
    ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]],
    conflicts_by_id: Dict[int, Tuple[str, ...]],
    options: MetadataOptions,
    lookup_game: object,
    recommend_similar_games: object,
    recommend_for_profile: object,
    game_profile_input: object,
    date_type: object,
) -> None:
    """Check search, ranking, zero-player rows, and profile recommendations."""
    sample_ids: List[int] = []

    def _add(app_id: Optional[int]) -> None:
        if app_id is not None and app_id in games and app_id not in sample_ids:
            sample_ids.append(app_id)

    ordered_ids = list(games)
    for app_id in ordered_ids[:8]:
        _add(app_id)
    if ordered_ids:
        _add(ordered_ids[len(ordered_ids) // 2])
        _add(ordered_ids[-1])

    zero_player_id = None
    for app_id, history in ccu_by_id.items():
        if app_id in games and any(point.avg_players == 0.0 for point in history):
            zero_player_id = app_id
            break
    _add(zero_player_id)

    for app_id, record in games.items():
        if record.price is None or record.release_date is None:
            _add(app_id)
            break
    for app_id, record in games.items():
        if not record.genres and not record.categories and not record.tags:
            _add(app_id)
            break
    for app_id in conflicts_by_id:
        _add(app_id)
        break

    if not sample_ids:
        return

    for app_id in sample_ids:
        record = games[app_id]
        for query in (record.name, f"  {record.name.casefold()}  "):
            memory_lookup = lookup_game(memory_catalog, query)
            runtime_lookup = lookup_game(runtime, query)
            if memory_lookup != runtime_lookup:
                raise RuntimeError(
                    f"Search mismatch for {query!r}: "
                    f"memory={memory_lookup!r} sqlite={runtime_lookup!r}."
                )
        for limit in (1, 5):
            memory_result = recommend_similar_games(
                memory_catalog,
                app_id=app_id,
                limit=limit,
            )
            runtime_result = recommend_similar_games(
                runtime,
                app_id=app_id,
                limit=limit,
            )
            if memory_result != runtime_result:
                raise RuntimeError(
                    f"Similar-game mismatch for AppID {app_id} limit {limit}."
                )

    if zero_player_id is not None:
        history = runtime.get_ccu_history(zero_player_id)
        if not any(point.avg_players == 0.0 for point in history):
            raise RuntimeError(
                f"SQLite catalog dropped a zero-player month for AppID {zero_player_id}."
            )

    if options.genres and options.categories and options.tags:
        profile = game_profile_input(
            game_name="Equivalence Probe",
            launch_date="2024-01-15",
            price=9.99,
            genres=options.genres[:1],
            categories=options.categories[:1],
            tags=options.tags[:2],
            monthly_ccu=(
                MonthlyCcuPoint(month="2024-01", avg_players=10.0),
                MonthlyCcuPoint(month="2024-02", avg_players=0.0),
            ),
        )
        reference_date = date_type(2026, 6, 1)
        memory_profile = recommend_for_profile(
            memory_catalog,
            profile,
            comparison_period="12m",
            reference_date=reference_date,
        )
        runtime_profile = recommend_for_profile(
            runtime,
            profile,
            comparison_period="12m",
            reference_date=reference_date,
        )
        if memory_profile != runtime_profile:
            raise RuntimeError("Profile recommendation results differ from the in-memory catalog.")


def main() -> None:
    """Build the runtime catalog from the raw CSV files and verify it."""
    print(f"Building {RECOMMENDATION_CATALOG_DB}")
    memory_catalog = build_runtime_catalog_from_csv(RECOMMENDATION_CATALOG_DB)
    summary = verify_runtime_catalog(memory_catalog, RECOMMENDATION_CATALOG_DB)
    size_bytes = RECOMMENDATION_CATALOG_DB.stat().st_size
    print(f"Verified runtime catalog: {summary}")
    print(f"Artifact bytes: {size_bytes}")


if __name__ == "__main__":
    main()
