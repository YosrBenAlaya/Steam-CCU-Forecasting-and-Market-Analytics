"""Standalone metadata-based game similarity and historical CCU comparison."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.steam_ccu.data_preparation import GAMES_PATH, MONTHLY_PATH


GAME_CATALOG_COLUMNS = ("AppID", "Name", "Genres", "Categories", "Tags")
OPTIONAL_GAME_CATALOG_COLUMNS = ("Release date", "Price")
MONTHLY_CCU_COLUMNS = ("steam_appid", "month", "avg_players")

PROFILE_RECOMMENDATION_LIMIT = 5
COMPARISON_PERIOD_MONTHS: Dict[str, Optional[int]] = {
    "6m": 6,
    "12m": 12,
    "24m": 24,
    "36m": 36,
    "all": None,
}
ComparisonPeriod = Literal["6m", "12m", "24m", "36m", "all"]

FIELD_WEIGHTS: Dict[str, float] = {
    "tags": 0.50,
    "genres": 0.30,
    "categories": 0.20,
}
# Positions of normalized token counts inside scoring_profile().
# The order is genres, categories, tags.
_SCORING_COUNT_INDEX = {"genres": 0, "categories": 1, "tags": 2}

MINIMUM_CONFIDENT_METADATA_TOKENS = 3

LookupStatus = Literal["matched", "ambiguous", "not_found"]


@dataclass(frozen=True)
class MonthlyCcuPoint:
    """One observed calendar month of average concurrent players."""

    month: str
    avg_players: float


@dataclass(frozen=True)
class GameRecord:
    """Normalized catalog representation of a Steam game."""

    app_id: int
    name: str
    genres: Tuple[str, ...]
    categories: Tuple[str, ...]
    tags: Tuple[str, ...]
    has_ccu_history: bool
    _norm_genres: Tuple[str, ...]
    _norm_categories: Tuple[str, ...]
    _norm_tags: Tuple[str, ...]
    release_date: Optional[str] = None
    price: Optional[float] = None


@dataclass(frozen=True)
class GameProfileInput:
    """Client-provided description of a game that may not exist on Steam."""

    game_name: Optional[str]
    launch_date: str
    price: float
    genres: Tuple[str, ...]
    categories: Tuple[str, ...]
    tags: Tuple[str, ...]
    monthly_ccu: Tuple[MonthlyCcuPoint, ...] = ()


@dataclass(frozen=True)
class PriceComparison:
    """Comparison between the client's price and a recommended game's price."""

    input_price: float
    recommended_price: Optional[float]
    difference: Optional[float]
    direction: Literal["lower", "higher", "same", "unknown"]


@dataclass(frozen=True)
class LaunchDateComparison:
    """Comparison between the client's launch date and a recommended game's date."""

    input_launch_date: str
    recommended_launch_date: Optional[str]
    difference_months: Optional[int]
    difference_days: Optional[int]
    relation: Literal["earlier", "later", "same", "unknown"]


@dataclass(frozen=True)
class ProfileGameRecommendation:
    """A catalog game ranked against a client-described game profile."""

    game: GameRecord
    similarity_score: float
    shared_genres: Tuple[str, ...]
    shared_categories: Tuple[str, ...]
    shared_tags: Tuple[str, ...]
    missing_from_recommended_genres: Tuple[str, ...]
    missing_from_recommended_categories: Tuple[str, ...]
    missing_from_recommended_tags: Tuple[str, ...]
    extra_in_recommended_genres: Tuple[str, ...]
    extra_in_recommended_categories: Tuple[str, ...]
    extra_in_recommended_tags: Tuple[str, ...]
    price_comparison: PriceComparison
    launch_date_comparison: LaunchDateComparison
    explanation: str
    ccu_history: Tuple[MonthlyCcuPoint, ...]


@dataclass(frozen=True)
class LifecycleCcuSeries:
    """Observed monthly average-CCU values aligned by months since launch."""

    app_id: int
    name: str
    role: Literal["client", "recommended"]
    release_date: Optional[str]
    has_ccu_history: bool
    has_release_date: bool
    observed_months: int
    skipped_pre_launch_months: int
    values: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class LifecycleCcuComparison:
    """Comparable post-launch CCU timeline where offset 0 is the launch month."""

    period: ComparisonPeriod
    month_offsets: Tuple[int, ...]
    client_month_count: int
    all_recommended_common_max_offset: Optional[int]
    coverage_note: str
    series: Tuple[LifecycleCcuSeries, ...]


@dataclass(frozen=True)
class ProfileRecommendationResult:
    """Complete result for a client-described game profile request."""

    input_profile: GameProfileInput
    comparison_period: ComparisonPeriod
    recommendations: Tuple[ProfileGameRecommendation, ...]
    ccu_comparison: CcuComparison
    lifecycle_ccu_comparison: LifecycleCcuComparison
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class MetadataOptions:
    """Unique catalog vocabulary used to power frontend multi-select pickers."""

    genres: Tuple[str, ...]
    categories: Tuple[str, ...]
    tags: Tuple[str, ...]


@dataclass(frozen=True)
class GameLookupResult:
    """Outcome of resolving a game name or AppID against the catalog."""

    status: LookupStatus
    query: str
    game: Optional[GameRecord]
    candidates: Tuple[GameRecord, ...]
    message: str


@dataclass(frozen=True)
class GameRecommendation:
    """A metadata-similar game with shared attributes and CCU history."""

    game: GameRecord
    similarity_score: float
    shared_genres: Tuple[str, ...]
    shared_categories: Tuple[str, ...]
    shared_tags: Tuple[str, ...]
    explanation: str
    ccu_history: Tuple[MonthlyCcuPoint, ...]


@dataclass(frozen=True)
class CcuComparisonSeries:
    """Aligned monthly average-CCU series for one game."""

    app_id: int
    name: str
    role: Literal["selected", "recommended"]
    has_ccu_history: bool
    observed_months: int
    values: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class CcuComparison:
    """Comparable monthly CCU timeline with missing months left as None."""

    months: Tuple[str, ...]
    series: Tuple[CcuComparisonSeries, ...]


@dataclass(frozen=True)
class RecommendationResult:
    """Complete result for a game recommendation and CCU comparison request."""

    lookup: GameLookupResult
    recommendations: Tuple[GameRecommendation, ...]
    selected_ccu_history: Tuple[MonthlyCcuPoint, ...]
    ccu_comparison: CcuComparison
    warnings: Tuple[str, ...]


class GameCatalog:
    """In-memory indexed catalog of Steam metadata and monthly CCU histories."""

    def __init__(
        self,
        games_by_id: Dict[int, GameRecord],
        ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]],
        ccu_conflicts_by_id: Optional[Dict[int, Tuple[str, ...]]] = None,
    ) -> None:
        self._games_by_id = games_by_id
        self._ccu_by_id = ccu_by_id
        self._ccu_conflicts_by_id = ccu_conflicts_by_id or {}
        self._exact_name_index: Dict[str, List[int]] = {}
        self._casefold_name_index: Dict[str, List[int]] = {}
        self._inverted_index: Dict[str, Dict[str, Tuple[int, ...]]] = {
            "genres": {},
            "categories": {},
            "tags": {},
        }

        temp_inverted: Dict[str, Dict[str, List[int]]] = {
            "genres": {},
            "categories": {},
            "tags": {},
        }

        for app_id, record in games_by_id.items():
            exact_key = record.name.strip()
            self._exact_name_index.setdefault(exact_key, []).append(app_id)
            self._casefold_name_index.setdefault(
                exact_key.casefold(), []
            ).append(app_id)

            for token in record._norm_genres:
                temp_inverted["genres"].setdefault(token, []).append(app_id)
            for token in record._norm_categories:
                temp_inverted["categories"].setdefault(token, []).append(app_id)
            for token in record._norm_tags:
                temp_inverted["tags"].setdefault(token, []).append(app_id)

        for field, token_map in temp_inverted.items():
            self._inverted_index[field] = {
                token: tuple(app_ids) for token, app_ids in token_map.items()
            }

        eligible_ids: set[int] = set()
        for app_id, history in ccu_by_id.items():
            record = games_by_id.get(app_id)
            if (
                record is None
                or not history
                or not record.release_date
                or len(record.release_date) < 7
            ):
                continue
            release_idx = _month_index(record.release_date[:7])
            if release_idx is None:
                continue
            for point in history:
                obs_idx = _month_index(point.month)
                if obs_idx is not None and obs_idx - release_idx >= 0:
                    eligible_ids.add(app_id)
                    break
        self._post_launch_ccu_ids = frozenset(eligible_ids)

    @property
    def game_count(self) -> int:
        return len(self._games_by_id)

    @property
    def games_with_ccu_count(self) -> int:
        return len(self._ccu_by_id)

    def has_usable_post_launch_ccu(self, app_id: int) -> bool:
        """Return True when the game has a valid release date and >=1 post-launch CCU month."""
        return app_id in self._post_launch_ccu_ids

    def get_game(self, app_id: int) -> Optional[GameRecord]:
        return self._games_by_id.get(app_id)

    def get_ccu_history(self, app_id: int) -> Tuple[MonthlyCcuPoint, ...]:
        return self._ccu_by_id.get(app_id, ())

    def get_ccu_conflicts(self, app_id: int) -> Tuple[str, ...]:
        return self._ccu_conflicts_by_id.get(app_id, ())

    def exact_matches(self, name: str) -> Tuple[GameRecord, ...]:
        ids = self._exact_name_index.get(name.strip(), [])
        return self._sort_candidates(ids)

    def casefold_matches(self, name: str) -> Tuple[GameRecord, ...]:
        ids = self._casefold_name_index.get(name.strip().casefold(), [])
        return self._sort_candidates(ids)

    def candidate_ids_for_token(self, field: str, norm_token: str) -> Tuple[int, ...]:
        return self._inverted_index[field].get(norm_token, ())

    def get_metadata_options(self) -> MetadataOptions:
        """Return sorted unique display tokens for genres, categories, and tags."""
        genres_map: Dict[str, str] = {}
        categories_map: Dict[str, str] = {}
        tags_map: Dict[str, str] = {}

        for record in self._games_by_id.values():
            for display, norm in zip(record.genres, record._norm_genres):
                genres_map.setdefault(norm, display)
            for display, norm in zip(record.categories, record._norm_categories):
                categories_map.setdefault(norm, display)
            for display, norm in zip(record.tags, record._norm_tags):
                tags_map.setdefault(norm, display)

        return MetadataOptions(
            genres=tuple(sorted(genres_map.values(), key=str.casefold)),
            categories=tuple(sorted(categories_map.values(), key=str.casefold)),
            tags=tuple(sorted(tags_map.values(), key=str.casefold)),
        )

    def _sort_candidates(self, app_ids: Sequence[int]) -> Tuple[GameRecord, ...]:
        records = [self._games_by_id[app_id] for app_id in app_ids]
        records.sort(key=lambda item: (not item.has_ccu_history, item.app_id))
        return tuple(records)

    def scoring_profile(
        self,
        app_id: int,
    ) -> Optional[Tuple[bool, Tuple[int, int, int]]]:
        """Return CCU flag and normalized token counts for one catalog game.

        Counts are ``(genres, categories, tags)``. They are the lengths of the
        same normalized tokens used by the weighted Jaccard score, so ranking
        does not change when those lengths are read from the runtime database.
        """
        record = self.get_game(app_id)
        if record is None:
            return None
        return (
            record.has_ccu_history,
            (
                len(record._norm_genres),
                len(record._norm_categories),
                len(record._norm_tags),
            ),
        )

    def export_runtime_snapshot(self) -> Dict[str, object]:
        """Return the prepared values that the runtime database must preserve."""
        return {
            "games": self._games_by_id,
            "ccu_by_id": self._ccu_by_id,
            "conflicts_by_id": self._ccu_conflicts_by_id,
            "post_launch_ids": self._post_launch_ccu_ids,
            "metadata_options": self.get_metadata_options(),
        }


def _normalize_multilabel(value: object) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Parse a comma-separated metadata field into display and normalized tokens."""
    if value is None or pd.isna(value):
        return (), ()

    text = str(value).strip()
    if not text or text == "[]":
        return (), ()

    display_tokens: List[str] = []
    norm_tokens: List[str] = []
    seen: set[str] = set()

    for raw_part in text.split(","):
        cleaned = " ".join(raw_part.strip().split())
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        display_tokens.append(cleaned)
        norm_tokens.append(folded)

    return tuple(display_tokens), tuple(norm_tokens)


def _normalize_token_sequence(
    values: Sequence[str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Normalize a sequence of user-provided metadata labels preserving order."""
    display_tokens: List[str] = []
    norm_tokens: List[str] = []
    seen: set[str] = set()

    for raw_item in values:
        if raw_item is None:
            continue
        cleaned = " ".join(str(raw_item).strip().split())
        if not cleaned or cleaned == "[]":
            continue
        folded = cleaned.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        display_tokens.append(cleaned)
        norm_tokens.append(folded)

    return tuple(display_tokens), tuple(norm_tokens)


def _parse_release_date(value: object) -> Optional[str]:
    """Parse a release date value into an ISO YYYY-MM-DD string."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = pd.to_datetime(text, format="mixed", errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def _parse_price(value: object) -> Optional[float]:
    """Parse a non-negative numeric Steam price value."""
    if value is None or isinstance(value, (bool, np.bool_)) or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric) or numeric < 0:
        return None
    return round(numeric, 2)


def _parse_month_series(values: pd.Series) -> pd.Series:
    """Parse Dataset 2 labels (e.g. ``Sep-25``) and ``YYYY-MM`` strings."""
    text = values.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%b-%y", errors="coerce")
    missing = parsed.isna() & text.notna()
    if missing.any():
        iso_parsed = pd.to_datetime(
            text.loc[missing],
            format="%Y-%m",
            errors="coerce",
        )
        parsed = parsed.where(~missing, iso_parsed)
    return parsed.dt.to_period("M")


def _extract_valid_app_ids(values: pd.Series) -> pd.Series:
    """Return nullable non-negative integer AppIDs, rejecting booleans and negatives."""
    if pd.api.types.is_bool_dtype(values):
        return pd.Series(pd.NA, index=values.index, dtype="Int64")

    if pd.api.types.is_object_dtype(values):
        non_bool = ~values.map(lambda item: isinstance(item, (bool, np.bool_)))
    else:
        non_bool = pd.Series(True, index=values.index, dtype="bool")

    numbers = pd.to_numeric(values.where(non_bool), errors="coerce")
    valid = (
        non_bool
        & numbers.notna()
        & np.isfinite(numbers)
        & numbers.mod(1).eq(0)
        & numbers.ge(0)
    )
    app_ids = pd.Series(pd.NA, index=values.index, dtype="Int64")
    app_ids.loc[valid] = numbers.loc[valid].astype("int64")
    return app_ids


def _build_ccu_index(
    monthly_players: pd.DataFrame,
) -> Tuple[
    Dict[int, Tuple[MonthlyCcuPoint, ...]],
    Dict[int, Tuple[str, ...]],
]:
    """Aggregate valid monthly avg_players per AppID without filling gaps.

    Identical duplicate ``(AppID, month)`` rows are collapsed to one point.
    Conflicting valid values for the same ``(AppID, month)`` are never
    silently picked or averaged; instead they are excluded from the series
    and recorded in ``ccu_conflicts_by_id`` for explicit warning reporting.
    """
    if monthly_players.empty:
        return {}, {}

    missing_columns = set(MONTHLY_CCU_COLUMNS) - set(monthly_players.columns)
    if missing_columns:
        raise ValueError(
            "monthly_players is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    app_ids = _extract_valid_app_ids(monthly_players["steam_appid"])
    periods = _parse_month_series(monthly_players["month"])
    averages = pd.to_numeric(monthly_players["avg_players"], errors="coerce")

    valid_mask = (
        app_ids.notna()
        & periods.notna()
        & averages.notna()
        & np.isfinite(averages)
        & averages.ge(0)
    )
    if not valid_mask.any():
        return {}, {}

    clean = pd.DataFrame({
        "app_id": app_ids.loc[valid_mask].astype("int64"),
        "period": periods.loc[valid_mask],
        "avg_players": averages.loc[valid_mask].astype("float64"),
    })
    clean = clean.sort_values(["app_id", "period"], kind="mergesort")

    conflicts_by_id: Dict[int, Tuple[str, ...]] = {}
    dup_mask = clean.duplicated(["app_id", "period"], keep=False)
    if dup_mask.any():
        dup_stats = (
            clean.loc[dup_mask]
            .groupby(["app_id", "period"], sort=True)["avg_players"]
            .agg(["min", "max"])
        )
        conflict_pairs = dup_stats.index[dup_stats["min"].ne(dup_stats["max"])]
        if len(conflict_pairs) > 0:
            temp_conflicts: Dict[int, List[str]] = {}
            for app_id, period in conflict_pairs:
                temp_conflicts.setdefault(int(app_id), []).append(str(period))
            conflicts_by_id = {
                app_id: tuple(months)
                for app_id, months in temp_conflicts.items()
            }
            clean_keys = pd.MultiIndex.from_arrays([clean["app_id"], clean["period"]])
            clean = clean.loc[~clean_keys.isin(conflict_pairs)]

        clean = clean.drop_duplicates(["app_id", "period"], keep="first")

    ccu_by_id: Dict[int, Tuple[MonthlyCcuPoint, ...]] = {}
    for app_id, group in clean.groupby("app_id", sort=False):
        points = tuple(
            MonthlyCcuPoint(month=str(period), avg_players=float(avg))
            for period, avg in zip(group["period"], group["avg_players"])
        )
        ccu_by_id[int(app_id)] = points

    return ccu_by_id, conflicts_by_id


def build_recommendation_catalog(
    games: pd.DataFrame,
    monthly_players: pd.DataFrame,
) -> GameCatalog:
    """Build an indexed in-memory GameCatalog from games and monthly DataFrames."""
    missing_columns = set(GAME_CATALOG_COLUMNS) - set(games.columns)
    if missing_columns:
        raise ValueError(
            "games is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    ccu_by_id, conflicts_by_id = _build_ccu_index(monthly_players)
    if games.empty:
        return GameCatalog({}, ccu_by_id, conflicts_by_id)

    app_ids = _extract_valid_app_ids(games["AppID"])
    names = games["Name"].astype("string").str.strip()
    valid_mask = app_ids.notna() & names.notna() & names.ne("")

    has_release_date = "Release date" in games.columns
    has_price = "Price" in games.columns
    selected_columns = list(GAME_CATALOG_COLUMNS)
    if has_release_date:
        selected_columns.append("Release date")
    if has_price:
        selected_columns.append("Price")

    filtered = games.loc[valid_mask, selected_columns].copy()
    filtered["AppID"] = app_ids.loc[valid_mask].astype("int64")
    filtered["Name"] = names.loc[valid_mask]
    filtered = filtered.drop_duplicates(["AppID"], keep="first")

    if has_release_date:
        parsed_dates = pd.to_datetime(
            filtered["Release date"],
            format="mixed",
            errors="coerce",
        )
        release_date_values: List[Optional[str]] = [
            None if pd.isna(dt) else dt.date().isoformat()
            for dt in parsed_dates
        ]
    else:
        release_date_values = [None] * len(filtered)

    if has_price:
        price_values = [_parse_price(raw) for raw in filtered["Price"]]
    else:
        price_values = [None] * len(filtered)

    games_by_id: Dict[int, GameRecord] = {}
    for (
        app_id,
        name,
        raw_genres,
        raw_categories,
        raw_tags,
        release_date,
        price,
    ) in zip(
        filtered["AppID"],
        filtered["Name"],
        filtered["Genres"],
        filtered["Categories"],
        filtered["Tags"],
        release_date_values,
        price_values,
    ):
        numeric_id = int(app_id)
        genres, norm_genres = _normalize_multilabel(raw_genres)
        categories, norm_categories = _normalize_multilabel(raw_categories)
        tags, norm_tags = _normalize_multilabel(raw_tags)
        games_by_id[numeric_id] = GameRecord(
            app_id=numeric_id,
            name=str(name),
            genres=genres,
            categories=categories,
            tags=tags,
            has_ccu_history=numeric_id in ccu_by_id,
            _norm_genres=norm_genres,
            _norm_categories=norm_categories,
            _norm_tags=norm_tags,
            release_date=release_date,
            price=price,
        )

    return GameCatalog(games_by_id, ccu_by_id, conflicts_by_id)


def _load_games_for_catalog(games_path: Path) -> pd.DataFrame:
    """Load recommendation columns from games.csv, handling its header."""
    with games_path.open("r", encoding="utf-8-sig", newline="") as handle:
        headers = next(csv.reader(handle), None)

    if not headers or not any(header.strip() for header in headers):
        raise ValueError("CSV file is empty or missing a header row")

    malformed_header = "DiscountDLC count"
    if malformed_header in headers:
        column_index = headers.index(malformed_header)
        headers[column_index:column_index + 1] = ["Discount", "DLC count"]
        usecols = list(GAME_CATALOG_COLUMNS) + [
            col for col in OPTIONAL_GAME_CATALOG_COLUMNS if col in headers
        ]
        return pd.read_csv(
            games_path,
            skiprows=1,
            header=None,
            names=headers,
            usecols=usecols,
            low_memory=False,
        )

    usecols = list(GAME_CATALOG_COLUMNS) + [
        col for col in OPTIONAL_GAME_CATALOG_COLUMNS if col in headers
    ]
    return pd.read_csv(
        games_path,
        usecols=usecols,
        low_memory=False,
    )


def _load_monthly_for_catalog(monthly_path: Path) -> pd.DataFrame:
    """Load only AppID, month, and avg_players from steam_monthly_players.csv."""
    return pd.read_csv(
        monthly_path,
        usecols=list(MONTHLY_CCU_COLUMNS),
        dtype={"month": "string"},
        low_memory=False,
    )


@lru_cache(maxsize=4)
def _cached_catalog(games_path_str: str, monthly_path_str: str) -> GameCatalog:
    games_df = _load_games_for_catalog(Path(games_path_str))
    monthly_df = _load_monthly_for_catalog(Path(monthly_path_str))
    return build_recommendation_catalog(games_df, monthly_df)


# Open runtime catalogs are tracked so tests can close the SQLite file on Windows.
_OPEN_RUNTIME_CATALOGS: List[object] = []


@lru_cache(maxsize=4)
def _cached_runtime_catalog(catalog_path_str: str) -> object:
    """Open the compact runtime catalog and remember it so the cache can close it."""
    from src.steam_ccu.recommendation_catalog_store import open_runtime_catalog

    catalog = open_runtime_catalog(Path(catalog_path_str))
    _OPEN_RUNTIME_CATALOGS.append(catalog)
    return catalog


def get_recommendation_catalog(
    games_path: Optional[Union[str, Path]] = None,
    monthly_path: Optional[Union[str, Path]] = None,
    catalog_path: Optional[Union[str, Path]] = None,
) -> GameCatalog:
    """Load and cache the recommendation catalog.

    Explicit CSV paths keep the original local-development and test behavior.
    The normal API path uses ``data/processed/recommendation_catalog.sqlite``
    when that file exists, so startup does not read the raw CSV files.

    In production, a missing runtime database is an error. Development can
    still fall back to the raw CSV files when the database has not been built.
    """
    # Imported lazily so this module and the store module do not import each other at startup.
    from src.steam_ccu.recommendation_catalog_store import (
        RECOMMENDATION_CATALOG_DB,
        RecommendationCatalogMissing,
        is_production_runtime,
    )

    if games_path is not None or monthly_path is not None:
        resolved_games = (
            Path(games_path) if games_path is not None else GAMES_PATH
        ).resolve()
        resolved_monthly = (
            Path(monthly_path) if monthly_path is not None else MONTHLY_PATH
        ).resolve()
        return _cached_catalog(str(resolved_games), str(resolved_monthly))

    selected_catalog = (
        Path(catalog_path) if catalog_path is not None else RECOMMENDATION_CATALOG_DB
    ).resolve()
    if selected_catalog.is_file():
        return _cached_runtime_catalog(str(selected_catalog))  # type: ignore[return-value]

    # A caller that names a database, or a production process, must not quietly
    # read the hundreds-of-megabytes raw CSV files instead.
    if catalog_path is not None or is_production_runtime():
        raise RecommendationCatalogMissing(selected_catalog)

    resolved_games = GAMES_PATH.resolve()
    resolved_monthly = MONTHLY_PATH.resolve()
    return _cached_catalog(str(resolved_games), str(resolved_monthly))


def clear_recommendation_catalog_cache() -> None:
    """Clear cached CSV catalogs and close cached runtime databases."""
    for catalog in _OPEN_RUNTIME_CATALOGS:
        close = getattr(catalog, "close", None)
        if close is not None:
            close()
    _OPEN_RUNTIME_CATALOGS.clear()
    _cached_runtime_catalog.cache_clear()
    _cached_catalog.cache_clear()


def lookup_game(
    catalog: GameCatalog,
    game_name: str,
    app_id: Optional[int] = None,
) -> GameLookupResult:
    """Resolve a game by AppID or exact/case-insensitive game name."""
    if app_id is not None:
        if isinstance(app_id, bool) or not isinstance(app_id, int) or app_id < 0:
            raise ValueError("app_id must be a non-negative integer.")
        record = catalog.get_game(app_id)
        if record is None:
            return GameLookupResult(
                status="not_found",
                query=str(app_id),
                game=None,
                candidates=(),
                message=f"No game found with AppID {app_id}.",
            )
        return GameLookupResult(
            status="matched",
            query=record.name,
            game=record,
            candidates=(record,),
            message=f"Matched {record.name} (AppID {record.app_id}).",
        )

    trimmed = game_name.strip() if isinstance(game_name, str) else ""
    if not trimmed:
        raise ValueError("game_name must be a non-empty string.")

    exact = catalog.exact_matches(trimmed)
    if len(exact) == 1:
        record = exact[0]
        return GameLookupResult(
            status="matched",
            query=trimmed,
            game=record,
            candidates=exact,
            message=f"Matched {record.name} (AppID {record.app_id}).",
        )
    if len(exact) > 1:
        return GameLookupResult(
            status="ambiguous",
            query=trimmed,
            game=None,
            candidates=exact,
            message=(
                f"Multiple games ({len(exact)}) share the title '{trimmed}'. "
                "Select a specific AppID."
            ),
        )

    casefold = catalog.casefold_matches(trimmed)
    if len(casefold) == 1:
        record = casefold[0]
        return GameLookupResult(
            status="matched",
            query=trimmed,
            game=record,
            candidates=casefold,
            message=f"Matched {record.name} (AppID {record.app_id}).",
        )
    if len(casefold) > 1:
        return GameLookupResult(
            status="ambiguous",
            query=trimmed,
            game=None,
            candidates=casefold,
            message=(
                f"Multiple games ({len(casefold)}) match '{trimmed}'. "
                "Select a specific AppID."
            ),
        )

    return GameLookupResult(
        status="not_found",
        query=trimmed,
        game=None,
        candidates=(),
        message=f"No game named '{trimmed}' was found in the catalog.",
    )


def _field_tokens(
    record: GameRecord,
    field: str,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    if field == "genres":
        return record.genres, record._norm_genres
    if field == "categories":
        return record.categories, record._norm_categories
    return record.tags, record._norm_tags


def _shared_display_tokens(
    target: GameRecord,
    candidate: GameRecord,
    field: str,
) -> Tuple[str, ...]:
    target_display, target_norm = _field_tokens(target, field)
    _, candidate_norm = _field_tokens(candidate, field)
    candidate_set = set(candidate_norm)
    return tuple(
        label
        for label, norm in zip(target_display, target_norm)
        if norm in candidate_set
    )


def _build_explanation(
    shared_genres: Tuple[str, ...],
    shared_categories: Tuple[str, ...],
    shared_tags: Tuple[str, ...],
) -> str:
    parts: List[str] = []
    if shared_genres:
        parts.append(f"Shared genres: {', '.join(shared_genres)}")
    if shared_categories:
        parts.append(f"Shared categories: {', '.join(shared_categories)}")
    if shared_tags:
        parts.append(f"Shared tags: {', '.join(shared_tags)}")
    return "; ".join(parts)


def build_ccu_comparison(
    selected: GameRecord,
    selected_history: Tuple[MonthlyCcuPoint, ...],
    recommendations: Sequence[GameRecommendation],
) -> CcuComparison:
    """Align observed monthly avg_players across games without inventing values."""
    month_set: set[str] = {point.month for point in selected_history}
    for rec in recommendations:
        month_set.update(point.month for point in rec.ccu_history)

    months = tuple(sorted(month_set))

    def _align_series(
        record: GameRecord,
        history: Tuple[MonthlyCcuPoint, ...],
        role: Literal["selected", "recommended"],
    ) -> CcuComparisonSeries:
        by_month = {point.month: point.avg_players for point in history}
        return CcuComparisonSeries(
            app_id=record.app_id,
            name=record.name,
            role=role,
            has_ccu_history=record.has_ccu_history and len(history) > 0,
            observed_months=len(history),
            values=tuple(by_month.get(month) for month in months),
        )

    series: List[CcuComparisonSeries] = [
        _align_series(selected, selected_history, "selected"),
        *[
            _align_series(rec.game, rec.ccu_history, "recommended")
            for rec in recommendations
        ],
    ]
    return CcuComparison(months=months, series=tuple(series))


def _diff_display_tokens(
    target: GameRecord,
    candidate: GameRecord,
    field: str,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return (only_in_target, only_in_candidate) display labels for one field."""
    target_display, target_norm = _field_tokens(target, field)
    candidate_display, candidate_norm = _field_tokens(candidate, field)
    target_set = set(target_norm)
    candidate_set = set(candidate_norm)
    only_in_target = tuple(
        label
        for label, norm in zip(target_display, target_norm)
        if norm not in candidate_set
    )
    only_in_candidate = tuple(
        label
        for label, norm in zip(candidate_display, candidate_norm)
        if norm not in target_set
    )
    return only_in_target, only_in_candidate


def _score_weighted_jaccard(
    catalog: GameCatalog,
    active_fields: Sequence[Tuple[str, float, Tuple[str, ...]]],
    *,
    exclude_app_id: Optional[int] = None,
    require_post_launch_ccu: bool = False,
    limit: int = 5,
) -> List[Tuple[float, int, bool, int]]:
    """Score catalog games with weighted Jaccard similarity (tags 50%, genres 30%, categories 20%)."""
    total_active_weight = sum(weight for _, weight, _ in active_fields)
    if total_active_weight <= 0:
        return []

    overlap_by_field: Dict[str, Dict[int, int]] = {}
    candidate_ids: set[int] = set()

    for field, _, norm_tokens in active_fields:
        counts: Dict[int, int] = {}
        for token in norm_tokens:
            for candidate_id in catalog.candidate_ids_for_token(field, token):
                if exclude_app_id is not None and candidate_id == exclude_app_id:
                    continue
                if require_post_launch_ccu and not catalog.has_usable_post_launch_ccu(
                    candidate_id
                ):
                    continue
                counts[candidate_id] = counts.get(candidate_id, 0) + 1
                candidate_ids.add(candidate_id)
        overlap_by_field[field] = counts

    scored: List[Tuple[float, int, bool, int]] = []
    for candidate_id in candidate_ids:
        # Same inputs as reading the candidate record: a missing game is
        # skipped, and each count is len(normalized tokens) for that field.
        profile = catalog.scoring_profile(candidate_id)
        if profile is None:
            continue
        has_ccu_history, token_counts = profile

        weighted_sum = 0.0
        total_shared = 0
        for field, weight, selected_tokens in active_fields:
            overlap = overlap_by_field[field].get(candidate_id, 0)
            if overlap <= 0:
                continue
            candidate_token_count = token_counts[_SCORING_COUNT_INDEX[field]]
            union_size = len(selected_tokens) + candidate_token_count - overlap
            if union_size > 0:
                weighted_sum += weight * (overlap / union_size)
                total_shared += overlap

        if total_shared <= 0:
            continue

        similarity_score = round(weighted_sum / total_active_weight, 6)
        scored.append((
            similarity_score,
            total_shared,
            has_ccu_history,
            candidate_id,
        ))

    scored.sort(key=lambda item: (-item[0], -item[1], not item[2], item[3]))
    return scored[:limit]


def _month_index(month_str: str) -> Optional[int]:
    """Convert a YYYY-MM string to a monotonic integer month index."""
    parts = month_str.split("-")
    if len(parts) != 2:
        return None
    try:
        year = int(parts[0])
        month = int(parts[1])
    except ValueError:
        return None
    if year < 1900 or month < 1 or month > 12:
        return None
    return year * 12 + (month - 1)


def _compare_prices(
    input_price: float,
    recommended_price: Optional[float],
) -> PriceComparison:
    """Compare the client game's price against a recommended game's price."""
    rounded_input = round(float(input_price), 2)
    if recommended_price is None:
        return PriceComparison(
            input_price=rounded_input,
            recommended_price=None,
            difference=None,
            direction="unknown",
        )
    diff = round(recommended_price - rounded_input, 2)
    if abs(diff) < 0.005:
        direction: Literal["lower", "higher", "same", "unknown"] = "same"
        diff = 0.0
    elif diff < 0:
        direction = "lower"
    else:
        direction = "higher"
    return PriceComparison(
        input_price=rounded_input,
        recommended_price=round(recommended_price, 2),
        difference=diff,
        direction=direction,
    )


def _compare_launch_dates(
    input_date: date,
    recommended_date_str: Optional[str],
) -> LaunchDateComparison:
    """Compare the client launch date against a recommended game's release date."""
    input_iso = input_date.isoformat()
    if not recommended_date_str:
        return LaunchDateComparison(
            input_launch_date=input_iso,
            recommended_launch_date=None,
            difference_months=None,
            difference_days=None,
            relation="unknown",
        )
    try:
        rec_date = date.fromisoformat(recommended_date_str)
    except ValueError:
        return LaunchDateComparison(
            input_launch_date=input_iso,
            recommended_launch_date=recommended_date_str,
            difference_months=None,
            difference_days=None,
            relation="unknown",
        )

    day_diff = (rec_date - input_date).days
    month_diff = (rec_date.year - input_date.year) * 12 + (
        rec_date.month - input_date.month
    )
    if day_diff == 0:
        relation: Literal["earlier", "later", "same", "unknown"] = "same"
    elif day_diff < 0:
        relation = "earlier"
    else:
        relation = "later"
    return LaunchDateComparison(
        input_launch_date=input_iso,
        recommended_launch_date=recommended_date_str,
        difference_months=month_diff,
        difference_days=day_diff,
        relation=relation,
    )


def _month_str_from_index(index: int) -> str:
    """Convert a monotonic integer month index back to YYYY-MM."""
    year = index // 12
    month = (index % 12) + 1
    return f"{year:04d}-{month:02d}"


def _elapsed_completed_months(launch_date: date, reference_date: date) -> int:
    """Count completed post-launch calendar months before the current month."""
    launch_idx = launch_date.year * 12 + (launch_date.month - 1)
    current_idx = reference_date.year * 12 + (reference_date.month - 1)
    return current_idx - launch_idx


def _validate_catalog_tokens(
    label: str,
    values: Sequence[str],
    allowed_map: Dict[str, str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Require at least one valid token from the catalog vocabulary."""
    display_tokens, norm_tokens = _normalize_token_sequence(values)
    if not norm_tokens:
        raise ValueError(f"Select at least one {label} from the available options.")

    canonical_display: List[str] = []
    unknown: List[str] = []
    for display, norm in zip(display_tokens, norm_tokens):
        if norm not in allowed_map:
            unknown.append(display)
        else:
            canonical_display.append(allowed_map[norm])

    if unknown:
        raise ValueError(
            f"Unsupported {label} value(s): {', '.join(unknown)}. "
            "Select values from the catalog options only."
        )

    return tuple(canonical_display), norm_tokens


def _validate_client_monthly_ccu(
    monthly_ccu: Sequence[MonthlyCcuPoint],
    launch_date: date,
    period: ComparisonPeriod,
    reference_date: date,
) -> Tuple[MonthlyCcuPoint, ...]:
    """Validate client post-launch monthly CCU series for the chosen period."""
    elapsed = _elapsed_completed_months(launch_date, reference_date)
    if launch_date >= reference_date or elapsed < 1:
        raise ValueError(
            "Launch date must be in the past with at least 1 completed calendar "
            "month of post-launch history before the current month."
        )

    window_months = COMPARISON_PERIOD_MONTHS[period]
    if window_months is not None and elapsed < window_months:
        raise ValueError(
            f"Only {elapsed} completed post-launch month{'s have' if elapsed != 1 else ' has'} "
            f"elapsed since {launch_date.isoformat()}. Choose a shorter comparison "
            "period supported by your actual history."
        )

    expected_count = window_months if window_months is not None else elapsed
    launch_idx = launch_date.year * 12 + (launch_date.month - 1)
    expected_months = [
        _month_str_from_index(launch_idx + offset)
        for offset in range(expected_count)
    ]

    if not monthly_ccu:
        raise ValueError(
            f"Provide monthly average CCU observations for all {expected_count} "
            f"month{'s' if expected_count != 1 else ''} "
            f"({expected_months[0]} to {expected_months[-1]})."
        )

    seen_months: set[str] = set()
    by_month: Dict[str, float] = {}
    for point in monthly_ccu:
        month_text = point.month.strip() if isinstance(point.month, str) else ""
        if _month_index(month_text) is None:
            raise ValueError(
                f"Invalid observation month '{point.month}'. Expected YYYY-MM."
            )
        if month_text in seen_months:
            raise ValueError(
                f"Duplicate CCU observation for month {month_text}."
            )
        seen_months.add(month_text)

        avg = point.avg_players
        if (
            isinstance(avg, bool)
            or not isinstance(avg, (int, float))
            or not np.isfinite(avg)
            or avg < 0
        ):
            raise ValueError(
                f"Average CCU for {month_text} must be a finite number >= 0."
            )
        by_month[month_text] = round(float(avg), 4)

    expected_set = set(expected_months)
    missing = [m for m in expected_months if m not in by_month]
    if missing:
        preview = ", ".join(missing[:4])
        suffix = f" (+{len(missing) - 4} more)" if len(missing) > 4 else ""
        raise ValueError(
            f"Missing monthly CCU observation(s) in the selected period: {preview}{suffix}."
        )

    extra = sorted(seen_months - expected_set)
    if extra:
        preview = ", ".join(extra[:4])
        suffix = f" (+{len(extra) - 4} more)" if len(extra) > 4 else ""
        raise ValueError(
            f"Unexpected CCU observation month(s) outside the selected period: {preview}{suffix}."
        )

    return tuple(
        MonthlyCcuPoint(month=m, avg_players=by_month[m])
        for m in expected_months
    )


def _build_lifecycle_ccu_comparison(
    recommendations: Sequence[ProfileGameRecommendation],
    period: ComparisonPeriod,
    *,
    client_name: str = "Your game",
    client_launch_date: Optional[str] = None,
    client_history: Sequence[MonthlyCcuPoint] = (),
) -> LifecycleCcuComparison:
    """Align client and recommended monthly CCU by months since launch.

    Offset 0 is each game's launch calendar month. Missing months remain None
    and genuine 0.0 values are preserved. For 'all', caps the displayed window
    to the minimum max post-launch offset across the client and all eligible
    recommended games that have usable post-launch CCU history.
    """
    window_months = COMPARISON_PERIOD_MONTHS[period]

    client_by_offset: Dict[int, float] = {}
    client_release_idx = (
        _month_index(client_launch_date[:7])
        if client_launch_date and len(client_launch_date) >= 7
        else None
    )
    if client_release_idx is not None:
        for point in client_history:
            obs_idx = _month_index(point.month)
            if obs_idx is None:
                continue
            offset = obs_idx - client_release_idx
            if offset < 0:
                continue
            if window_months is not None and offset >= window_months:
                continue
            client_by_offset[offset] = point.avg_players

    client_max_offset = max(client_by_offset.keys()) if client_by_offset else -1

    series_data: List[Tuple[ProfileGameRecommendation, Dict[int, float], int, bool]] = []
    rec_offset_sets: List[set[int]] = []
    eligible_rec_max_offsets: List[int] = []
    excluded_rec_count = 0

    for rec in recommendations:
        rec_release = rec.game.release_date
        release_idx = (
            _month_index(rec_release[:7])
            if rec_release and len(rec_release) >= 7
            else None
        )
        if release_idx is None:
            series_data.append((rec, {}, 0, False))
            rec_offset_sets.append(set())
            excluded_rec_count += 1
            continue

        by_offset: Dict[int, float] = {}
        skipped_pre_launch = 0
        for point in rec.ccu_history:
            obs_idx = _month_index(point.month)
            if obs_idx is None:
                continue
            offset = obs_idx - release_idx
            if offset < 0:
                skipped_pre_launch += 1
                continue
            if window_months is not None and offset >= window_months:
                continue
            by_offset[offset] = point.avg_players

        if by_offset:
            eligible_rec_max_offsets.append(max(by_offset.keys()))
        else:
            excluded_rec_count += 1
        series_data.append((rec, by_offset, skipped_pre_launch, True))
        rec_offset_sets.append(set(by_offset.keys()))

    if window_months is not None:
        month_offsets = (
            tuple(range(window_months))
            if (client_by_offset or eligible_rec_max_offsets)
            else ()
        )
        coverage_note = (
            f"Aligned from launch month (M+0) through M+{window_months - 1}. "
            "Missing months stay blank; genuine zeros stay 0."
        )
    else:
        eligible_count = len(eligible_rec_max_offsets)
        exclusion_suffix = (
            f" {excluded_rec_count} recommended game"
            f"{' has' if excluded_rec_count == 1 else 's have'} no usable "
            "post-launch CCU history and could not be used to bound the window."
            if excluded_rec_count > 0
            else ""
        )
        if client_max_offset >= 0 and eligible_rec_max_offsets:
            fair_max = min(client_max_offset, *eligible_rec_max_offsets)
            month_offsets = tuple(range(fair_max + 1))
            coverage_note = (
                f"Showing the common post-launch range M+0 to M+{fair_max} "
                f"(minimum available span across your game and {eligible_count} "
                f"eligible recommended game{'s' if eligible_count != 1 else ''})."
                " Missing individual months stay blank; genuine zeros stay 0."
                f"{exclusion_suffix}"
            )
        elif client_max_offset >= 0:
            month_offsets = tuple(range(client_max_offset + 1))
            coverage_note = (
                f"Showing your {client_max_offset + 1} post-launch months "
                f"(M+0 to M+{client_max_offset}). None of the {len(recommendations)} "
                "recommended games have usable post-launch CCU history."
            )
        elif eligible_rec_max_offsets:
            fair_max = min(eligible_rec_max_offsets)
            month_offsets = tuple(range(fair_max + 1))
            coverage_note = (
                f"Showing the common post-launch range M+0 to M+{fair_max} "
                f"across {eligible_count} eligible recommended "
                f"game{'s' if eligible_count != 1 else ''}."
                f"{exclusion_suffix}"
            )
        else:
            month_offsets = ()
            coverage_note = "No post-launch CCU observations are available."

    all_common_offsets: Optional[set[int]] = None
    if month_offsets and series_data:
        valid_sets = [set(client_by_offset.keys())] if client_by_offset else []
        valid_sets.extend(rec_offset_sets)
        if valid_sets and all(valid_sets):
            all_common_offsets = set.intersection(*valid_sets) & set(month_offsets)
    all_recommended_common_max_offset = (
        max(all_common_offsets) if all_common_offsets else None
    )

    series: List[LifecycleCcuSeries] = []
    if client_history:
        client_values = tuple(client_by_offset.get(offset) for offset in month_offsets)
        series.append(
            LifecycleCcuSeries(
                app_id=-1,
                name=client_name,
                role="client",
                release_date=client_launch_date,
                has_ccu_history=any(v is not None for v in client_values),
                has_release_date=client_release_idx is not None,
                observed_months=sum(1 for v in client_values if v is not None),
                skipped_pre_launch_months=0,
                values=client_values,
            )
        )

    for rec, by_offset, skipped_pre_launch, has_release_date in series_data:
        aligned_values = tuple(by_offset.get(offset) for offset in month_offsets)
        observed_in_window = sum(1 for v in aligned_values if v is not None)
        series.append(
            LifecycleCcuSeries(
                app_id=rec.game.app_id,
                name=rec.game.name,
                role="recommended",
                release_date=rec.game.release_date,
                has_ccu_history=rec.game.has_ccu_history and observed_in_window > 0,
                has_release_date=has_release_date,
                observed_months=observed_in_window,
                skipped_pre_launch_months=skipped_pre_launch,
                values=aligned_values,
            )
        )

    return LifecycleCcuComparison(
        period=period,
        month_offsets=month_offsets,
        client_month_count=len(client_by_offset),
        all_recommended_common_max_offset=all_recommended_common_max_offset,
        coverage_note=coverage_note,
        series=tuple(series),
    )


def _build_calendar_comparison_for_period(
    recommendations: Sequence[ProfileGameRecommendation],
    period: ComparisonPeriod,
) -> CcuComparison:
    """Align calendar-month CCU across recommended games for the selected window.

    When a fixed period (e.g. 12m) is chosen, keeps the most recent N calendar
    months present across the recommended games. Missing months remain None.
    """
    month_set: set[str] = set()
    for rec in recommendations:
        month_set.update(point.month for point in rec.ccu_history)

    all_months = sorted(month_set)
    window_months = COMPARISON_PERIOD_MONTHS[period]
    if window_months is not None and len(all_months) > window_months:
        months = tuple(all_months[-window_months:])
    else:
        months = tuple(all_months)

    series: List[CcuComparisonSeries] = []
    for rec in recommendations:
        by_month = {point.month: point.avg_players for point in rec.ccu_history}
        aligned = tuple(by_month.get(month) for month in months)
        observed_in_window = sum(1 for val in aligned if val is not None)
        series.append(
            CcuComparisonSeries(
                app_id=rec.game.app_id,
                name=rec.game.name,
                role="recommended",
                has_ccu_history=rec.game.has_ccu_history and observed_in_window > 0,
                observed_months=observed_in_window,
                values=aligned,
            )
        )

    return CcuComparison(months=months, series=tuple(series))


def recommend_for_profile(
    catalog: GameCatalog,
    profile: GameProfileInput,
    *,
    comparison_period: ComparisonPeriod = "12m",
    reference_date: Optional[date] = None,
) -> ProfileRecommendationResult:
    """Recommend exactly the top 5 similar Steam games for a client game profile."""
    if comparison_period not in COMPARISON_PERIOD_MONTHS:
        raise ValueError(
            f"Unsupported comparison_period '{comparison_period}'. "
            f"Choose one of: {', '.join(COMPARISON_PERIOD_MONTHS.keys())}."
        )

    try:
        parsed_launch = date.fromisoformat(profile.launch_date.strip())
    except (AttributeError, ValueError) as error:
        raise ValueError("launch_date must be a valid YYYY-MM-DD date.") from error

    if (
        isinstance(profile.price, bool)
        or not isinstance(profile.price, (int, float))
        or not np.isfinite(profile.price)
        or profile.price < 0
    ):
        raise ValueError("price must be a finite number greater than or equal to 0.")

    options = catalog.get_metadata_options()
    genres, norm_genres = _validate_catalog_tokens(
        "genre",
        profile.genres,
        {item.casefold(): item for item in options.genres},
    )
    categories, norm_categories = _validate_catalog_tokens(
        "category",
        profile.categories,
        {item.casefold(): item for item in options.categories},
    )
    tags, norm_tags = _validate_catalog_tokens(
        "tag",
        profile.tags,
        {item.casefold(): item for item in options.tags},
    )

    today = reference_date if reference_date is not None else date.today()
    validated_ccu = _validate_client_monthly_ccu(
        profile.monthly_ccu,
        parsed_launch,
        comparison_period,
        today,
    )

    clean_name = (
        profile.game_name.strip()
        if isinstance(profile.game_name, str) and profile.game_name.strip()
        else None
    )

    normalized_profile = GameProfileInput(
        game_name=clean_name,
        launch_date=parsed_launch.isoformat(),
        price=round(float(profile.price), 2),
        genres=genres,
        categories=categories,
        tags=tags,
        monthly_ccu=validated_ccu,
    )

    virtual_game = GameRecord(
        app_id=-1,
        name=clean_name or "Your game",
        genres=genres,
        categories=categories,
        tags=tags,
        has_ccu_history=False,
        _norm_genres=norm_genres,
        _norm_categories=norm_categories,
        _norm_tags=norm_tags,
        release_date=normalized_profile.launch_date,
        price=normalized_profile.price,
    )

    warnings: List[str] = []
    active_fields: List[Tuple[str, float, Tuple[str, ...]]] = []
    for field, weight in FIELD_WEIGHTS.items():
        _, norm_tokens = _field_tokens(virtual_game, field)
        if norm_tokens:
            active_fields.append((field, weight, norm_tokens))

    if not active_fields:
        raise ValueError(
            "Select at least one genre, category, or tag to find similar games."
        )

    distinct_metadata_tokens = (
        set(norm_genres) | set(norm_categories) | set(norm_tags)
    )
    if len(distinct_metadata_tokens) < MINIMUM_CONFIDENT_METADATA_TOKENS:
        count = len(distinct_metadata_tokens)
        warnings.append(
            f"Low-confidence similarity: only {count} distinct metadata "
            f"token{'s' if count != 1 else ''} provided; add more tags, genres, "
            "or categories for sharper matches."
        )

    top_scored = _score_weighted_jaccard(
        catalog,
        active_fields,
        require_post_launch_ccu=True,
        limit=PROFILE_RECOMMENDATION_LIMIT,
    )

    recommendations: List[ProfileGameRecommendation] = []
    for score, _, _, candidate_id in top_scored:
        candidate = catalog.get_game(candidate_id)
        if candidate is None:
            continue

        shared_genres = _shared_display_tokens(virtual_game, candidate, "genres")
        shared_categories = _shared_display_tokens(
            virtual_game, candidate, "categories"
        )
        shared_tags = _shared_display_tokens(virtual_game, candidate, "tags")
        missing_genres, extra_genres = _diff_display_tokens(
            virtual_game, candidate, "genres"
        )
        missing_categories, extra_categories = _diff_display_tokens(
            virtual_game, candidate, "categories"
        )
        missing_tags, extra_tags = _diff_display_tokens(
            virtual_game, candidate, "tags"
        )

        recommendations.append(
            ProfileGameRecommendation(
                game=candidate,
                similarity_score=score,
                shared_genres=shared_genres,
                shared_categories=shared_categories,
                shared_tags=shared_tags,
                missing_from_recommended_genres=missing_genres,
                missing_from_recommended_categories=missing_categories,
                missing_from_recommended_tags=missing_tags,
                extra_in_recommended_genres=extra_genres,
                extra_in_recommended_categories=extra_categories,
                extra_in_recommended_tags=extra_tags,
                price_comparison=_compare_prices(
                    normalized_profile.price,
                    candidate.price,
                ),
                launch_date_comparison=_compare_launch_dates(
                    parsed_launch,
                    candidate.release_date,
                ),
                explanation=_build_explanation(
                    shared_genres, shared_categories, shared_tags
                ),
                ccu_history=catalog.get_ccu_history(candidate_id),
            )
        )

    rec_tuple = tuple(recommendations)
    if len(rec_tuple) == 0:
        warnings.append(
            "No games with usable historical post-launch CCU data matched your "
            "selected genres, categories, and tags. Games without post-launch "
            "CCU history are excluded and were not used to fill the list."
        )
    elif len(rec_tuple) < PROFILE_RECOMMENDATION_LIMIT:
        count = len(rec_tuple)
        warnings.append(
            f"Only {count} similar game{'s' if count != 1 else ''} with usable "
            f"historical post-launch CCU data matched your profile (fewer than "
            f"{PROFILE_RECOMMENDATION_LIMIT}). Games without post-launch CCU "
            "history were excluded rather than used to fill the remaining slots."
        )

    for rec in rec_tuple:
        rec_conflicts = catalog.get_ccu_conflicts(rec.game.app_id)
        if rec_conflicts:
            warnings.append(
                f"Conflicting duplicate CCU observations excluded for "
                f"{rec.game.name} (AppID {rec.game.app_id}) in: "
                f"{', '.join(rec_conflicts)}."
            )

    lifecycle = _build_lifecycle_ccu_comparison(
        rec_tuple,
        comparison_period,
        client_name=clean_name or "Your game",
        client_launch_date=normalized_profile.launch_date,
        client_history=validated_ccu,
    )
    skipped_games = [
        f"{series.name} ({series.skipped_pre_launch_months})"
        for series in lifecycle.series
        if series.skipped_pre_launch_months > 0
    ]
    if skipped_games:
        warnings.append(
            "Pre-launch CCU observations (before the listed Steam release month) "
            "are omitted from the lifecycle alignment for: "
            + ", ".join(skipped_games)
            + "."
        )

    calendar = _build_calendar_comparison_for_period(rec_tuple, comparison_period)

    return ProfileRecommendationResult(
        input_profile=normalized_profile,
        comparison_period=comparison_period,
        recommendations=rec_tuple,
        ccu_comparison=calendar,
        lifecycle_ccu_comparison=lifecycle,
        warnings=tuple(warnings),
    )


def recommend_similar_games(
    catalog: GameCatalog,
    game_name: str = "",
    *,
    app_id: Optional[int] = None,
    limit: int = 5,
) -> RecommendationResult:
    """Find metadata-similar games and return comparable historical CCU series."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")

    lookup = lookup_game(catalog, game_name, app_id=app_id)
    if lookup.status != "matched" or lookup.game is None:
        return RecommendationResult(
            lookup=lookup,
            recommendations=(),
            selected_ccu_history=(),
            ccu_comparison=CcuComparison(months=(), series=()),
            warnings=(),
        )

    selected = lookup.game
    selected_history = catalog.get_ccu_history(selected.app_id)
    warnings: List[str] = []

    selected_conflicts = catalog.get_ccu_conflicts(selected.app_id)
    if selected_conflicts:
        warnings.append(
            f"Conflicting duplicate CCU observations excluded for {selected.name} "
            f"(AppID {selected.app_id}) in: {', '.join(selected_conflicts)}."
        )

    if not selected.has_ccu_history:
        warnings.append(
            f"No historical monthly CCU data is available for {selected.name} "
            f"(AppID {selected.app_id})."
        )

    active_fields: List[Tuple[str, float, Tuple[str, ...]]] = []
    for field, weight in FIELD_WEIGHTS.items():
        _, norm_tokens = _field_tokens(selected, field)
        if norm_tokens:
            active_fields.append((field, weight, norm_tokens))

    if not active_fields:
        warnings.append(
            f"{selected.name} has no genres, categories, or tags metadata "
            "available for similarity matching."
        )
        return RecommendationResult(
            lookup=lookup,
            recommendations=(),
            selected_ccu_history=selected_history,
            ccu_comparison=build_ccu_comparison(selected, selected_history, ()),
            warnings=tuple(warnings),
        )

    distinct_metadata_tokens = (
        set(selected._norm_genres)
        | set(selected._norm_categories)
        | set(selected._norm_tags)
    )
    if len(distinct_metadata_tokens) < MINIMUM_CONFIDENT_METADATA_TOKENS:
        count = len(distinct_metadata_tokens)
        warnings.append(
            f"Low-confidence similarity for {selected.name}: only {count} "
            f"distinct metadata token{'s' if count != 1 else ''} available; "
            "matches may be broad."
        )

    top_scored = _score_weighted_jaccard(
        catalog,
        active_fields,
        exclude_app_id=selected.app_id,
        limit=limit,
    )

    recommendations: List[GameRecommendation] = []
    for score, _, _, candidate_id in top_scored:
        candidate = catalog.get_game(candidate_id)
        if candidate is None:
            continue
        shared_genres = _shared_display_tokens(selected, candidate, "genres")
        shared_categories = _shared_display_tokens(
            selected, candidate, "categories"
        )
        shared_tags = _shared_display_tokens(selected, candidate, "tags")
        recommendations.append(
            GameRecommendation(
                game=candidate,
                similarity_score=score,
                shared_genres=shared_genres,
                shared_categories=shared_categories,
                shared_tags=shared_tags,
                explanation=_build_explanation(
                    shared_genres, shared_categories, shared_tags
                ),
                ccu_history=catalog.get_ccu_history(candidate_id),
            )
        )

    rec_tuple = tuple(recommendations)
    for rec in rec_tuple:
        rec_conflicts = catalog.get_ccu_conflicts(rec.game.app_id)
        if rec_conflicts:
            warnings.append(
                f"Conflicting duplicate CCU observations excluded for "
                f"{rec.game.name} (AppID {rec.game.app_id}) in: "
                f"{', '.join(rec_conflicts)}."
            )

    comparison = build_ccu_comparison(selected, selected_history, rec_tuple)

    return RecommendationResult(
        lookup=lookup,
        recommendations=rec_tuple,
        selected_ccu_history=selected_history,
        ccu_comparison=comparison,
        warnings=tuple(warnings),
    )
