"""Lightweight reader for precomputed overview statistics and model metadata."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from src.steam_ccu.monthly_forecasting_service import (
    load_production_predictor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_INTEGRITY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "dataset_integrity.csv"
)
TARGET_DISTRIBUTION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "target_distribution.csv"
)
TARGET_MONTH_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "target_month_summary.csv"
)
SPLIT_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_training_v1"
    / "split_summary.csv"
)
VALIDATION_SUMMARY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_forecasting_validation_summary.csv"
)


@dataclass(frozen=True)
class DatasetStatistics:
    """Dataset coverage counts from precomputed EDA and validation summaries."""

    consecutive_monthly_pairs: Optional[int]
    distinct_games_with_pairs: Optional[int]
    input_month_min: Optional[str]
    input_month_max: Optional[str]
    target_month_min: Optional[str]
    target_month_max: Optional[str]
    raw_monthly_observations: Optional[int]
    raw_monthly_distinct_games: Optional[int]
    dataset1_unique_games: Optional[int]
    monthly_games_matching_dataset1: Optional[int]
    monthly_games_without_dataset1_match: Optional[int]
    genuine_zero_target_rows: Optional[int]


@dataclass(frozen=True)
class CcuDistribution:
    """Precomputed target CCU distribution summary."""

    count: Optional[int]
    zero_count: Optional[int]
    zero_percent: Optional[float]
    mean: Optional[float]
    median: Optional[float]
    percentile_25: Optional[float]
    percentile_75: Optional[float]
    iqr: Optional[float]
    percentile_95: Optional[float]
    percentile_99: Optional[float]
    maximum: Optional[float]
    raw_skewness: Optional[float]
    log1p_skewness: Optional[float]


@dataclass(frozen=True)
class MonthlyActivityPoint:
    """One calendar month of observed game counts and target CCU aggregates."""

    month: str
    observed_games: int
    pair_count: int
    mean_target_ccu: float
    median_target_ccu: float


@dataclass(frozen=True)
class ChronologicalSplitSummary:
    """Precomputed training, validation, or test chronological split summary."""

    split: str
    target_month_start: Optional[str]
    target_month_end: Optional[str]
    row_count: int
    game_count: int


@dataclass(frozen=True)
class ProductionModelMetadata:
    """Metadata read from the saved production forecasting artifact."""

    model_name: str
    feature_configuration: str
    feature_count: int
    feature_columns: Tuple[str, ...]
    target_transformation: str
    minimum_history_months: int
    training_row_count: int


@dataclass(frozen=True)
class OverviewResult:
    """Complete overview payload composed from lightweight project artifacts."""

    dataset_statistics: Optional[DatasetStatistics]
    ccu_distribution: Optional[CcuDistribution]
    monthly_activity: Tuple[MonthlyActivityPoint, ...]
    chronological_splits: Tuple[ChronologicalSplitSummary, ...]
    production_model: Optional[ProductionModelMetadata]
    warnings: Tuple[str, ...]


def _read_csv_safe(
    path: Path,
    required_columns: set[str],
    label: str,
    warnings: List[str],
) -> Optional[pd.DataFrame]:
    if not path.is_file():
        warnings.append(f"{label} is unavailable.")
        return None
    try:
        frame = pd.read_csv(path)
    except (
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ):
        warnings.append(f"{label} could not be parsed.")
        return None

    if not required_columns.issubset(set(frame.columns)):
        warnings.append(f"{label} is missing expected columns.")
        return None

    return frame


def _parse_int(value: object) -> Optional[int]:
    if value is None or pd.isna(value) or isinstance(value, bool):
        return None
    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    return int(numeric)


def _parse_float(value: object) -> Optional[float]:
    if value is None or pd.isna(value) or isinstance(value, bool):
        return None
    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _parse_text(value: object) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _read_key_value_table(
    path: Path,
    key_col: str,
    val_col: str,
    label: str,
    warnings: List[str],
) -> Optional[Dict[str, object]]:
    frame = _read_csv_safe(path, {key_col, val_col}, label, warnings)
    if frame is None:
        return None

    mapping: Dict[str, object] = {}
    for key, val in zip(frame[key_col], frame[val_col]):
        cleaned_key = _parse_text(key)
        if cleaned_key is not None:
            mapping[cleaned_key] = val

    if not mapping:
        warnings.append(f"{label} contains no rows.")
        return None
    return mapping


def _load_dataset_statistics(
    integrity_path: Path,
    validation_path: Path,
    warnings: List[str],
) -> Optional[DatasetStatistics]:
    integrity = _read_key_value_table(
        integrity_path,
        "metric",
        "value",
        "Dataset integrity summary",
        warnings,
    )
    validation = _read_key_value_table(
        validation_path,
        "check",
        "value",
        "Dataset validation summary",
        warnings,
    )

    if integrity is None and validation is None:
        return None

    integrity = integrity or {}
    validation = validation or {}

    integrity_row_count = _parse_int(integrity.get("row_count"))

    stats = DatasetStatistics(
        consecutive_monthly_pairs=(
            integrity_row_count
            if integrity_row_count is not None
            else _parse_int(validation.get("consecutive_input_target_pairs"))
        ),
        distinct_games_with_pairs=_parse_int(integrity.get("unique_appids")),
        input_month_min=_parse_text(integrity.get("input_month_minimum")),
        input_month_max=_parse_text(integrity.get("input_month_maximum")),
        target_month_min=_parse_text(integrity.get("target_month_minimum")),
        target_month_max=_parse_text(integrity.get("target_month_maximum")),
        raw_monthly_observations=_parse_int(
            validation.get("monthly_observation_rows")
        ),
        raw_monthly_distinct_games=_parse_int(
            validation.get("unique_monthly_appids")
        ),
        dataset1_unique_games=_parse_int(
            validation.get("dataset1_unique_appids")
        ),
        monthly_games_matching_dataset1=_parse_int(
            validation.get("monthly_appids_matching_dataset1")
        ),
        monthly_games_without_dataset1_match=_parse_int(
            validation.get("monthly_appids_without_dataset1_match")
        ),
        genuine_zero_target_rows=(
            _parse_int(integrity.get("genuine_zero_target_rows"))
            if "genuine_zero_target_rows" in integrity
            else _parse_int(validation.get("genuine_zero_target_count"))
        ),
    )

    has_any_value = any(
        value is not None
        for value in (
            stats.consecutive_monthly_pairs,
            stats.distinct_games_with_pairs,
            stats.input_month_min,
            stats.input_month_max,
            stats.target_month_min,
            stats.target_month_max,
            stats.raw_monthly_observations,
            stats.raw_monthly_distinct_games,
            stats.dataset1_unique_games,
            stats.monthly_games_matching_dataset1,
            stats.monthly_games_without_dataset1_match,
            stats.genuine_zero_target_rows,
        )
    )
    return stats if has_any_value else None


def _load_ccu_distribution(
    distribution_path: Path,
    warnings: List[str],
) -> Optional[CcuDistribution]:
    dist = _read_key_value_table(
        distribution_path,
        "metric",
        "value",
        "Target CCU distribution summary",
        warnings,
    )
    if dist is None:
        return None

    p25 = _parse_float(dist.get("percentile_25"))
    p75 = _parse_float(dist.get("percentile_75"))
    iqr = (p75 - p25) if (p25 is not None and p75 is not None) else None

    result = CcuDistribution(
        count=_parse_int(dist.get("count")),
        zero_count=_parse_int(dist.get("zero_count")),
        zero_percent=_parse_float(dist.get("zero_percent")),
        mean=_parse_float(dist.get("mean")),
        median=_parse_float(dist.get("median")),
        percentile_25=p25,
        percentile_75=p75,
        iqr=iqr,
        percentile_95=_parse_float(dist.get("percentile_95")),
        percentile_99=_parse_float(dist.get("percentile_99")),
        maximum=_parse_float(dist.get("maximum")),
        raw_skewness=_parse_float(dist.get("skewness")),
        log1p_skewness=_parse_float(dist.get("log1p_skewness_nonnegative_values")),
    )

    has_any_value = any(
        value is not None
        for value in (
            result.count,
            result.mean,
            result.median,
            result.percentile_25,
            result.percentile_75,
            result.percentile_95,
            result.percentile_99,
            result.maximum,
        )
    )
    return result if has_any_value else None


def _load_monthly_activity(
    monthly_summary_path: Path,
    warnings: List[str],
) -> Tuple[MonthlyActivityPoint, ...]:
    required = {
        "target_month",
        "unique_games",
        "pair_count",
        "target_average",
        "target_median",
    }
    frame = _read_csv_safe(
        monthly_summary_path,
        required,
        "Monthly activity summary",
        warnings,
    )
    if frame is None:
        return ()

    points: List[MonthlyActivityPoint] = []
    skipped_rows = 0

    for month_raw, games_raw, pairs_raw, mean_raw, median_raw in zip(
        frame["target_month"],
        frame["unique_games"],
        frame["pair_count"],
        frame["target_average"],
        frame["target_median"],
    ):
        month = _parse_text(month_raw)
        games = _parse_int(games_raw)
        pairs = _parse_int(pairs_raw)
        mean_ccu = _parse_float(mean_raw)
        median_ccu = _parse_float(median_raw)

        if (
            month is None
            or games is None
            or pairs is None
            or mean_ccu is None
            or median_ccu is None
            or games < 0
            or pairs < 0
            or mean_ccu < 0
            or median_ccu < 0
        ):
            skipped_rows += 1
            continue

        points.append(
            MonthlyActivityPoint(
                month=month,
                observed_games=games,
                pair_count=pairs,
                mean_target_ccu=mean_ccu,
                median_target_ccu=median_ccu,
            )
        )

    if skipped_rows > 0:
        warnings.append(
            f"Monthly activity summary skipped {skipped_rows} malformed row(s)."
        )

    points.sort(key=lambda item: item.month)
    return tuple(points)


def _load_chronological_splits(
    split_summary_path: Path,
    warnings: List[str],
) -> Tuple[ChronologicalSplitSummary, ...]:
    required = {
        "split",
        "target_month_start",
        "target_month_end",
        "row_count",
        "game_count",
    }
    frame = _read_csv_safe(
        split_summary_path,
        required,
        "Chronological split summary",
        warnings,
    )
    if frame is None:
        return ()

    splits: List[ChronologicalSplitSummary] = []
    skipped_rows = 0

    for split_raw, start_raw, end_raw, rows_raw, games_raw in zip(
        frame["split"],
        frame["target_month_start"],
        frame["target_month_end"],
        frame["row_count"],
        frame["game_count"],
    ):
        split_name = _parse_text(split_raw)
        row_count = _parse_int(rows_raw)
        game_count = _parse_int(games_raw)
        if (
            split_name is None
            or row_count is None
            or game_count is None
            or row_count < 0
            or game_count < 0
        ):
            skipped_rows += 1
            continue

        splits.append(
            ChronologicalSplitSummary(
                split=split_name,
                target_month_start=_parse_text(start_raw),
                target_month_end=_parse_text(end_raw),
                row_count=row_count,
                game_count=game_count,
            )
        )

    if skipped_rows > 0:
        warnings.append(
            f"Chronological split summary skipped {skipped_rows} malformed row(s)."
        )

    return tuple(splits)


def _load_production_model_metadata(
    warnings: List[str],
) -> Optional[ProductionModelMetadata]:
    try:
        predictor = load_production_predictor()
    except FileNotFoundError:
        warnings.append("Production forecasting model artifact is unavailable.")
        return None
    except Exception:
        warnings.append("Production forecasting model metadata could not be read.")
        return None

    raw = getattr(predictor, "metadata", None)
    if not isinstance(raw, dict):
        warnings.append("Production forecasting model metadata is malformed.")
        return None

    model_name = _parse_text(raw.get("model_name"))
    feature_config = _parse_text(raw.get("feature_configuration"))
    target_transform = _parse_text(raw.get("target_transformation"))
    training_rows = _parse_int(raw.get("training_row_count"))
    min_history = _parse_int(raw.get("minimum_history_months"))
    raw_columns = raw.get("feature_columns")

    if (
        model_name is None
        or feature_config is None
        or target_transform is None
        or training_rows is None
        or min_history is None
        or not isinstance(raw_columns, (list, tuple))
        or not all(isinstance(col, str) and col.strip() for col in raw_columns)
    ):
        warnings.append("Production forecasting model metadata is incomplete.")
        return None

    feature_columns = tuple(col.strip() for col in raw_columns)
    return ProductionModelMetadata(
        model_name=model_name,
        feature_configuration=feature_config,
        feature_count=len(feature_columns),
        feature_columns=feature_columns,
        target_transformation=target_transform,
        minimum_history_months=min_history,
        training_row_count=training_rows,
    )


def get_overview_summary(
    *,
    dataset_integrity_path: Optional[Union[str, Path]] = None,
    target_distribution_path: Optional[Union[str, Path]] = None,
    target_month_summary_path: Optional[Union[str, Path]] = None,
    split_summary_path: Optional[Union[str, Path]] = None,
    validation_summary_path: Optional[Union[str, Path]] = None,
) -> OverviewResult:
    """Assemble overview statistics from precomputed summaries and model metadata."""
    warnings: List[str] = []

    integrity_p = (
        Path(dataset_integrity_path)
        if dataset_integrity_path is not None
        else DATASET_INTEGRITY_PATH
    )
    distribution_p = (
        Path(target_distribution_path)
        if target_distribution_path is not None
        else TARGET_DISTRIBUTION_PATH
    )
    monthly_p = (
        Path(target_month_summary_path)
        if target_month_summary_path is not None
        else TARGET_MONTH_SUMMARY_PATH
    )
    split_p = (
        Path(split_summary_path)
        if split_summary_path is not None
        else SPLIT_SUMMARY_PATH
    )
    validation_p = (
        Path(validation_summary_path)
        if validation_summary_path is not None
        else VALIDATION_SUMMARY_PATH
    )

    dataset_stats = _load_dataset_statistics(integrity_p, validation_p, warnings)
    ccu_distribution = _load_ccu_distribution(distribution_p, warnings)
    monthly_activity = _load_monthly_activity(monthly_p, warnings)
    chronological_splits = _load_chronological_splits(split_p, warnings)
    production_model = _load_production_model_metadata(warnings)

    return OverviewResult(
        dataset_statistics=dataset_stats,
        ccu_distribution=ccu_distribution,
        monthly_activity=monthly_activity,
        chronological_splits=chronological_splits,
        production_model=production_model,
        warnings=tuple(warnings),
    )
