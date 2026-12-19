"""Lightweight reader and aggregator for precomputed data-analysis artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.launch_advisor.overview_service import (
    ChronologicalSplitSummary,
    CcuDistribution,
    DatasetStatistics,
    MonthlyActivityPoint,
    ProductionModelMetadata,
    _load_chronological_splits,
    _load_ccu_distribution,
    _load_dataset_statistics,
    _load_monthly_activity,
    _load_production_model_metadata,
    _parse_float,
    _parse_int,
    _parse_text,
    _read_csv_safe,
    _read_key_value_table,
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
CCU_GROUP_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "input_ccu_group_summary_train_only.csv"
)
MISSINGNESS_BY_FEATURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "missingness_by_feature.csv"
)
ROW_RETENTION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "row_retention_scenarios.csv"
)
FEATURE_CORRELATIONS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_eda"
    / "tables"
    / "feature_correlations_train_only.csv"
)
SPLIT_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_training_v1"
    / "split_summary.csv"
)
TRAINING_VALIDATION_SUMMARY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_training_v1"
    / "validation_summary.csv"
)
DATASET_VALIDATION_SUMMARY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_forecasting_validation_summary.csv"
)
METADATA_MODEL_COMPARISON_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_metadata_experiments"
    / "model_comparison.csv"
)
METADATA_CCU_GROUP_METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_metadata_experiments"
    / "ccu_group_metrics.csv"
)
METADATA_TEST_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_metadata_experiments"
    / "test_predictions.csv"
)
FEATURE_EXP_METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_feature_experiments"
    / "detailed_metrics.csv"
)
FEATURE_EXP_CCU_GROUP_METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_feature_experiments"
    / "ccu_group_metrics.csv"
)
FEATURE_EXP_IMPORTANCE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_feature_experiments"
    / "feature_importance.csv"
)

CALENDAR_MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


@dataclass(frozen=True)
class CcuGroupSummary:
    group: str
    boundary: str
    row_count: int
    input_ccu_min: float
    input_ccu_max: float
    target_mean: float
    target_median: float
    target_p25: float
    target_p75: float
    analysis_split: str


@dataclass(frozen=True)
class MissingnessItem:
    feature: str
    missing_count: int
    missing_percent: float
    dtype: str


@dataclass(frozen=True)
class RowRetentionScenario:
    scenario: str
    rows_available: int
    percent_of_dataset: float
    rows_not_available: int


@dataclass(frozen=True)
class TrainingEligibilitySummary:
    raw_monthly_observations: Optional[int]
    valid_average_observations: Optional[int]
    games_with_valid_observations: Optional[int]
    inputs_meeting_min_history: Optional[int]
    inputs_below_min_history: Optional[int]
    eligible_training_examples: Optional[int]
    unique_training_games: Optional[int]
    genuine_zero_targets: Optional[int]
    metadata_matched_games: Optional[int]
    games_without_metadata_match: Optional[int]
    internal_missing_next_month_gaps: Optional[int]
    terminal_observations_without_next_month: Optional[int]
    duplicate_appid_month_groups: Optional[int]
    invalid_monthly_appid_rows: Optional[int]
    invalid_month_rows: Optional[int]


@dataclass(frozen=True)
class CalendarSeasonalityPoint:
    month_number: int
    month_label: str
    years_observed: int
    avg_observed_games: float
    mean_of_monthly_means: float
    mean_of_monthly_medians: float


@dataclass(frozen=True)
class FeatureCorrelationItem:
    feature: str
    pair_count: int
    pearson_with_target: float
    spearman_with_target: float
    analysis_split: str


@dataclass(frozen=True)
class ExperimentalEvaluationRow:
    experiment_source: str
    model_name: str
    feature_configuration: str
    target_transformation: str
    split: str
    cohort: str
    row_count: Optional[int]
    mae: float
    rmse: float
    r2: float
    median_absolute_error: float


@dataclass(frozen=True)
class FeatureImportanceItem:
    feature: str
    importance: float
    model_name: str
    feature_configuration: str
    target_transformation: str
    experiment_source: str


@dataclass(frozen=True)
class CcuGroupErrorRow:
    experiment_source: str
    model_name: str
    feature_configuration: str
    target_transformation: str
    split: str
    cohort: str
    ccu_group: str
    boundary: str
    row_count: int
    mae: float
    rmse: float
    r2: float
    median_absolute_error: float


@dataclass(frozen=True)
class MonthlyActualVsPredictedPoint:
    month: str
    observation_count: int
    mean_actual_ccu: float
    mean_predicted_ccu: float
    median_actual_ccu: float
    median_predicted_ccu: float
    mae: float
    median_absolute_error: float


@dataclass(frozen=True)
class CcuBandActualVsPredicted:
    band: str
    observation_count: int
    mean_actual_ccu: float
    mean_predicted_ccu: float
    median_actual_ccu: float
    median_predicted_ccu: float
    mae: float
    median_absolute_error: float


@dataclass(frozen=True)
class ResidualBucket:
    bucket: str
    observation_count: int
    share_percent: float


@dataclass(frozen=True)
class PredictionComparisonSummary:
    experiment_source: str
    model_name: str
    target_transformation: str
    split: str
    cohort: str
    total_observations: int
    mean_residual: float
    median_residual: float
    p10_residual: float
    p25_residual: float
    p75_residual: float
    p90_residual: float
    mae: float
    median_absolute_error: float
    monthly_series: Tuple[MonthlyActualVsPredictedPoint, ...]
    ccu_bands: Tuple[CcuBandActualVsPredicted, ...]
    residual_buckets: Tuple[ResidualBucket, ...]


@dataclass(frozen=True)
class AnalysisResult:
    dataset_statistics: Optional[DatasetStatistics]
    training_eligibility: Optional[TrainingEligibilitySummary]
    ccu_distribution: Optional[CcuDistribution]
    ccu_groups: Tuple[CcuGroupSummary, ...]
    missingness: Tuple[MissingnessItem, ...]
    row_retention: Tuple[RowRetentionScenario, ...]
    monthly_activity: Tuple[MonthlyActivityPoint, ...]
    calendar_seasonality: Tuple[CalendarSeasonalityPoint, ...]
    feature_correlations: Tuple[FeatureCorrelationItem, ...]
    chronological_splits: Tuple[ChronologicalSplitSummary, ...]
    production_model: Optional[ProductionModelMetadata]
    experimental_evaluations: Tuple[ExperimentalEvaluationRow, ...]
    feature_importance: Tuple[FeatureImportanceItem, ...]
    ccu_group_errors: Tuple[CcuGroupErrorRow, ...]
    prediction_comparison: Optional[PredictionComparisonSummary]
    warnings: Tuple[str, ...]


def _load_ccu_groups(
    path: Path,
    warnings: List[str],
) -> Tuple[CcuGroupSummary, ...]:
    required = {
        "input_ccu_group",
        "boundary",
        "row_count",
        "input_ccu_minimum",
        "input_ccu_maximum",
        "target_mean",
        "target_median",
        "target_25th_percentile",
        "target_75th_percentile",
        "analysis_split",
    }
    frame = _read_csv_safe(path, required, "CCU group summary", warnings)
    if frame is None:
        return ()

    items: List[CcuGroupSummary] = []
    skipped = 0
    for row in frame.to_dict(orient="records"):
        group = _parse_text(row.get("input_ccu_group"))
        boundary = _parse_text(row.get("boundary"))
        split = _parse_text(row.get("analysis_split"))
        row_count = _parse_int(row.get("row_count"))
        ccu_min = _parse_float(row.get("input_ccu_minimum"))
        ccu_max = _parse_float(row.get("input_ccu_maximum"))
        t_mean = _parse_float(row.get("target_mean"))
        t_median = _parse_float(row.get("target_median"))
        t_p25 = _parse_float(row.get("target_25th_percentile"))
        t_p75 = _parse_float(row.get("target_75th_percentile"))
        if (
            group is None
            or boundary is None
            or split is None
            or row_count is None
            or ccu_min is None
            or ccu_max is None
            or t_mean is None
            or t_median is None
            or t_p25 is None
            or t_p75 is None
        ):
            skipped += 1
            continue
        items.append(
            CcuGroupSummary(
                group=group,
                boundary=boundary,
                row_count=row_count,
                input_ccu_min=ccu_min,
                input_ccu_max=ccu_max,
                target_mean=t_mean,
                target_median=t_median,
                target_p25=t_p25,
                target_p75=t_p75,
                analysis_split=split,
            )
        )
    if skipped > 0:
        warnings.append(f"CCU group summary skipped {skipped} malformed row(s).")
    return tuple(items)


def _load_missingness(
    path: Path,
    warnings: List[str],
) -> Tuple[MissingnessItem, ...]:
    required = {"feature", "missing_count", "missing_percent", "dtype"}
    frame = _read_csv_safe(path, required, "Feature missingness summary", warnings)
    if frame is None:
        return ()

    items: List[MissingnessItem] = []
    skipped = 0
    for feature_raw, count_raw, pct_raw, dtype_raw in zip(
        frame["feature"],
        frame["missing_count"],
        frame["missing_percent"],
        frame["dtype"],
    ):
        feature = _parse_text(feature_raw)
        count = _parse_int(count_raw)
        pct = _parse_float(pct_raw)
        dtype = _parse_text(dtype_raw)
        if feature is None or count is None or pct is None or dtype is None:
            skipped += 1
            continue
        items.append(
            MissingnessItem(
                feature=feature,
                missing_count=count,
                missing_percent=pct,
                dtype=dtype,
            )
        )
    if skipped > 0:
        warnings.append(
            f"Feature missingness summary skipped {skipped} malformed row(s)."
        )
    return tuple(items)


def _load_row_retention(
    path: Path,
    warnings: List[str],
) -> Tuple[RowRetentionScenario, ...]:
    required = {
        "scenario",
        "rows_available",
        "percent_of_dataset",
        "rows_not_available",
    }
    frame = _read_csv_safe(path, required, "Row retention scenarios", warnings)
    if frame is None:
        return ()

    items: List[RowRetentionScenario] = []
    skipped = 0
    for scen_raw, avail_raw, pct_raw, not_avail_raw in zip(
        frame["scenario"],
        frame["rows_available"],
        frame["percent_of_dataset"],
        frame["rows_not_available"],
    ):
        scenario = _parse_text(scen_raw)
        avail = _parse_int(avail_raw)
        pct = _parse_float(pct_raw)
        not_avail = _parse_int(not_avail_raw)
        if scenario is None or avail is None or pct is None or not_avail is None:
            skipped += 1
            continue
        items.append(
            RowRetentionScenario(
                scenario=scenario,
                rows_available=avail,
                percent_of_dataset=pct,
                rows_not_available=not_avail,
            )
        )
    if skipped > 0:
        warnings.append(
            f"Row retention scenarios skipped {skipped} malformed row(s)."
        )
    return tuple(items)


def _load_training_eligibility(
    path: Path,
    warnings: List[str],
) -> Optional[TrainingEligibilitySummary]:
    mapping = _read_key_value_table(
        path,
        "check",
        "value",
        "Training eligibility summary",
        warnings,
    )
    if mapping is None:
        return None

    summary = TrainingEligibilitySummary(
        raw_monthly_observations=_parse_int(mapping.get("monthly_observation_rows")),
        valid_average_observations=_parse_int(
            mapping.get("valid_average_observations")
        ),
        games_with_valid_observations=_parse_int(
            mapping.get("games_with_valid_average_observations")
        ),
        inputs_meeting_min_history=_parse_int(
            mapping.get("inputs_meeting_minimum_consecutive_history")
        ),
        inputs_below_min_history=_parse_int(
            mapping.get("inputs_below_minimum_consecutive_history")
        ),
        eligible_training_examples=_parse_int(
            mapping.get("eligible_training_examples")
        ),
        unique_training_games=_parse_int(mapping.get("unique_training_games")),
        genuine_zero_targets=_parse_int(mapping.get("zero_target_count")),
        metadata_matched_games=_parse_int(mapping.get("metadata_matched_games")),
        games_without_metadata_match=_parse_int(
            mapping.get("games_without_metadata_match")
        ),
        internal_missing_next_month_gaps=_parse_int(
            mapping.get("internal_missing_next_month_inputs")
        ),
        terminal_observations_without_next_month=_parse_int(
            mapping.get("final_observations_without_next_month_target")
        ),
        duplicate_appid_month_groups=_parse_int(
            mapping.get("duplicate_appid_month_groups")
        ),
        invalid_monthly_appid_rows=_parse_int(
            mapping.get("invalid_monthly_appid_rows")
        ),
        invalid_month_rows=_parse_int(mapping.get("invalid_month_rows")),
    )
    if all(val is None for val in summary.__dict__.values()):
        return None
    return summary


def _compute_calendar_seasonality(
    monthly_activity: Tuple[MonthlyActivityPoint, ...],
) -> Tuple[CalendarSeasonalityPoint, ...]:
    if not monthly_activity:
        return ()

    buckets: Dict[int, List[MonthlyActivityPoint]] = {}
    for point in monthly_activity:
        parts = point.month.split("-")
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        month_num = int(parts[1])
        if 1 <= month_num <= 12:
            buckets.setdefault(month_num, []).append(point)

    seasonal: List[CalendarSeasonalityPoint] = []
    for month_num in range(1, 13):
        points = buckets.get(month_num, [])
        if not points:
            continue
        n = len(points)
        seasonal.append(
            CalendarSeasonalityPoint(
                month_number=month_num,
                month_label=CALENDAR_MONTH_NAMES[month_num - 1],
                years_observed=n,
                avg_observed_games=sum(p.observed_games for p in points) / n,
                mean_of_monthly_means=sum(p.mean_target_ccu for p in points) / n,
                mean_of_monthly_medians=sum(p.median_target_ccu for p in points) / n,
            )
        )
    return tuple(seasonal)


def _load_feature_correlations(
    path: Path,
    warnings: List[str],
) -> Tuple[FeatureCorrelationItem, ...]:
    required = {
        "feature",
        "pair_count",
        "pearson_with_target",
        "spearman_with_target",
        "analysis_split",
    }
    frame = _read_csv_safe(path, required, "Feature correlations", warnings)
    if frame is None:
        return ()

    items: List[FeatureCorrelationItem] = []
    skipped = 0
    for feature_raw, count_raw, pearson_raw, spearman_raw, split_raw in zip(
        frame["feature"],
        frame["pair_count"],
        frame["pearson_with_target"],
        frame["spearman_with_target"],
        frame["analysis_split"],
    ):
        feature = _parse_text(feature_raw)
        count = _parse_int(count_raw)
        pearson = _parse_float(pearson_raw)
        spearman = _parse_float(spearman_raw)
        split = _parse_text(split_raw)
        if (
            feature is None
            or count is None
            or pearson is None
            or spearman is None
            or split is None
        ):
            skipped += 1
            continue
        items.append(
            FeatureCorrelationItem(
                feature=feature,
                pair_count=count,
                pearson_with_target=pearson,
                spearman_with_target=spearman,
                analysis_split=split,
            )
        )
    if skipped > 0:
        warnings.append(
            f"Feature correlations skipped {skipped} malformed row(s)."
        )
    return tuple(items)


def _load_experimental_evaluations(
    metadata_comparison_path: Path,
    feature_exp_metrics_path: Path,
    warnings: List[str],
) -> Tuple[ExperimentalEvaluationRow, ...]:
    rows: List[ExperimentalEvaluationRow] = []

    meta_required = {
        "configuration",
        "variant",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
        "validation_median_absolute_error",
        "validation_row_count",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_median_absolute_error",
    }
    meta_df = _read_csv_safe(
        metadata_comparison_path,
        meta_required,
        "Metadata experiment comparison",
        warnings,
    )
    if meta_df is not None:
        for row in meta_df.to_dict(orient="records"):
            config = _parse_text(row.get("configuration"))
            variant = _parse_text(row.get("variant"))
            if config == "baseline" and variant == "baseline":
                val_mae = _parse_float(row.get("validation_mae"))
                val_rmse = _parse_float(row.get("validation_rmse"))
                val_r2 = _parse_float(row.get("validation_r2"))
                val_medae = _parse_float(row.get("validation_median_absolute_error"))
                val_rows = _parse_int(row.get("validation_row_count"))
                if (
                    val_mae is not None
                    and val_rmse is not None
                    and val_r2 is not None
                    and val_medae is not None
                ):
                    rows.append(
                        ExperimentalEvaluationRow(
                            experiment_source="Metadata Experiments (baseline)",
                            model_name="Extra Trees",
                            feature_configuration="core_prediction_seasonality",
                            target_transformation="log1p",
                            split="Validation",
                            cohort="Full 6-month-eligible validation split",
                            row_count=val_rows,
                            mae=val_mae,
                            rmse=val_rmse,
                            r2=val_r2,
                            median_absolute_error=val_medae,
                        )
                    )
            if config == "price_f2p" and variant == "baseline":
                test_mae = _parse_float(row.get("test_mae"))
                test_rmse = _parse_float(row.get("test_rmse"))
                test_r2 = _parse_float(row.get("test_r2"))
                test_medae = _parse_float(row.get("test_median_absolute_error"))
                if (
                    test_mae is not None
                    and test_rmse is not None
                    and test_r2 is not None
                    and test_medae is not None
                ):
                    rows.append(
                        ExperimentalEvaluationRow(
                            experiment_source="Metadata Experiments (price_f2p baseline)",
                            model_name="Extra Trees",
                            feature_configuration="core_prediction_seasonality",
                            target_transformation="log1p",
                            split="Test",
                            cohort="Metadata-matched test subset (40,633 rows)",
                            row_count=40633,
                            mae=test_mae,
                            rmse=test_rmse,
                            r2=test_r2,
                            median_absolute_error=test_medae,
                        )
                    )

    feat_required = {
        "candidate_id",
        "feature_configuration",
        "model_name",
        "split",
        "mae",
        "rmse",
        "r2",
        "median_absolute_error",
    }
    feat_df = _read_csv_safe(
        feature_exp_metrics_path,
        feat_required,
        "Feature experiment metrics",
        warnings,
    )
    if feat_df is not None:
        for row in feat_df.to_dict(orient="records"):
            feature_config = _parse_text(row.get("feature_configuration"))
            model_name = _parse_text(row.get("model_name"))
            split = _parse_text(row.get("split"))
            mae = _parse_float(row.get("mae"))
            rmse = _parse_float(row.get("rmse"))
            r2 = _parse_float(row.get("r2"))
            medae = _parse_float(row.get("median_absolute_error"))
            if (
                feature_config != "core_prediction_seasonality"
                or split not in {"Validation", "Test"}
                or model_name is None
                or mae is None
                or rmse is None
                or r2 is None
                or medae is None
            ):
                continue
            target_transform = (
                "persistence" if model_name == "Persistence" else "direct"
            )
            row_count = 45298 if split == "Validation" else 42375
            rows.append(
                ExperimentalEvaluationRow(
                    experiment_source="Feature Experiments (direct target)",
                    model_name=model_name,
                    feature_configuration=feature_config,
                    target_transformation=target_transform,
                    split=split,
                    cohort="Full 6-month-eligible split",
                    row_count=row_count,
                    mae=mae,
                    rmse=rmse,
                    r2=r2,
                    median_absolute_error=medae,
                )
            )

    return tuple(rows)


def _load_feature_importance(
    path: Path,
    warnings: List[str],
) -> Tuple[FeatureImportanceItem, ...]:
    required = {"feature", "importance", "model_name", "feature_configuration"}
    frame = _read_csv_safe(path, required, "Feature importance", warnings)
    if frame is None:
        return ()

    items: List[FeatureImportanceItem] = []
    skipped = 0
    for feature_raw, imp_raw, model_raw, config_raw in zip(
        frame["feature"],
        frame["importance"],
        frame["model_name"],
        frame["feature_configuration"],
    ):
        feature = _parse_text(feature_raw)
        imp = _parse_float(imp_raw)
        model_name = _parse_text(model_raw)
        config = _parse_text(config_raw)
        if (
            feature is None
            or imp is None
            or model_name is None
            or config is None
        ):
            skipped += 1
            continue
        items.append(
            FeatureImportanceItem(
                feature=feature,
                importance=imp,
                model_name=model_name,
                feature_configuration=config,
                target_transformation="direct",
                experiment_source="Feature Experiments (direct target)",
            )
        )
    if skipped > 0:
        warnings.append(
            f"Feature importance skipped {skipped} malformed row(s)."
        )
    items.sort(key=lambda item: -item.importance)
    return tuple(items)


def _load_ccu_group_errors(
    metadata_group_path: Path,
    feature_group_path: Path,
    warnings: List[str],
) -> Tuple[CcuGroupErrorRow, ...]:
    rows: List[CcuGroupErrorRow] = []

    meta_required = {
        "candidate_id",
        "model_name",
        "split",
        "ccu_group",
        "boundary",
        "row_count",
        "mae",
        "rmse",
        "r2",
        "median_absolute_error",
        "configuration",
        "variant",
    }
    meta_df = _read_csv_safe(
        metadata_group_path,
        meta_required,
        "Metadata experiment CCU-group metrics",
        warnings,
    )
    if meta_df is not None:
        for row in meta_df.to_dict(orient="records"):
            config = _parse_text(row.get("configuration"))
            variant = _parse_text(row.get("variant"))
            if not (
                (config == "baseline" and variant == "baseline")
                or (config == "price_f2p" and variant == "baseline")
            ):
                continue
            model_name = _parse_text(row.get("model_name"))
            split = _parse_text(row.get("split"))
            group = _parse_text(row.get("ccu_group"))
            boundary = _parse_text(row.get("boundary"))
            row_count = _parse_int(row.get("row_count"))
            mae = _parse_float(row.get("mae"))
            rmse = _parse_float(row.get("rmse"))
            r2 = _parse_float(row.get("r2"))
            medae = _parse_float(row.get("median_absolute_error"))
            if (
                model_name is None
                or split is None
                or group is None
                or boundary is None
                or row_count is None
                or mae is None
                or rmse is None
                or r2 is None
                or medae is None
            ):
                continue
            cohort = (
                "Full validation split"
                if config == "baseline"
                else "Metadata-matched test subset"
            )
            rows.append(
                CcuGroupErrorRow(
                    experiment_source=f"Metadata Experiments ({config} baseline)",
                    model_name=model_name,
                    feature_configuration="core_prediction_seasonality",
                    target_transformation="log1p",
                    split=split,
                    cohort=cohort,
                    ccu_group=group,
                    boundary=boundary,
                    row_count=row_count,
                    mae=mae,
                    rmse=rmse,
                    r2=r2,
                    median_absolute_error=medae,
                )
            )

    feat_required = {
        "candidate_id",
        "model_name",
        "split",
        "ccu_group",
        "boundary",
        "row_count",
        "mae",
        "rmse",
        "r2",
        "median_absolute_error",
        "feature_configuration",
    }
    feat_df = _read_csv_safe(
        feature_group_path,
        feat_required,
        "Feature experiment CCU-group metrics",
        warnings,
    )
    if feat_df is not None:
        for row in feat_df.to_dict(orient="records"):
            candidate_id = _parse_text(row.get("candidate_id"))
            if candidate_id not in {
                "core_prediction_seasonality__extra_trees_moderate_direct",
                "persistence__core_prediction_seasonality",
            }:
                continue
            model_name = _parse_text(row.get("model_name"))
            feature_config = _parse_text(row.get("feature_configuration"))
            split = _parse_text(row.get("split"))
            group = _parse_text(row.get("ccu_group"))
            boundary = _parse_text(row.get("boundary"))
            row_count = _parse_int(row.get("row_count"))
            mae = _parse_float(row.get("mae"))
            rmse = _parse_float(row.get("rmse"))
            r2 = _parse_float(row.get("r2"))
            medae = _parse_float(row.get("median_absolute_error"))
            if (
                model_name is None
                or feature_config is None
                or split is None
                or group is None
                or boundary is None
                or row_count is None
                or mae is None
                or rmse is None
                or r2 is None
                or medae is None
            ):
                continue
            rows.append(
                CcuGroupErrorRow(
                    experiment_source="Feature Experiments (direct target)",
                    model_name=model_name,
                    feature_configuration=feature_config,
                    target_transformation=(
                        "persistence"
                        if model_name == "Persistence"
                        else "direct"
                    ),
                    split=split,
                    cohort="Full 6-month-eligible split",
                    ccu_group=group,
                    boundary=boundary,
                    row_count=row_count,
                    mae=mae,
                    rmse=rmse,
                    r2=r2,
                    median_absolute_error=medae,
                )
            )

    return tuple(rows)


@lru_cache(maxsize=4)
def _cached_prediction_comparison(
    path_str: str,
) -> Optional[PredictionComparisonSummary]:
    path = Path(path_str)
    if not path.is_file():
        return None

    try:
        frame = pd.read_csv(
            path,
            usecols=[
                "target_month",
                "actual_target",
                "predicted_target",
                "configuration",
                "variant",
            ],
            dtype={"target_month": "string", "configuration": "string", "variant": "string"},
        )
    except (
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ):
        return None

    if frame.empty:
        return None

    filtered = frame.loc[
        frame["configuration"].eq("price_f2p")
        & frame["variant"].eq("baseline")
    ].copy()
    if filtered.empty:
        return None

    filtered["actual"] = pd.to_numeric(filtered["actual_target"], errors="coerce")
    filtered["predicted"] = pd.to_numeric(
        filtered["predicted_target"], errors="coerce"
    )
    filtered["month"] = filtered["target_month"].astype("string").str.strip()
    valid = (
        filtered["month"].notna()
        & filtered["month"].ne("")
        & filtered["actual"].notna()
        & filtered["predicted"].notna()
        & np.isfinite(filtered["actual"])
        & np.isfinite(filtered["predicted"])
    )
    clean = filtered.loc[valid, ["month", "actual", "predicted"]].copy()
    if clean.empty:
        return None

    clean["residual"] = clean["predicted"] - clean["actual"]
    clean["abs_error"] = clean["residual"].abs()

    monthly_series: List[MonthlyActualVsPredictedPoint] = []
    for month, group in clean.groupby("month", sort=True):
        monthly_series.append(
            MonthlyActualVsPredictedPoint(
                month=str(month),
                observation_count=int(len(group)),
                mean_actual_ccu=float(group["actual"].mean()),
                mean_predicted_ccu=float(group["predicted"].mean()),
                median_actual_ccu=float(group["actual"].median()),
                median_predicted_ccu=float(group["predicted"].median()),
                mae=float(group["abs_error"].mean()),
                median_absolute_error=float(group["abs_error"].median()),
            )
        )

    band_specs = (
        ("Low (<= 3.93)", clean["actual"].le(3.93)),
        ("Medium (3.93 - 31.86)", clean["actual"].gt(3.93) & clean["actual"].le(31.86)),
        ("High (31.86 - 500)", clean["actual"].gt(31.86) & clean["actual"].le(500.0)),
        ("Very high (> 500)", clean["actual"].gt(500.0)),
    )
    ccu_bands: List[CcuBandActualVsPredicted] = []
    for label, mask in band_specs:
        subset = clean.loc[mask]
        if subset.empty:
            continue
        ccu_bands.append(
            CcuBandActualVsPredicted(
                band=label,
                observation_count=int(len(subset)),
                mean_actual_ccu=float(subset["actual"].mean()),
                mean_predicted_ccu=float(subset["predicted"].mean()),
                median_actual_ccu=float(subset["actual"].median()),
                median_predicted_ccu=float(subset["predicted"].median()),
                mae=float(subset["abs_error"].mean()),
                median_absolute_error=float(subset["abs_error"].median()),
            )
        )

    total = len(clean)
    bucket_specs = (
        ("|error| <= 1 CCU", clean["abs_error"].le(1.0)),
        ("1 < |error| <= 5 CCU", clean["abs_error"].gt(1.0) & clean["abs_error"].le(5.0)),
        ("5 < |error| <= 25 CCU", clean["abs_error"].gt(5.0) & clean["abs_error"].le(25.0)),
        ("25 < |error| <= 100 CCU", clean["abs_error"].gt(25.0) & clean["abs_error"].le(100.0)),
        ("|error| > 100 CCU", clean["abs_error"].gt(100.0)),
    )
    residual_buckets: List[ResidualBucket] = []
    for label, mask in bucket_specs:
        count = int(mask.sum())
        residual_buckets.append(
            ResidualBucket(
                bucket=label,
                observation_count=count,
                share_percent=float(100.0 * count / total) if total > 0 else 0.0,
            )
        )

    residuals = clean["residual"].to_numpy(dtype=float)
    abs_errors = clean["abs_error"].to_numpy(dtype=float)
    p10, p25, p50, p75, p90 = [
        float(val) for val in np.percentile(residuals, [10, 25, 50, 75, 90])
    ]

    return PredictionComparisonSummary(
        experiment_source="Metadata Experiments (price_f2p baseline)",
        model_name="Extra Trees",
        target_transformation="log1p",
        split="Test",
        cohort=f"Metadata-matched test subset ({total:,} rows)",
        total_observations=total,
        mean_residual=float(np.mean(residuals)),
        median_residual=p50,
        p10_residual=p10,
        p25_residual=p25,
        p75_residual=p75,
        p90_residual=p90,
        mae=float(np.mean(abs_errors)),
        median_absolute_error=float(np.median(abs_errors)),
        monthly_series=tuple(monthly_series),
        ccu_bands=tuple(ccu_bands),
        residual_buckets=tuple(residual_buckets),
    )


def clear_analysis_caches() -> None:
    """Clear cached aggregated analysis summaries."""
    _cached_prediction_comparison.cache_clear()


def get_analysis_summary(
    *,
    dataset_integrity_path: Optional[Union[str, Path]] = None,
    target_distribution_path: Optional[Union[str, Path]] = None,
    target_month_summary_path: Optional[Union[str, Path]] = None,
    ccu_group_summary_path: Optional[Union[str, Path]] = None,
    missingness_path: Optional[Union[str, Path]] = None,
    row_retention_path: Optional[Union[str, Path]] = None,
    feature_correlations_path: Optional[Union[str, Path]] = None,
    split_summary_path: Optional[Union[str, Path]] = None,
    training_validation_summary_path: Optional[Union[str, Path]] = None,
    dataset_validation_summary_path: Optional[Union[str, Path]] = None,
    metadata_model_comparison_path: Optional[Union[str, Path]] = None,
    metadata_ccu_group_metrics_path: Optional[Union[str, Path]] = None,
    metadata_test_predictions_path: Optional[Union[str, Path]] = None,
    feature_exp_metrics_path: Optional[Union[str, Path]] = None,
    feature_exp_ccu_group_metrics_path: Optional[Union[str, Path]] = None,
    feature_exp_importance_path: Optional[Union[str, Path]] = None,
) -> AnalysisResult:
    """Assemble precomputed EDA, integrity, seasonality, and evaluation summaries."""
    warnings: List[str] = []

    integrity_p = Path(dataset_integrity_path or DATASET_INTEGRITY_PATH)
    distribution_p = Path(target_distribution_path or TARGET_DISTRIBUTION_PATH)
    monthly_p = Path(target_month_summary_path or TARGET_MONTH_SUMMARY_PATH)
    ccu_group_p = Path(ccu_group_summary_path or CCU_GROUP_SUMMARY_PATH)
    missingness_p = Path(missingness_path or MISSINGNESS_BY_FEATURE_PATH)
    retention_p = Path(row_retention_path or ROW_RETENTION_PATH)
    correlations_p = Path(feature_correlations_path or FEATURE_CORRELATIONS_PATH)
    split_p = Path(split_summary_path or SPLIT_SUMMARY_PATH)
    train_val_p = Path(
        training_validation_summary_path or TRAINING_VALIDATION_SUMMARY_PATH
    )
    dataset_val_p = Path(
        dataset_validation_summary_path or DATASET_VALIDATION_SUMMARY_PATH
    )
    meta_comp_p = Path(
        metadata_model_comparison_path or METADATA_MODEL_COMPARISON_PATH
    )
    meta_group_p = Path(
        metadata_ccu_group_metrics_path or METADATA_CCU_GROUP_METRICS_PATH
    )
    meta_preds_p = Path(
        metadata_test_predictions_path or METADATA_TEST_PREDICTIONS_PATH
    )
    feat_metrics_p = Path(feature_exp_metrics_path or FEATURE_EXP_METRICS_PATH)
    feat_group_p = Path(
        feature_exp_ccu_group_metrics_path or FEATURE_EXP_CCU_GROUP_METRICS_PATH
    )
    feat_imp_p = Path(feature_exp_importance_path or FEATURE_EXP_IMPORTANCE_PATH)

    dataset_stats = _load_dataset_statistics(integrity_p, dataset_val_p, warnings)
    training_eligibility = _load_training_eligibility(train_val_p, warnings)
    ccu_distribution = _load_ccu_distribution(distribution_p, warnings)
    ccu_groups = _load_ccu_groups(ccu_group_p, warnings)
    missingness = _load_missingness(missingness_p, warnings)
    row_retention = _load_row_retention(retention_p, warnings)
    monthly_activity = _load_monthly_activity(monthly_p, warnings)
    calendar_seasonality = _compute_calendar_seasonality(monthly_activity)
    feature_correlations = _load_feature_correlations(correlations_p, warnings)
    chronological_splits = _load_chronological_splits(split_p, warnings)
    production_model = _load_production_model_metadata(warnings)
    experimental_evaluations = _load_experimental_evaluations(
        meta_comp_p, feat_metrics_p, warnings
    )
    feature_importance = _load_feature_importance(feat_imp_p, warnings)
    ccu_group_errors = _load_ccu_group_errors(
        meta_group_p, feat_group_p, warnings
    )

    prediction_comparison = _cached_prediction_comparison(
        str(meta_preds_p.resolve())
    )
    if prediction_comparison is None:
        warnings.append(
            "Test actual-versus-predicted summary is unavailable or could not be parsed."
        )

    return AnalysisResult(
        dataset_statistics=dataset_stats,
        training_eligibility=training_eligibility,
        ccu_distribution=ccu_distribution,
        ccu_groups=ccu_groups,
        missingness=missingness,
        row_retention=row_retention,
        monthly_activity=monthly_activity,
        calendar_seasonality=calendar_seasonality,
        feature_correlations=feature_correlations,
        chronological_splits=chronological_splits,
        production_model=production_model,
        experimental_evaluations=experimental_evaluations,
        feature_importance=feature_importance,
        ccu_group_errors=ccu_group_errors,
        prediction_comparison=prediction_comparison,
        warnings=tuple(warnings),
    )
