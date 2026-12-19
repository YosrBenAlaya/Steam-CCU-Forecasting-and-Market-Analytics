"""Exploratory analysis for next-calendar-month average CCU forecasting."""

from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_forecasting_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_eda"
TABLES_DIR_NAME = "tables"
FIGURES_DIR_NAME = "figures"
REPORT_FILENAME = "monthly_forecasting_eda_report.md"

TARGET_COLUMN = "target_avg_players"
KEY_COLUMNS = ("AppID", "input_month")
HISTORICAL_FEATURES = (
    "input_avg_players",
    "lag_1_avg_players",
    "change_1m",
    "pct_change_1m",
    "mean_avg_players_2m",
    "mean_avg_players_3m",
    "trend_avg_players_3m",
    "historical_max_peak_players",
    "game_age_months",
    "months_since_first_observed_ccu",
    "input_month_sin",
    "input_month_cos",
)
METADATA_FIELDS = (
    "release_year",
    "Genres",
    "Categories",
    "Price",
    "Windows",
    "Mac",
    "Linux",
    "Required age",
    "Supported languages",
    "Full audio languages",
    "Developer count",
    "Developers",
    "Publisher count",
    "Publishers",
)
OPTIONAL_FEATURES = HISTORICAL_FEATURES + METADATA_FIELDS
REQUIRED_COLUMNS = set(
    KEY_COLUMNS
    + ("target_month", TARGET_COLUMN, "metadata_match", "Release date",
       "first_observed_month")
    + HISTORICAL_FEATURES
)
SPLIT_ORDER = ("Training", "Validation", "Test", "Unassigned")
SPLIT_BOUNDS = {
    "Training": ("", "2023-09"),
    "Validation": ("2023-10", "2024-09"),
    "Test": ("2024-10", "2025-09"),
}
FIGURE_FILENAMES = (
    "target_raw_histogram.png",
    "target_raw_boxplot.png",
    "target_log1p_histogram.png",
    "historical_feature_distributions.png",
    "feature_missingness.png",
    "monthly_temporal_trends.png",
    "target_by_input_ccu_group_train_only.png",
    "age_and_observation_coverage.png",
    "metadata_match_coverage.png",
)


def _require_columns(data: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            "Monthly forecasting data is missing required columns: "
            + ", ".join(sorted(missing))
        )


def _parse_months(values: pd.Series) -> pd.Series:
    """Parse YYYY-MM labels without changing the source column."""
    month_text = values.astype("string").str.strip()
    parsed = pd.to_datetime(
        month_text + "-01",
        format="%Y-%m-%d",
        errors="coerce",
    )
    return parsed.dt.to_period("M")


def _split_labels(target_periods: pd.Series) -> pd.Series:
    labels = pd.Series("Unassigned", index=target_periods.index, dtype="string")
    train_end = pd.Period("2023-09", freq="M")
    validation_start = pd.Period("2023-10", freq="M")
    validation_end = pd.Period("2024-09", freq="M")
    test_start = pd.Period("2024-10", freq="M")
    test_end = pd.Period("2025-09", freq="M")

    labels.loc[target_periods.notna() & target_periods.le(train_end)] = "Training"
    labels.loc[
        target_periods.notna()
        & target_periods.ge(validation_start)
        & target_periods.le(validation_end)
    ] = "Validation"
    labels.loc[
        target_periods.notna()
        & target_periods.ge(test_start)
        & target_periods.le(test_end)
    ] = "Test"
    return labels


def _numeric_values(data: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(data[column], errors="coerce")
    return values.where(np.isfinite(values))


def _period_text(period: object) -> str:
    return "" if pd.isna(period) else str(period)


def _month_alignment(
    input_periods: pd.Series,
    target_periods: pd.Series,
) -> tuple:
    valid = input_periods.notna() & target_periods.notna()
    aligned = target_periods.eq(input_periods + 1).fillna(False)
    errors = valid & ~aligned
    return valid, errors


def _metric_rows(metrics: Dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"metric": name, "value": value} for name, value in metrics.items()]
    )


def _distribution_metrics(values: pd.Series) -> Dict[str, object]:
    finite_values = values.dropna()
    nonnegative_values = finite_values.loc[finite_values.ge(0)]
    log_values = np.log1p(nonnegative_values)

    metrics: Dict[str, object] = {
        "count": int(finite_values.count()),
        "missing_or_non_finite_count": int(values.isna().sum()),
        "zero_count": int(finite_values.eq(0).sum()),
        "zero_percent": (
            100 * finite_values.eq(0).mean() if len(finite_values) else np.nan
        ),
        "mean": finite_values.mean(),
        "median": finite_values.median(),
        "standard_deviation": finite_values.std(),
        "minimum": finite_values.min(),
        "maximum": finite_values.max(),
        "skewness": finite_values.skew(),
        "log1p_skewness_nonnegative_values": log_values.skew(),
        "log1p_count": int(nonnegative_values.count()),
    }
    for percentile in (25, 50, 75, 90, 95, 99):
        metrics[f"percentile_{percentile}"] = finite_values.quantile(
            percentile / 100
        )
    return metrics


def _describe_features(data: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for feature in HISTORICAL_FEATURES:
        values = _numeric_values(data, feature)
        count = int(values.count())
        row: Dict[str, object] = {
            "feature": feature,
            "count": count,
            "missing_or_non_finite_count": int(values.isna().sum()),
            "missing_percent": (
                100 * values.isna().mean() if len(values) else np.nan
            ),
            "mean": values.mean(),
            "standard_deviation": values.std(),
            "minimum": values.min(),
            "median": values.median(),
            "maximum": values.max(),
            "skewness": values.skew(),
        }
        for percentile in (25, 75, 90, 95, 99):
            row[f"percentile_{percentile}"] = values.quantile(percentile / 100)
        rows.append(row)
    return pd.DataFrame(rows)


def _feature_correlations(
    data: pd.DataFrame,
    split_labels: pd.Series,
) -> tuple:
    training = data.loc[split_labels.eq("Training")]
    target = _numeric_values(training, TARGET_COLUMN)
    rows: List[Dict[str, object]] = []
    feature_columns = []
    correlation_data = pd.DataFrame(index=training.index)

    for feature in HISTORICAL_FEATURES:
        values = _numeric_values(training, feature)
        correlation_data[feature] = values
        valid = values.notna() & target.notna()
        pair_count = int(valid.sum())
        rows.append({
            "feature": feature,
            "pair_count": pair_count,
            "pearson_with_target": (
                values.loc[valid].corr(target.loc[valid], method="pearson")
                if pair_count >= 2 else np.nan
            ),
            "spearman_with_target": (
                values.loc[valid].corr(target.loc[valid], method="spearman")
                if pair_count >= 2 else np.nan
            ),
            "analysis_split": "Training only",
        })
        feature_columns.append(feature)

    correlation_data[TARGET_COLUMN] = target
    matrix = correlation_data[feature_columns + [TARGET_COLUMN]].corr(
        method="spearman"
    )
    matrix.index.name = "feature"
    return pd.DataFrame(rows), matrix.reset_index()


def _split_summary(
    data: pd.DataFrame,
    split_labels: pd.Series,
    input_periods: pd.Series,
    target_periods: pd.Series,
    alignment_errors: pd.Series,
) -> pd.DataFrame:
    rows = []
    for split in SPLIT_ORDER:
        selected = split_labels.eq(split)
        rows.append({
            "split": split,
            "target_month_start": SPLIT_BOUNDS.get(split, ("", ""))[0],
            "target_month_end": SPLIT_BOUNDS.get(split, ("", ""))[1],
            "row_count": int(selected.sum()),
            "unique_games": int(data.loc[selected, "AppID"].nunique()),
            "minimum_input_month": _period_text(input_periods.loc[selected].min()),
            "maximum_input_month": _period_text(input_periods.loc[selected].max()),
            "minimum_target_month": _period_text(target_periods.loc[selected].min()),
            "maximum_target_month": _period_text(target_periods.loc[selected].max()),
            "alignment_error_rows": int(alignment_errors.loc[selected].sum()),
        })
    return pd.DataFrame(rows)


def _missingness_by_split(
    data: pd.DataFrame,
    split_labels: pd.Series,
) -> pd.DataFrame:
    rows = []
    for split in SPLIT_ORDER:
        selected = split_labels.eq(split)
        split_data = data.loc[selected]
        for feature in data.columns:
            missing_count = int(split_data[feature].isna().sum())
            rows.append({
                "split": split,
                "feature": feature,
                "row_count": len(split_data),
                "missing_count": missing_count,
                "missing_percent": (
                    100 * missing_count / len(split_data)
                    if len(split_data) else np.nan
                ),
            })
    return pd.DataFrame(rows)


def _monthly_summary(
    data: pd.DataFrame,
    period_labels: pd.Series,
    period_name: str,
    target_values: pd.Series,
    input_values: pd.Series,
) -> pd.DataFrame:
    frame = pd.DataFrame({
        "_period": period_labels,
        "_AppID": data["AppID"],
        "_target": target_values,
        "_input": input_values,
    })
    frame = frame.loc[frame["_period"].notna()]
    grouped = frame.groupby("_period", sort=True)
    summary = grouped.agg(
        pair_count=("_AppID", "size"),
        unique_games=("_AppID", "nunique"),
        target_average=("_target", "mean"),
        target_median=("_target", "median"),
        input_average_mean=("_input", "mean"),
        input_average_median=("_input", "median"),
    ).reset_index()
    summary[period_name] = summary["_period"].astype(str)
    return summary.drop(columns="_period")


def _input_ccu_groups(
    input_values: pd.Series,
    lower_cut: float,
    upper_cut: float,
) -> pd.Series:
    groups = pd.Series(pd.NA, index=input_values.index, dtype="string")
    valid = input_values.notna()
    groups.loc[valid & input_values.le(lower_cut)] = "Low"
    groups.loc[valid & input_values.gt(lower_cut) & input_values.le(upper_cut)] = "Medium"
    groups.loc[valid & input_values.gt(upper_cut)] = "High"
    return groups


def _input_ccu_group_summary(
    data: pd.DataFrame,
    split_labels: pd.Series,
) -> pd.DataFrame:
    training = data.loc[split_labels.eq("Training")]
    input_values = _numeric_values(training, "input_avg_players")
    target_values = _numeric_values(training, TARGET_COLUMN)
    valid_input = input_values.dropna()
    if valid_input.empty:
        lower_cut = np.nan
        upper_cut = np.nan
        groups = pd.Series(pd.NA, index=training.index, dtype="string")
    else:
        lower_cut = float(valid_input.quantile(1 / 3))
        upper_cut = float(valid_input.quantile(2 / 3))
        groups = _input_ccu_groups(input_values, lower_cut, upper_cut)

    descriptions = {
        "Low": f"input_avg_players <= {lower_cut}",
        "Medium": f"{lower_cut} < input_avg_players <= {upper_cut}",
        "High": f"input_avg_players > {upper_cut}",
    }
    rows = []
    for group in ("Low", "Medium", "High"):
        selected = groups.eq(group).fillna(False)
        group_input = input_values.loc[selected]
        group_target = target_values.loc[selected].dropna()
        rows.append({
            "input_ccu_group": group,
            "boundary": descriptions[group],
            "lower_tertile_cut": lower_cut,
            "upper_tertile_cut": upper_cut,
            "row_count": int(selected.sum()),
            "target_count": int(group_target.count()),
            "input_ccu_minimum": group_input.min(),
            "input_ccu_maximum": group_input.max(),
            "target_mean": group_target.mean(),
            "target_median": group_target.median(),
            "target_25th_percentile": group_target.quantile(0.25),
            "target_75th_percentile": group_target.quantile(0.75),
            "analysis_split": "Training only",
        })
    return pd.DataFrame(rows)


def _feature_availability(
    data: pd.DataFrame,
) -> tuple:
    rows = []
    for feature in OPTIONAL_FEATURES:
        if feature in data.columns:
            available_count = int(data[feature].notna().sum())
        else:
            available_count = 0
        missing_count = len(data) - available_count
        rows.append({
            "feature": feature,
            "available_rows": available_count,
            "available_percent": (
                100 * available_count / len(data) if len(data) else np.nan
            ),
            "missing_rows": missing_count,
            "missing_percent": (
                100 * missing_count / len(data) if len(data) else np.nan
            ),
        })

    historical_complete = data[list(HISTORICAL_FEATURES)].notna().all(axis=1)
    present_optional = [feature for feature in OPTIONAL_FEATURES if feature in data]
    all_candidate_complete = (
        data[present_optional].notna().all(axis=1)
        if present_optional else pd.Series(False, index=data.index)
    )
    scenarios = pd.DataFrame([
        {
            "scenario": "All dataset rows retained",
            "rows_available": len(data),
            "percent_of_dataset": 100.0 if len(data) else np.nan,
            "rows_not_available": 0,
        },
        {
            "scenario": "Complete across historical feature candidates",
            "rows_available": int(historical_complete.sum()),
            "percent_of_dataset": (
                100 * historical_complete.mean() if len(data) else np.nan
            ),
            "rows_not_available": int((~historical_complete).sum()),
        },
        {
            "scenario": "Complete across present historical and metadata candidates",
            "rows_available": int(all_candidate_complete.sum()),
            "percent_of_dataset": (
                100 * all_candidate_complete.mean() if len(data) else np.nan
            ),
            "rows_not_available": int((~all_candidate_complete).sum()),
        },
    ])
    return pd.DataFrame(rows), scenarios


def _metadata_match_summary(data: pd.DataFrame) -> pd.DataFrame:
    match_text = data["metadata_match"].astype("string").str.strip().str.lower()
    match_values = match_text.map({"true": True, "false": False})
    rows = []
    for label, value in (("Matched", True), ("Unmatched", False), ("Unknown", pd.NA)):
        selected = match_values.isna() if value is pd.NA else match_values.eq(value)
        rows.append({
            "metadata_status": label,
            "row_count": int(selected.sum()),
            "unique_games": int(data.loc[selected, "AppID"].nunique()),
            "row_percent": 100 * selected.mean() if len(data) else np.nan,
        })
    return pd.DataFrame(rows)


def _age_diagnostics(
    data: pd.DataFrame,
    input_periods: pd.Series,
) -> pd.DataFrame:
    rows = []
    for column, description in (
        ("game_age_months", "Listed-release-based game age"),
        ("months_since_first_observed_ccu", "Dataset coverage age, not actual game age"),
    ):
        values = _numeric_values(data, column)
        rows.append({
            "measure": column,
            "description": description,
            "missing_rows": int(values.isna().sum()),
            "negative_rows": int(values.lt(0).sum()),
            "minimum": values.min(),
            "median": values.median(),
            "maximum": values.max(),
        })

    first_observed = _parse_months(data["first_observed_month"])
    listed_release = pd.to_datetime(
        data["Release date"].astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    ).dt.to_period("M")
    rows.extend([
        {
            "measure": "first_observed_month",
            "description": "First valid Dataset 2 month; coverage start, not verified launch",
            "missing_rows": int(first_observed.isna().sum()),
            "negative_rows": np.nan,
            "minimum": _period_text(first_observed.min()),
            "median": "",
            "maximum": _period_text(first_observed.max()),
        },
        {
            "measure": "listed_release_month",
            "description": "Calendar month parsed from the original Dataset 1 Release date",
            "missing_rows": int(listed_release.isna().sum()),
            "negative_rows": np.nan,
            "minimum": _period_text(listed_release.min()),
            "median": "",
            "maximum": _period_text(listed_release.max()),
        },
        {
            "measure": "input_month",
            "description": "Forecast input month",
            "missing_rows": int(input_periods.isna().sum()),
            "negative_rows": np.nan,
            "minimum": _period_text(input_periods.min()),
            "median": "",
            "maximum": _period_text(input_periods.max()),
        },
    ])
    return pd.DataFrame(rows)


def build_eda_tables(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Build analysis tables without modifying or filtering the input data."""
    _require_columns(data)
    source = data.copy(deep=True)

    input_periods = _parse_months(source["input_month"])
    target_periods = _parse_months(source["target_month"])
    valid_alignment_rows, alignment_errors = _month_alignment(
        input_periods,
        target_periods,
    )
    split_labels = _split_labels(target_periods)
    target_values = _numeric_values(source, TARGET_COLUMN)
    input_values = _numeric_values(source, "input_avg_players")

    duplicate_rows = source.duplicated(list(KEY_COLUMNS), keep=False)
    duplicate_groups = source.loc[duplicate_rows, list(KEY_COLUMNS)].drop_duplicates()
    metadata_text = source["metadata_match"].astype("string").str.strip().str.lower()
    metadata_match = metadata_text.map({"true": True, "false": False})
    game_age = _numeric_values(source, "game_age_months")

    input_valid = input_periods.dropna()
    target_valid = target_periods.dropna()
    numeric_columns = source.select_dtypes(include=[np.number]).columns
    non_finite_cells = sum(
        int((~np.isfinite(pd.to_numeric(source[column], errors="coerce"))).sum())
        for column in numeric_columns
    )
    integrity = _metric_rows({
        "row_count": len(source),
        "column_count": source.shape[1],
        "unique_appids": int(source["AppID"].nunique()),
        "duplicate_appid_input_month_groups": len(duplicate_groups),
        "duplicate_appid_input_month_rows": int(duplicate_rows.sum()),
        "input_month_minimum": _period_text(input_valid.min()),
        "input_month_maximum": _period_text(input_valid.max()),
        "target_month_minimum": _period_text(target_valid.min()),
        "target_month_maximum": _period_text(target_valid.max()),
        "input_month_unparseable_rows": int(input_periods.isna().sum()),
        "target_month_unparseable_rows": int(target_periods.isna().sum()),
        "month_alignment_checked_rows": int(valid_alignment_rows.sum()),
        "month_alignment_error_rows": int(alignment_errors.sum()),
        "metadata_matched_rows": int(metadata_match.eq(True).sum()),
        "metadata_unmatched_rows": int(metadata_match.eq(False).sum()),
        "metadata_match_unknown_rows": int(metadata_match.isna().sum()),
        "genuine_zero_target_rows": int(target_values.eq(0).sum()),
        "negative_target_rows": int(target_values.lt(0).sum()),
        "missing_or_non_finite_target_rows": int(target_values.isna().sum()),
        "negative_game_age_rows": int(game_age.lt(0).sum()),
        "missing_or_non_finite_game_age_rows": int(game_age.isna().sum()),
        "non_finite_numeric_cells": non_finite_cells,
    })

    column_types = pd.DataFrame([
        {"column": column, "dtype": str(source[column].dtype)}
        for column in source.columns
    ])
    missingness = pd.DataFrame([
        {
            "feature": column,
            "missing_count": int(source[column].isna().sum()),
            "missing_percent": (
                100 * source[column].isna().mean() if len(source) else np.nan
            ),
            "dtype": str(source[column].dtype),
        }
        for column in source.columns
    ])
    target_distribution = _metric_rows(
        _distribution_metrics(target_values)
    )

    correlation_table, correlation_matrix = _feature_correlations(
        source,
        split_labels,
    )
    split_summary = _split_summary(
        source,
        split_labels,
        input_periods,
        target_periods,
        alignment_errors,
    )
    missingness_by_split = _missingness_by_split(source, split_labels)
    target_month_summary = _monthly_summary(
        source,
        target_periods,
        "target_month",
        target_values,
        input_values,
    )
    input_month_summary = _monthly_summary(
        source,
        input_periods,
        "input_month",
        target_values,
        input_values,
    )
    feature_availability, retention_scenarios = _feature_availability(source)

    return {
        "dataset_integrity": integrity,
        "column_types": column_types,
        "missingness_by_feature": missingness,
        "missingness_by_chronological_split": missingness_by_split,
        "target_distribution": target_distribution,
        "historical_feature_statistics": _describe_features(source),
        "feature_correlations_train_only": correlation_table,
        "spearman_matrix_train_only": correlation_matrix,
        "target_month_summary": target_month_summary,
        "input_month_summary": input_month_summary,
        "chronological_split_summary": split_summary,
        "input_ccu_group_summary_train_only": _input_ccu_group_summary(
            source,
            split_labels,
        ),
        "optional_feature_availability": feature_availability,
        "row_retention_scenarios": retention_scenarios,
        "metadata_match_summary": _metadata_match_summary(source),
        "age_diagnostics": _age_diagnostics(source, input_periods),
    }


def _markdown_table(data: pd.DataFrame, limit: Optional[int] = None) -> str:
    display = data.head(limit) if limit is not None else data
    columns = list(display.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in display.iterrows():
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.5g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _report_text(tables: Dict[str, pd.DataFrame]) -> str:
    integrity = tables["dataset_integrity"].set_index("metric")["value"]
    target = tables["target_distribution"].set_index("metric")["value"]
    correlations = tables["feature_correlations_train_only"].copy()
    correlations = correlations.sort_values(
        "spearman_with_target",
        key=lambda values: values.abs(),
        ascending=False,
        na_position="last",
    )
    missingness = tables["missingness_by_feature"].sort_values(
        "missing_percent",
        ascending=False,
    )

    return f"""# Monthly Next-Month Average CCU Forecasting: EDA

## Objective and method

Each row uses information through input month *t* to describe the average
concurrent players in exactly month *t+1*. Dataset 2 provides monthly CCU
observations; Dataset 1 provides supplementary, present-day metadata. This
analysis does not use patch notes, train a model, select features, interpolate
missing months, or remove valid extreme values.

## Measured observations

### Dataset structure and integrity

{_markdown_table(tables["dataset_integrity"])}

Every input/target month pair is checked for exact next-calendar-month
alignment. Duplicate keys are counted, not silently removed. Missing historical
values indicate unavailable observations, not zero CCU.

### Target distribution

The target statistics below describe all rows. Zero values and valid extremes
are retained. The log1p statistic is a diagnostic only; the stored target is
unchanged.

{_markdown_table(tables["target_distribution"])}

The raw histogram, raw boxplot, and log1p histogram are saved in `figures/`.

### Historical features and missing data

{_markdown_table(tables["historical_feature_statistics"])}

The following availability table describes how many rows have each candidate
feature. Retention scenarios are hypothetical complete-case counts only; this
EDA does not drop rows.

{_markdown_table(tables["row_retention_scenarios"])}

Most-missing columns:

{_markdown_table(missingness, limit=12)}

Missingness by chronological split is available in
`tables/missingness_by_chronological_split.csv`.

### Temporal coverage and chronological splits

{_markdown_table(tables["chronological_split_summary"])}

Target-month and input-month summaries report pair/game counts and target/input
CCU averages and medians. Monthly target summaries are descriptive, including
for validation and test periods; they are not used to rank features or make
modeling decisions.

### CCU behavior and correlations

Input-CCU group boundaries are the one-third and two-thirds quantiles of
training-period `input_avg_players`: Low is at or below the lower cut, Medium
is above the lower cut and at or below the upper cut, and High is above the
upper cut. Group comparisons and feature-target correlations use training rows
only.

{_markdown_table(tables["input_ccu_group_summary_train_only"])}

{_markdown_table(correlations, limit=12)}

Pearson and Spearman correlations are descriptive associations, not evidence of
causation. The current-input and historical-peak relationships are reported
separately; neither correlation is a feature-selection decision.

### Metadata and age diagnostics

{_markdown_table(tables["metadata_match_summary"])}

{_markdown_table(tables["age_diagnostics"])}

`game_age_months` is calculated from the original listed Dataset 1 release
month and the input month. Negative values are retained and flagged by
`input_before_release_month`; missing listed dates leave game age missing.
`first_observed_month` is a Dataset 2 coverage start, not a verified launch
date. `months_since_first_observed_ccu` measures time since that coverage
start and must not be interpreted as actual game age.

## Interpretation and limitations

- A right-skewed target can make the raw histogram and mean sensitive to a
  small number of very large games. The log1p view helps visualize the body of
  the distribution but does not replace or alter the target.
- Missing lags and rolling features reflect unavailable consecutive
  observations; they are not zeroes. No row removal or imputation is performed.
- Current Dataset 1 metadata is not a historical snapshot, so its availability
  at each input month is uncertain.
- Repeated monthly rows from the same game are dependent observations. The
  proposed time split is verified without randomly splitting rows.
- Test-period targets are used only in descriptive target/time coverage tables.
  Feature correlations and input-CCU group comparisons use the training
  period only. No feature selection or modeling decision is made here.

## Figures

- [Raw target histogram](figures/target_raw_histogram.png)
- [Raw target boxplot](figures/target_raw_boxplot.png)
- [log1p target histogram](figures/target_log1p_histogram.png)
- [Historical feature distributions](figures/historical_feature_distributions.png)
- [Feature missingness](figures/feature_missingness.png)
- [Monthly temporal trends](figures/monthly_temporal_trends.png)
- [Training-only target by input-CCU group](figures/target_by_input_ccu_group_train_only.png)
- [Game age and observation coverage](figures/age_and_observation_coverage.png)
- [Metadata match coverage](figures/metadata_match_coverage.png)
"""


def _save_figures(
    data: pd.DataFrame,
    tables: Dict[str, pd.DataFrame],
    figures_dir: Path,
) -> None:
    target = _numeric_values(data, TARGET_COLUMN)
    target_valid = target.dropna()

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(target_valid, bins=100, color="#4472C4")
    axis.set(title="Next-month average CCU: raw values", xlabel="Average CCU", ylabel="Rows")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[0], dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 3))
    axis.boxplot(target_valid, vert=False, showfliers=True)
    axis.set(title="Next-month average CCU: raw boxplot", xlabel="Average CCU")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[1], dpi=150)
    plt.close(figure)

    nonnegative_target = target_valid.loc[target_valid.ge(0)]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(np.log1p(nonnegative_target), bins=100, color="#70AD47")
    axis.set(
        title="Diagnostic distribution of log1p(next-month average CCU)",
        xlabel="log1p(Average CCU)",
        ylabel="Rows",
    )
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[2], dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(3, 4, figsize=(16, 10))
    for axis, feature in zip(axes.flat, HISTORICAL_FEATURES):
        values = _numeric_values(data, feature).dropna()
        if values.empty:
            axis.text(0.5, 0.5, "No finite values", ha="center", va="center")
        else:
            axis.hist(values, bins=40, color="#5B9BD5")
        axis.set_title(feature)
        axis.set_ylabel("Rows")
    figure.suptitle("Historical and age feature distributions")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[3], dpi=150)
    plt.close(figure)

    missingness = tables["missingness_by_feature"].sort_values(
        "missing_percent",
        ascending=True,
    )
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(missingness["feature"], missingness["missing_percent"], color="#ED7D31")
    axis.set(title="Missing values by column", xlabel="Missing rows (%)", ylabel="Column")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[4], dpi=150)
    plt.close(figure)

    target_months = tables["target_month_summary"]
    input_months = tables["input_month_summary"]
    figure, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=False)
    if not target_months.empty:
        axes[0].plot(
            target_months["target_month"],
            np.log1p(target_months["target_average"].clip(lower=0)),
            label="Mean",
        )
        axes[0].plot(
            target_months["target_month"],
            np.log1p(target_months["target_median"].clip(lower=0)),
            label="Median",
        )
        axes[0].set_title("Target CCU by target month (log1p display)")
        axes[0].set_ylabel("log1p(CCU)")
        axes[0].legend()
        axes[0].tick_params(axis="x", rotation=45)
    if not input_months.empty:
        axes[1].plot(
            input_months["input_month"],
            np.log1p(input_months["input_average_mean"].clip(lower=0)),
            label="Mean input CCU",
        )
        axes[1].plot(
            input_months["input_month"],
            np.log1p(input_months["input_average_median"].clip(lower=0)),
            label="Median input CCU",
        )
        axes[1].set_title("Input-month CCU over time (log1p display)")
        axes[1].set_ylabel("log1p(CCU)")
        axes[1].legend()
        axes[1].tick_params(axis="x", rotation=45)
    if not target_months.empty:
        axes[2].plot(
            target_months["target_month"],
            target_months["pair_count"],
            label="Pairs",
        )
        axes[2].plot(
            target_months["target_month"],
            target_months["unique_games"],
            label="Games",
        )
        axes[2].set_title("Monthly observation coverage")
        axes[2].set_ylabel("Count")
        axes[2].set_xlabel("Month")
        axes[2].legend()
        axes[2].tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[5], dpi=150)
    plt.close(figure)

    split_labels = _split_labels(_parse_months(data["target_month"]))
    training = data.loc[split_labels.eq("Training")]
    training_input = _numeric_values(training, "input_avg_players")
    training_target = _numeric_values(training, TARGET_COLUMN)
    valid_input = training_input.dropna()
    figure, axis = plt.subplots(figsize=(8, 5))
    if not valid_input.empty:
        lower_cut = valid_input.quantile(1 / 3)
        upper_cut = valid_input.quantile(2 / 3)
        groups = _input_ccu_groups(training_input, lower_cut, upper_cut)
        box_values = [
            training_target.loc[groups.eq(group).fillna(False)].dropna()
            for group in ("Low", "Medium", "High")
        ]
        nonempty = [
            (group, values)
            for group, values in zip(("Low", "Medium", "High"), box_values)
            if not values.empty
        ]
        if nonempty:
            axis.boxplot(
                [values for _, values in nonempty],
                labels=[group for group, _ in nonempty],
                showfliers=True,
            )
    axis.set(
        title="Target CCU by training-period input-CCU tertile",
        xlabel="Input-month CCU group",
        ylabel="Target average CCU",
    )
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[6], dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, column, title in (
        (axes[0], "game_age_months", "Age from listed release month"),
        (
            axes[1],
            "months_since_first_observed_ccu",
            "Coverage months since first observed CCU",
        ),
    ):
        values = _numeric_values(data, column).dropna()
        if not values.empty:
            axis.hist(values, bins=50, color="#A5A5A5")
        axis.set(title=title, xlabel="Months", ylabel="Rows")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[7], dpi=150)
    plt.close(figure)

    metadata = tables["metadata_match_summary"]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(
        metadata["metadata_status"],
        metadata["row_count"],
        color=["#70AD47", "#ED7D31", "#A5A5A5"],
    )
    axis.set(title="Dataset 1 metadata match coverage", xlabel="Status", ylabel="Rows")
    figure.tight_layout()
    figure.savefig(figures_dir / FIGURE_FILENAMES[8], dpi=150)
    plt.close(figure)


def run_monthly_forecasting_eda(
    dataset_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """Analyze the saved dataset and write separate report, tables, and figures."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    destination = Path(output_dir) if output_dir else OUTPUT_DIR
    data = pd.read_csv(source_path)
    tables = build_eda_tables(data)

    tables_dir = destination / TABLES_DIR_NAME
    figures_dir = destination / FIGURES_DIR_NAME
    output_paths = [
        destination / REPORT_FILENAME,
        *[tables_dir / f"{name}.csv" for name in tables],
        *[figures_dir / filename for filename in FIGURE_FILENAMES],
    ]
    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing EDA outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    _save_figures(data, tables, figures_dir)
    (destination / REPORT_FILENAME).write_text(
        _report_text(tables),
        encoding="utf-8",
    )
    return tables


def main() -> None:
    tables = run_monthly_forecasting_eda()
    print(f"EDA tables written: {len(tables)}")
    print(f"EDA report: {OUTPUT_DIR / REPORT_FILENAME}")
    print(f"EDA tables: {OUTPUT_DIR / TABLES_DIR_NAME}")
    print(f"EDA figures: {OUTPUT_DIR / FIGURES_DIR_NAME}")


if __name__ == "__main__":
    main()
