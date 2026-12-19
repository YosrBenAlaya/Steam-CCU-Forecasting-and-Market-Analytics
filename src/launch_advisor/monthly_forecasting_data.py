"""Build consecutive-month CCU forecasting rows and their historical features."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.launch_advisor.data_preparation import (
    GAMES_PATH,
    MONTHLY_PATH,
    PROCESSED_PATH,
    load_games,
    load_monthly_players,
)


OUTPUT_FILES = (
    "monthly_forecasting_dataset.csv",
    "monthly_forecasting_validation_summary.csv",
    "monthly_forecasting_validation_issues.csv",
)

REQUIRED_GAME_COLUMNS = {"AppID", "Name", "Release date"}
REQUIRED_MONTHLY_COLUMNS = {
    "steam_appid",
    "month",
    "avg_players",
    "peak_players",
}
METADATA_COLUMNS = (
    "Release date",
    "Genres",
    "Categories",
    "Price",
    "Windows",
    "Mac",
    "Linux",
    "Required age",
    "Supported languages",
    "Full audio languages",
    "Developers",
    "Publishers",
)
DATASET_COLUMNS = (
    "AppID",
    "Name",
    "input_month",
    "target_month",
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
    "release_year",
    "input_month_sin",
    "input_month_cos",
    "input_before_release_month",
    "metadata_match",
    "Release date",
    "first_observed_month",
    "Genres",
    "Categories",
    "Price",
    "Windows",
    "Mac",
    "Linux",
    "Required age",
    "Supported languages",
    "Full audio languages",
    "Developers",
    "Developer count",
    "Publishers",
    "Publisher count",
    "target_avg_players",
)


@dataclass
class MonthlyForecastingDataResult:
    """The constructed rows and their validation summary and issues."""

    dataset: pd.DataFrame
    validation_summary: pd.DataFrame
    validation_issues: pd.DataFrame


def _numeric_app_ids(values: pd.Series) -> tuple:
    """Return integer AppIDs and a mask identifying valid numeric IDs."""
    numbers = pd.to_numeric(values, errors="coerce")
    valid = numbers.notna() & np.isfinite(numbers) & numbers.mod(1).eq(0)
    app_ids = pd.Series(pd.NA, index=values.index, dtype="Int64")
    app_ids.loc[valid] = numbers.loc[valid].astype("int64")
    return app_ids, valid


def _parse_months(values: pd.Series) -> pd.Series:
    """Parse Dataset 2 labels such as ``Jan-24`` into calendar months."""
    parsed = pd.to_datetime(
        values.astype("string").str.strip(),
        format="%b-%y",
        errors="coerce",
    )
    return parsed.dt.to_period("M")


def _parse_release_dates(values: pd.Series) -> pd.Series:
    """Parse Dataset 1 release dates using its original date format."""
    return pd.to_datetime(
        values.astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    )


def _calendar_month_age(
    input_month: pd.Series,
    release_month: pd.Series,
) -> pd.Series:
    """Return a calendar-month difference, preserving missing dates."""
    age = (
        (input_month.dt.year - release_month.dt.year) * 12
        + input_month.dt.month
        - release_month.dt.month
    )
    return age.where(input_month.notna() & release_month.notna()).astype("Int64")


def _valid_nonnegative_numbers(values: pd.Series) -> tuple:
    """Return parsed values and a mask for finite, nonnegative numbers."""
    numbers = pd.to_numeric(values, errors="coerce")
    valid = numbers.notna() & np.isfinite(numbers) & numbers.ge(0)
    return numbers.where(valid), valid


def _count_entities(value: object) -> object:
    """Count comma-separated developer or publisher names without imputing."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    if text == "[]":
        return 0
    return sum(bool(item.strip()) for item in text.split(","))


def _issue(
    issues: List[Dict[str, object]],
    source: str,
    row_index: object,
    app_id: object,
    month: object,
    issue_name: str,
    details: str,
) -> None:
    """Append one concise validation or data-coverage issue."""
    issues.append({
        "source": source,
        "row_index": row_index,
        "AppID": app_id,
        "month": str(month) if month is not None and not pd.isna(month) else None,
        "issue": issue_name,
        "details": details,
    })


def _summary_row(
    rows: List[Dict[str, object]],
    check: str,
    value: object,
    details: str = "",
) -> None:
    rows.append({"check": check, "value": value, "details": details})


def _add_monthly_features(monthly: pd.DataFrame) -> pd.DataFrame:
    """Calculate features from each unique observation and its past only.

    The three-month trend is the least-squares slope per calendar month for
    three equally spaced observations; with three points this is
    ``(last_average - first_average) / 2``.
    """
    result = monthly.sort_values(
        ["_appid", "_period"],
        kind="mergesort",
    ).copy()
    grouped = result.groupby("_appid", sort=False)

    previous_period = grouped["_period"].shift(1)
    previous_average = grouped["_avg"].shift(1)
    previous_two_periods = grouped["_period"].shift(2)
    previous_two_averages = grouped["_avg"].shift(2)

    previous_is_consecutive = previous_period.eq(result["_period"] - 1)
    two_back_is_consecutive = (
        previous_is_consecutive
        & previous_two_periods.eq(result["_period"] - 2)
    )

    result["_lag_1"] = previous_average.where(previous_is_consecutive)
    result["_change_1m"] = result["_avg"] - result["_lag_1"]
    result["_pct_change_1m"] = (
        result["_change_1m"] / result["_lag_1"]
    ).where(result["_lag_1"].ne(0))
    result["_mean_2m"] = (
        (result["_avg"] + result["_lag_1"]) / 2
    ).where(result["_lag_1"].notna())
    result["_mean_3m"] = (
        (result["_avg"] + result["_lag_1"] + previous_two_averages) / 3
    ).where(two_back_is_consecutive)
    result["_trend_3m"] = (
        (result["_avg"] - previous_two_averages) / 2
    ).where(two_back_is_consecutive)

    cumulative_peak = grouped["_peak"].cummax()
    result["_historical_max_peak"] = (
        cumulative_peak.groupby(result["_appid"], sort=False).ffill()
    )
    return result


def _prepare_metadata(
    game_metadata: pd.DataFrame,
    issues: List[Dict[str, object]],
) -> pd.DataFrame:
    """Normalize Dataset 1 IDs and retain one row per unambiguous AppID."""
    missing_columns = REQUIRED_GAME_COLUMNS - set(game_metadata.columns)
    if missing_columns:
        raise ValueError(
            "Game metadata is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    metadata = game_metadata.copy().reset_index(drop=True)
    metadata["_metadata_row"] = metadata.index
    metadata["_appid"], valid_appid = _numeric_app_ids(metadata["AppID"])
    for _, row in metadata.loc[~valid_appid].iterrows():
        _issue(
            issues,
            "metadata",
            int(row["_metadata_row"]),
            row["AppID"],
            None,
            "invalid_metadata_appid",
            "Dataset 1 AppID must be a finite numeric integer.",
        )

    valid_metadata = metadata.loc[valid_appid].copy()
    duplicate_mask = valid_metadata["_appid"].duplicated(keep=False)
    duplicate_rows = valid_metadata.loc[duplicate_mask]
    for _, row in duplicate_rows.iterrows():
        _issue(
            issues,
            "metadata",
            int(row["_metadata_row"]),
            row["AppID"],
            None,
            "duplicate_metadata_appid",
            "The AppID appears more than once in Dataset 1; its metadata is not joined.",
        )

    valid_metadata = valid_metadata.loc[~duplicate_mask].copy()
    selected_columns = ["_appid", "Name"]
    for column in METADATA_COLUMNS:
        if column in valid_metadata.columns:
            selected_columns.append(column)
        else:
            valid_metadata[column] = pd.NA
            selected_columns.append(column)

    valid_metadata = valid_metadata[selected_columns].rename(
        columns={"Name": "_metadata_name"}
    )
    valid_metadata["_release_date_parsed"] = _parse_release_dates(
        valid_metadata["Release date"]
    )
    valid_metadata["_release_period"] = (
        valid_metadata["_release_date_parsed"].dt.to_period("M")
    )
    valid_metadata["_release_year"] = (
        valid_metadata["_release_date_parsed"].dt.year.astype("Int64")
    )
    return valid_metadata


def build_monthly_forecasting_dataset(
    monthly_observations: pd.DataFrame,
    game_metadata: pd.DataFrame,
) -> MonthlyForecastingDataResult:
    """Build exact next-calendar-month targets and past-only CCU features.

    Invalid observations and ambiguous duplicate keys are reported and are not
    used to construct pairs. A missing month is never skipped or filled.
    """
    missing_monthly = REQUIRED_MONTHLY_COLUMNS - set(monthly_observations.columns)
    if missing_monthly:
        raise ValueError(
            "Monthly data is missing required columns: "
            + ", ".join(sorted(missing_monthly))
        )

    issues: List[Dict[str, object]] = []
    summary: List[Dict[str, object]] = []

    monthly = monthly_observations.copy().reset_index(drop=True)
    monthly["_source_row"] = monthly.index
    monthly["_appid"], valid_appid = _numeric_app_ids(monthly["steam_appid"])
    for _, row in monthly.loc[~valid_appid].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            row["steam_appid"],
            None,
            "invalid_appid",
            "Monthly AppID must be a finite numeric integer.",
        )

    monthly["_period"] = _parse_months(monthly["month"])
    valid_month = monthly["_period"].notna()
    for _, row in monthly.loc[valid_appid & ~valid_month].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "invalid_month",
            f"Month is not in '%b-%y' format: {row['month']!r}.",
        )

    monthly["_avg"], valid_average = _valid_nonnegative_numbers(
        monthly["avg_players"]
    )
    missing_average = monthly["avg_players"].isna()
    for _, row in monthly.loc[valid_appid & valid_month & missing_average].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "missing_avg_players",
            "avg_players is missing; the observation cannot be an input or target.",
        )
    invalid_average = (
        monthly["avg_players"].notna() & ~valid_average
    )
    for _, row in monthly.loc[valid_appid & valid_month & invalid_average].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "invalid_avg_players",
            "avg_players must be finite and nonnegative.",
        )

    monthly["_peak"], valid_peak = _valid_nonnegative_numbers(
        monthly["peak_players"]
    )
    invalid_peak = monthly["peak_players"].notna() & ~valid_peak
    for _, row in monthly.loc[valid_appid & valid_month & invalid_peak].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "invalid_peak_players",
            "peak_players must be finite and nonnegative; the average-CCU pair is retained.",
        )
    for _, row in monthly.loc[
        valid_appid & valid_month & monthly["peak_players"].isna()
    ].iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "missing_peak_players",
            "peak_players is missing; the average-CCU pair is retained.",
        )

    valid_keys = monthly.loc[valid_appid & valid_month].copy()
    duplicate_mask = valid_keys.duplicated(
        ["_appid", "_period"],
        keep=False,
    )
    duplicate_rows = valid_keys.loc[duplicate_mask]
    duplicate_groups = int(
        duplicate_rows.drop_duplicates(["_appid", "_period"]).shape[0]
    )
    duplicate_keys = set(
        zip(
            duplicate_rows["_appid"].astype("int64"),
            duplicate_rows["_period"],
        )
    )
    for _, row in duplicate_rows.iterrows():
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "duplicate_appid_month",
            "All rows for this ambiguous AppID/month key are excluded from pairing.",
        )

    unique_monthly = valid_keys.loc[~duplicate_mask].copy()
    unique_monthly = unique_monthly.sort_values(
        ["_appid", "_period"],
        kind="mergesort",
    )
    unique_monthly = _add_monthly_features(unique_monthly)

    valid_inputs = unique_monthly.loc[unique_monthly["_avg"].notna()].copy()
    first_observed_by_app = valid_inputs.groupby("_appid")["_period"].min()
    valid_key_set = set(zip(valid_keys["_appid"], valid_keys["_period"]))
    last_period_by_app = unique_monthly.groupby("_appid")["_period"].max().to_dict()

    internal_gap_inputs = 0
    terminal_inputs = 0
    ambiguous_target_inputs = 0
    invalid_target_inputs = 0
    for _, row in valid_inputs.iterrows():
        target_period = row["_period"] + 1
        app_id = int(row["_appid"])
        if (app_id, target_period) in duplicate_keys:
            ambiguous_target_inputs += 1
            _issue(
                issues,
                "monthly",
                int(row["_source_row"]),
                app_id,
                row["_period"],
                "duplicate_target_month",
                "The immediately following month has duplicate observations; no target is selected.",
            )
        elif (app_id, target_period) not in valid_key_set:
            if row["_period"] < last_period_by_app[app_id]:
                internal_gap_inputs += 1
                issue_name = "missing_internal_next_month"
                details = (
                    "The immediate next month is absent although a later observation exists."
                )
            else:
                terminal_inputs += 1
                issue_name = "no_next_observation_for_game"
                details = "This is the game's final observed month."
            _issue(
                issues,
                "monthly",
                int(row["_source_row"]),
                app_id,
                row["_period"],
                issue_name,
                details,
            )

    target_lookup = unique_monthly[
        ["_appid", "_period", "_avg"]
    ].rename(columns={
        "_period": "_target_period",
        "_avg": "target_avg_players",
    })
    inputs = valid_inputs.copy()
    inputs["_target_period"] = inputs["_period"] + 1
    paired = inputs.merge(
        target_lookup,
        on=["_appid", "_target_period"],
        how="left",
        validate="one_to_one",
        indicator="_target_join",
    )

    invalid_target_mask = (
        paired["_target_join"].eq("both")
        & paired["target_avg_players"].isna()
    )
    for _, row in paired.loc[invalid_target_mask].iterrows():
        invalid_target_inputs += 1
        _issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["_target_period"],
            "invalid_target_avg_players",
            "The immediate next month exists, but its avg_players value is invalid.",
        )

    paired = paired.loc[
        paired["_target_join"].eq("both")
        & paired["target_avg_players"].notna()
    ].copy()

    metadata = _prepare_metadata(game_metadata, issues)
    paired = paired.merge(
        metadata,
        on="_appid",
        how="left",
        validate="many_to_one",
        indicator="_metadata_join",
    )
    paired["metadata_match"] = paired["_metadata_join"].eq("both")

    invalid_joined_release = (
        paired["metadata_match"]
        & paired["Release date"].notna()
        & paired["_release_date_parsed"].isna()
    )
    invalid_release_ids = paired.loc[invalid_joined_release, "_appid"].drop_duplicates()
    for app_id in invalid_release_ids:
        release_text = paired.loc[
            paired["_appid"].eq(app_id), "Release date"
        ].iloc[0]
        _issue(
            issues,
            "metadata",
            None,
            int(app_id),
            None,
            "invalid_release_date",
            f"Release date is not in '%b %d, %Y' format: {release_text!r}.",
        )

    dataset2_names = (
        paired["name"]
        if "name" in paired.columns
        else pd.Series(pd.NA, index=paired.index, dtype="object")
    )
    paired["Name"] = paired["_metadata_name"].where(
        paired["_metadata_name"].notna(),
        dataset2_names,
    )

    paired["_first_observed_period"] = paired["_appid"].map(first_observed_by_app)
    paired["game_age_months"] = _calendar_month_age(
        paired["_period"],
        paired["_release_period"],
    )
    paired["months_since_first_observed_ccu"] = _calendar_month_age(
        paired["_period"],
        paired["_first_observed_period"],
    )

    paired["Developer count"] = paired["Developers"].map(_count_entities).astype("Int64")
    paired["Publisher count"] = paired["Publishers"].map(_count_entities).astype("Int64")

    paired["release_year"] = paired["_release_year"].astype("Int64")
    paired["input_before_release_month"] = pd.Series(
        pd.NA,
        index=paired.index,
        dtype="boolean",
    )
    release_known = paired["_release_period"].notna()
    paired.loc[release_known, "input_before_release_month"] = paired.loc[
        release_known, "_period"
    ].lt(paired.loc[release_known, "_release_period"])

    month_angle = 2 * np.pi * (paired["_period"].dt.month - 1) / 12
    paired["input_month_sin"] = np.sin(month_angle)
    paired["input_month_cos"] = np.cos(month_angle)

    paired["AppID"] = paired["_appid"].astype("int64")
    paired["input_month"] = paired["_period"].astype(str)
    paired["target_month"] = paired["_target_period"].astype(str)
    paired["first_observed_month"] = paired[
        "_first_observed_period"
    ].astype("string")
    paired["input_avg_players"] = paired["_avg"]
    paired["lag_1_avg_players"] = paired["_lag_1"]
    paired["change_1m"] = paired["_change_1m"]
    paired["pct_change_1m"] = paired["_pct_change_1m"]
    paired["mean_avg_players_2m"] = paired["_mean_2m"]
    paired["mean_avg_players_3m"] = paired["_mean_3m"]
    paired["trend_avg_players_3m"] = paired["_trend_3m"]
    paired["historical_max_peak_players"] = paired["_historical_max_peak"]

    dataset = paired.loc[:, list(DATASET_COLUMNS)].sort_values(
        ["AppID", "input_month"],
        kind="mergesort",
    ).reset_index(drop=True)

    monthly_ids = set(monthly.loc[valid_appid, "_appid"].astype("int64"))
    metadata_ids = set(metadata["_appid"].astype("int64"))
    matched_ids = monthly_ids.intersection(metadata_ids)
    unmatched_ids = monthly_ids - metadata_ids
    unmatched_pair_count = int((~dataset["metadata_match"]).sum())
    before_release_pairs = int(dataset["input_before_release_month"].fillna(False).sum())
    for _, row in paired.loc[
        paired["input_before_release_month"].fillna(False)
    ].iterrows():
        _issue(
            issues,
            "metadata",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["_period"],
            "input_before_release_month",
            "The input month precedes Dataset 1's listed release month; the row is retained.",
        )

    _summary_row(summary, "monthly_observation_rows", len(monthly_observations))
    _summary_row(summary, "unique_monthly_appids", len(monthly_ids))
    _summary_row(summary, "invalid_monthly_appid_rows", int((~valid_appid).sum()))
    _summary_row(summary, "invalid_month_rows", int((valid_appid & ~valid_month).sum()))
    _summary_row(summary, "missing_or_invalid_avg_players_rows", int((valid_appid & valid_month & ~valid_average).sum()))
    _summary_row(summary, "missing_or_invalid_peak_players_rows", int((valid_appid & valid_month & ~valid_peak).sum()))
    _summary_row(summary, "duplicate_appid_month_groups", duplicate_groups)
    _summary_row(summary, "duplicate_monthly_rows", len(duplicate_rows))
    _summary_row(summary, "consecutive_input_target_pairs", len(dataset))
    _summary_row(summary, "internal_missing_next_month_inputs", internal_gap_inputs)
    _summary_row(summary, "final_observations_without_next_observation", terminal_inputs)
    _summary_row(summary, "ambiguous_duplicate_target_inputs", ambiguous_target_inputs)
    _summary_row(summary, "invalid_target_value_inputs", invalid_target_inputs)
    _summary_row(summary, "genuine_zero_target_count", int(dataset["target_avg_players"].eq(0).sum()))
    _summary_row(summary, "dataset1_unique_appids", len(metadata_ids))
    _summary_row(summary, "monthly_appids_matching_dataset1", len(matched_ids))
    _summary_row(summary, "monthly_appids_without_dataset1_match", len(unmatched_ids))
    _summary_row(summary, "pairs_with_metadata_match", int(dataset["metadata_match"].sum()))
    _summary_row(summary, "pairs_without_metadata_match", unmatched_pair_count)
    _summary_row(summary, "input_before_release_month_pairs", before_release_pairs)
    _summary_row(
        summary,
        "rows_with_missing_game_age_months",
        int(dataset["game_age_months"].isna().sum()),
    )
    _summary_row(
        summary,
        "rows_with_negative_game_age_months",
        int(dataset["game_age_months"].lt(0).sum()),
    )
    _summary_row(
        summary,
        "rows_with_missing_months_since_first_observed_ccu",
        int(dataset["months_since_first_observed_ccu"].isna().sum()),
    )

    for app_id in sorted(unmatched_ids):
        _issue(
            issues,
            "integration",
            None,
            app_id,
            None,
            "metadata_not_found",
            "Dataset 2 observations are retained without a Dataset 1 metadata match.",
        )

    validation_issues = pd.DataFrame(
        issues,
        columns=["source", "row_index", "AppID", "month", "issue", "details"],
    )
    validation_summary = pd.DataFrame(
        summary,
        columns=["check", "value", "details"],
    )
    return MonthlyForecastingDataResult(
        dataset=dataset,
        validation_summary=validation_summary,
        validation_issues=validation_issues,
    )


def run_monthly_forecasting_data(
    games_path: Optional[Union[str, Path]] = None,
    monthly_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> MonthlyForecastingDataResult:
    """Load both datasets, build monthly examples, and save new outputs."""
    games = load_games(games_path or GAMES_PATH)
    monthly = load_monthly_players(monthly_path or MONTHLY_PATH)
    result = build_monthly_forecasting_dataset(monthly, games)

    destination = Path(output_dir) if output_dir is not None else PROCESSED_PATH
    destination.mkdir(parents=True, exist_ok=True)
    result.dataset.to_csv(
        destination / OUTPUT_FILES[0],
        index=False,
    )
    result.validation_summary.to_csv(
        destination / OUTPUT_FILES[1],
        index=False,
    )
    result.validation_issues.to_csv(
        destination / OUTPUT_FILES[2],
        index=False,
    )
    return result


def main() -> None:
    """Run from the project root using ``python -m src.launch_advisor.monthly_forecasting_data``."""
    result = run_monthly_forecasting_data()
    print(f"Monthly forecasting rows saved: {len(result.dataset):,}")
    print(result.validation_summary.to_string(index=False))
    print(f"Validation issue rows saved: {len(result.validation_issues):,}")


if __name__ == "__main__":
    main()
