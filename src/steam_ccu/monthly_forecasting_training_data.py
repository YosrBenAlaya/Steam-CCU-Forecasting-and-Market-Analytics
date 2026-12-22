"""Build versioned historical data for client-compatible monthly forecasting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

# Reuse raw parsing helpers from the earlier data script to keep validation consistent.
from src.steam_ccu import monthly_forecasting_data as legacy_data
from src.steam_ccu.data_preparation import (
    GAMES_PATH,
    MONTHLY_PATH,
    PROCESSED_PATH,
    load_games,
    load_monthly_players,
)
from src.steam_ccu.monthly_forecasting_features import (
    FEATURE_CONFIGURATIONS as SHARED_FEATURE_CONFIGURATIONS,
    build_monthly_feature_history,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROCESSED_PATH / "monthly_forecasting_training_v1.csv"
REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "monthly_forecasting_training_v1_seasonality"
)
# Earlier experiment outputs are guarded so reruns cannot overwrite baseline evidence.
LEGACY_DATASET_PATH = PROCESSED_PATH / "monthly_forecasting_dataset.csv"
LEGACY_REPORT_DIRS = (
    PROJECT_ROOT / "reports" / "monthly_forecasting_models",
    PROJECT_ROOT / "reports" / "monthly_forecasting_models_ml_only",
    PROJECT_ROOT / "reports" / "monthly_forecasting_metadata_models",
    PROJECT_ROOT / "reports" / "monthly_forecasting_residual_models",
    PROJECT_ROOT / "reports" / "monthly_forecasting_eda",
)

MIN_HISTORY_MONTHS = 6
SPLIT_BOUNDS = {
    "training": ("", "2023-09"),
    "validation": ("2023-10", "2024-09"),
    "test": ("2024-10", "2025-09"),
}
FEATURE_CONFIGURATIONS = {
    name: SHARED_FEATURE_CONFIGURATIONS[name]
    for name in (
        "core_no_seasonality",
        "core_input_seasonality",
        "core_prediction_seasonality",
        "core_plus_history_no_seasonality",
        "core_plus_history_input_seasonality",
        "core_plus_history_prediction_seasonality",
    )
}
# dict.fromkeys deduplicates feature names while preserving configuration order.
MODEL_FEATURE_COLUMNS = tuple(dict.fromkeys(
    feature
    for features in FEATURE_CONFIGURATIONS.values()
    for feature in features
))
IDENTIFIER_COLUMNS = (
    "AppID",
    "Name",
    "Release date",
    "first_observed_month",
    "input_month",
    "target_month",
    "split",
    "metadata_match",
    "total_available_ccu_months",
)
DATASET_COLUMNS = (
    IDENTIFIER_COLUMNS
    + MODEL_FEATURE_COLUMNS
    + ("target_avg_players",)
)
ISSUE_COLUMNS = (
    "source",
    "row_index",
    "AppID",
    "month",
    "issue",
    "details",
)


@dataclass
class MonthlyForecastingTrainingDataResult:
    """Prepared examples and validation tables for the versioned pipeline."""

    dataset: pd.DataFrame
    validation_summary: pd.DataFrame
    validation_issues: pd.DataFrame
    split_summary: pd.DataFrame


def _append_issue(
    issues: List[Dict[str, object]],
    source: str,
    row_index: Optional[int],
    app_id: object,
    month: object,
    issue: str,
    details: str,
) -> None:
    """Record one data-quality or integration issue for the validation report."""
    issues.append({
        "source": source,
        "row_index": row_index,
        "AppID": app_id,
        "month": str(month) if month is not None and not pd.isna(month) else None,
        "issue": issue,
        "details": details,
    })


def _make_split_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Summarize row and unique-game counts for each chronological split."""
    rows = []
    for split_name, bounds in SPLIT_BOUNDS.items():
        selected = dataset.loc[dataset["split"].eq(split_name)]
        rows.append({
            "split": split_name,
            "target_month_start": bounds[0],
            "target_month_end": bounds[1],
            "row_count": int(len(selected)),
            "game_count": int(selected["AppID"].nunique()),
        })
    return pd.DataFrame(rows)


def _split_for_target_months(target_months: pd.Series) -> pd.Series:
    """Assign each target month to its configured chronological split."""
    training_end = pd.Period(SPLIT_BOUNDS["training"][1], freq="M")
    validation_start = pd.Period(SPLIT_BOUNDS["validation"][0], freq="M")
    validation_end = pd.Period(SPLIT_BOUNDS["validation"][1], freq="M")
    test_start = pd.Period(SPLIT_BOUNDS["test"][0], freq="M")
    test_end = pd.Period(SPLIT_BOUNDS["test"][1], freq="M")

    training = target_months.le(training_end)
    validation = target_months.ge(validation_start) & target_months.le(
        validation_end
    )
    test = target_months.ge(test_start) & target_months.le(test_end)
    assigned = training | validation | test
    if not assigned.all():
        out_of_range = sorted(
            target_months.loc[~assigned].astype(str).unique().tolist()
        )
        raise ValueError(
            "Eligible target months are outside the configured chronological "
            f"boundaries: {out_of_range}."
        )

    return pd.Series(
        np.select(
            [training.to_numpy(), validation.to_numpy(), test.to_numpy()],
            ["training", "validation", "test"],
            default="",
        ),
        index=target_months.index,
        dtype="string",
    )


def _validation_summary(
    observations: pd.DataFrame,
    valid_app_ids: pd.Series,
    valid_months: pd.Series,
    valid_averages: pd.Series,
    duplicate_groups: int,
    valid_observations: pd.DataFrame,
    input_rows: pd.DataFrame,
    eligible_inputs: pd.DataFrame,
    dataset: pd.DataFrame,
    metadata_matches: int,
    issues: pd.DataFrame,
    minimum_history: int,
) -> pd.DataFrame:
    """Assemble dataset row counts, exclusion totals, and issue frequencies."""
    rows = [
        ("monthly_observation_rows", len(observations), "Raw Dataset 2 rows."),
        (
            "invalid_monthly_appid_rows",
            int((~valid_app_ids).sum()),
            "Rows with an invalid or non-integer steam_appid.",
        ),
        (
            "invalid_month_rows",
            int((valid_app_ids & ~valid_months).sum()),
            "Rows with an invalid Dataset 2 month label.",
        ),
        (
            "missing_or_invalid_avg_players_rows",
            int((valid_app_ids & valid_months & ~valid_averages).sum()),
            "Missing values are unobserved, not zero; invalid values are excluded.",
        ),
        (
            "duplicate_appid_month_groups",
            duplicate_groups,
            "All rows for an ambiguous AppID/month key are excluded.",
        ),
        (
            "valid_average_observations",
            len(valid_observations),
            "Unique, finite, nonnegative Dataset 2 averages; zero is valid.",
        ),
        (
            "games_with_valid_average_observations",
            int(valid_observations["_appid"].nunique()),
            "Games with at least one valid observation; first such month is the operational start.",
        ),
        (
            "valid_input_months",
            len(input_rows),
            "Input rows with a valid average after duplicate-key removal.",
        ),
        (
            "inputs_meeting_minimum_consecutive_history",
            len(eligible_inputs),
            f"Inputs with at least {minimum_history} consecutive observations through input month.",
        ),
        (
            "eligible_training_examples",
            len(dataset),
            "Eligible inputs with a valid target in the exact next calendar month.",
        ),
        (
            "unique_training_games",
            int(dataset["AppID"].nunique()),
            "Distinct AppIDs represented in eligible examples.",
        ),
        (
            "zero_target_count",
            int(dataset["target_avg_players"].eq(0).sum()),
            "Genuine zero targets retained.",
        ),
        (
            "metadata_matched_games",
            metadata_matches,
            "Valid Dataset 2 AppIDs with an unambiguous Dataset 1 match.",
        ),
        (
            "games_without_metadata_match",
            int(valid_observations["_appid"].nunique()) - metadata_matches,
            "Dataset 2 games retained without a Dataset 1 match.",
        ),
    ]
    summary = pd.DataFrame(rows, columns=["check", "value", "details"])
    if not issues.empty:
        issue_counts = (
            issues.groupby("issue", dropna=False)
            .size()
            .sort_index()
        )
        summary = pd.concat(
            [
                summary,
                pd.DataFrame([
                    (
                        f"issue_{issue_name}",
                        int(count),
                        "Count of corresponding validation issue rows.",
                    )
                    for issue_name, count in issue_counts.items()
                ], columns=["check", "value", "details"]),
            ],
            ignore_index=True,
        )
    return summary


def build_monthly_forecasting_training_dataset(
    monthly_observations: pd.DataFrame,
    game_metadata: pd.DataFrame,
    min_history_months: int = MIN_HISTORY_MONTHS,
) -> MonthlyForecastingTrainingDataResult:
    """Build next-month examples from Dataset 2 using shared features only.

    Dataset 1 is used only to preserve game name and listed release date as
    reference metadata. The first valid Dataset 2 average observation is the
    operational starting month and is never treated as an official release.
    """
    if min_history_months < 1:
        raise ValueError("min_history_months must be at least one.")

    required_monthly = {"steam_appid", "month", "avg_players"}
    missing_monthly = required_monthly - set(monthly_observations.columns)
    if missing_monthly:
        raise ValueError(
            "Monthly data is missing required columns: "
            + ", ".join(sorted(missing_monthly))
        )

    # Stage 1: Validate raw monthly rows (AppID, month label, and average CCU).
    issues: List[Dict[str, object]] = []
    monthly = monthly_observations.copy().reset_index(drop=True)
    monthly["_source_row"] = monthly.index
    monthly["_appid"], valid_app_id = legacy_data._numeric_app_ids(
        monthly["steam_appid"]
    )
    for _, row in monthly.loc[~valid_app_id].iterrows():
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            row["steam_appid"],
            row["month"],
            "invalid_appid",
            "Monthly AppID must be a finite numeric integer.",
        )

    monthly["_period"] = legacy_data._parse_months(monthly["month"])
    valid_month = monthly["_period"].notna()
    for _, row in monthly.loc[valid_app_id & ~valid_month].iterrows():
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            row["_appid"],
            row["month"],
            "invalid_month",
            "Month must use the Dataset 2 '%b-%y' format.",
        )

    monthly["_avg"], valid_average = legacy_data._valid_nonnegative_numbers(
        monthly["avg_players"]
    )
    for _, row in monthly.loc[
        valid_app_id & valid_month & monthly["avg_players"].isna()
    ].iterrows():
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "missing_avg_players",
            "avg_players is missing; the month is not treated as an observation.",
        )
    invalid_average = monthly["avg_players"].notna() & ~valid_average
    for _, row in monthly.loc[
        valid_app_id & valid_month & invalid_average
    ].iterrows():
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["month"],
            "invalid_avg_players",
            "avg_players must be finite and nonnegative.",
        )

    # Stage 2: Exclude all rows for duplicate (AppID, month) keys — cannot guess which is right.
    valid_keys = monthly.loc[valid_app_id & valid_month].copy()
    duplicate_mask = valid_keys.duplicated(
        ["_appid", "_period"],
        keep=False,
    )
    duplicate_rows = valid_keys.loc[duplicate_mask]
    duplicate_groups = int(
        duplicate_rows.drop_duplicates(["_appid", "_period"]).shape[0]
    )
    duplicate_keys = set(zip(
        duplicate_rows["_appid"].astype("int64"),
        duplicate_rows["_period"],
    ))
    for _, row in duplicate_rows.iterrows():
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            int(row["_appid"]),
            row["_period"],
            "duplicate_appid_month",
            "All rows for this ambiguous AppID/month key are excluded.",
        )

    unique_monthly = valid_keys.loc[~duplicate_mask].copy()
    valid_observations = unique_monthly.loc[
        unique_monthly["_avg"].notna()
    ].copy()

    # Stage 3: Build shared past-only feature histories independently for each game.
    feature_rows = []
    for app_id, app_observations in valid_observations.groupby(
        "_appid",
        sort=False,
    ):
        history = build_monthly_feature_history(
            app_observations.loc[:, ["month", "avg_players"]]
        )
        history["_appid"] = int(app_id)
        history["_period"] = history["input_month"]
        feature_rows.append(history)

    if feature_rows:
        feature_history = pd.concat(feature_rows, ignore_index=True)
    else:
        feature_history = pd.DataFrame(
            columns=["_appid", "_period", *MODEL_FEATURE_COLUMNS,
                     "total_available_ccu_months"]
        )

    input_rows = valid_observations.merge(
        feature_history.loc[
            :,
            ["_appid", "_period", "total_available_ccu_months"]
            + list(MODEL_FEATURE_COLUMNS),
        ],
        on=["_appid", "_period"],
        how="inner",
        validate="one_to_one",
    )
    first_observed = valid_observations.groupby("_appid")["_period"].min()
    input_rows["first_observed_month"] = input_rows["_appid"].map(
        first_observed
    )

    # Stage 4: Keep only inputs with enough consecutive monthly history.
    eligible_inputs = input_rows.loc[
        input_rows["available_ccu_history_months"].ge(min_history_months)
    ].copy()
    inputs_below_minimum = len(input_rows) - len(eligible_inputs)

    # Stage 5: Pair each eligible input with the exact next calendar month target.
    target_lookup = valid_observations.loc[
        :, ["_appid", "_period", "_avg"]
    ].rename(columns={
        "_period": "_target_period",
        "_avg": "target_avg_players",
    })
    eligible_inputs["_target_period"] = eligible_inputs["_period"] + 1
    paired = eligible_inputs.merge(
        target_lookup,
        on=["_appid", "_target_period"],
        how="left",
        validate="one_to_one",
        indicator="_target_join",
    )

    all_key_set = set(zip(
        unique_monthly["_appid"].astype("int64"),
        unique_monthly["_period"],
    ))
    last_period_by_app = unique_monthly.groupby("_appid")["_period"].max()
    failed_target_counts = {
        "ambiguous_target_month_inputs": 0,
        "invalid_next_month_average_inputs": 0,
        "internal_missing_next_month_inputs": 0,
        "final_observations_without_next_month_target": 0,
    }
    missing_target_rows = paired.loc[paired["_target_join"].eq("left_only")]
    for _, row in missing_target_rows.iterrows():
        app_id = int(row["_appid"])
        target_period = row["_target_period"]
        target_key = (app_id, target_period)
        if target_key in duplicate_keys:
            issue_name = "ambiguous_target_month"
            failed_target_counts["ambiguous_target_month_inputs"] += 1
            details = "The exact next month has duplicate observations."
        elif target_key in all_key_set:
            issue_name = "invalid_next_month_average"
            failed_target_counts["invalid_next_month_average_inputs"] += 1
            details = "The exact next month exists but has no valid average CCU."
        elif target_period < last_period_by_app.loc[row["_appid"]]:
            issue_name = "missing_next_calendar_month"
            failed_target_counts["internal_missing_next_month_inputs"] += 1
            details = "A later observation exists, but the exact next month is absent."
        else:
            issue_name = "no_next_month_target"
            failed_target_counts[
                "final_observations_without_next_month_target"
            ] += 1
            details = "No valid observation exists for the exact next month."
        _append_issue(
            issues,
            "monthly",
            int(row["_source_row"]),
            app_id,
            target_period,
            issue_name,
            details,
        )

    paired = paired.loc[paired["_target_join"].eq("both")].copy()

    # Stage 6: Attach optional Dataset 1 metadata (reference only; unmatched games stay).
    metadata = legacy_data._prepare_metadata(game_metadata, issues)
    metadata = metadata.loc[
        :, ["_appid", "_metadata_name", "Release date"]
    ]
    paired = paired.merge(
        metadata,
        on="_appid",
        how="left",
        validate="many_to_one",
        indicator="_metadata_join",
    )
    paired["metadata_match"] = paired["_metadata_join"].eq("both")
    monthly_names = (
        paired["name"]
        if "name" in paired.columns
        else pd.Series(pd.NA, index=paired.index, dtype="object")
    )
    paired["Name"] = paired["_metadata_name"].where(
        paired["_metadata_name"].notna(),
        monthly_names,
    )

    invalid_release = paired["Release date"].notna() & pd.to_datetime(
        paired["Release date"].astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    ).isna()
    for app_id in paired.loc[invalid_release, "_appid"].drop_duplicates():
        release_text = paired.loc[
            paired["_appid"].eq(app_id),
            "Release date",
        ].iloc[0]
        _append_issue(
            issues,
            "metadata",
            None,
            int(app_id),
            None,
            "invalid_release_date",
            f"Release date is retained as reference text but is not parseable: {release_text!r}.",
        )

    metadata_app_ids = set(metadata["_appid"].astype("int64"))
    observed_app_ids = set(valid_observations["_appid"].astype("int64"))
    for app_id in sorted(observed_app_ids - metadata_app_ids):
        _append_issue(
            issues,
            "integration",
            None,
            app_id,
            None,
            "metadata_not_found",
            "Dataset 2 observations are retained without a Dataset 1 match.",
        )

    # Stage 7: Assign chronological splits by target month and sort deterministically.
    paired["_split_month"] = paired["_target_period"]
    paired["split"] = _split_for_target_months(paired["_split_month"])
    paired["AppID"] = paired["_appid"].astype("int64")
    paired["input_month"] = paired["_period"].astype(str)
    paired["target_month"] = paired["_target_period"].astype(str)
    paired["first_observed_month"] = paired["first_observed_month"].astype(str)

    dataset = paired.loc[:, list(DATASET_COLUMNS)].sort_values(
        ["AppID", "input_month"],
        kind="mergesort",
    ).reset_index(drop=True)
    issues_frame = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    split_summary = _make_split_summary(dataset)

    # Stage 8: Assemble summary metrics and failure-reason counts.
    summary = _validation_summary(
        monthly,
        valid_app_id,
        valid_month,
        valid_average,
        duplicate_groups,
        valid_observations,
        input_rows,
        eligible_inputs,
        dataset,
        len(observed_app_ids.intersection(metadata_app_ids)),
        issues_frame,
        min_history_months,
    )
    summary = pd.concat(
        [
            summary,
            pd.DataFrame([
                (
                    check,
                    count,
                    "Eligible inputs without an exact valid next-month target.",
                )
                for check, count in failed_target_counts.items()
            ], columns=["check", "value", "details"]),
            pd.DataFrame([{
                "check": "inputs_below_minimum_consecutive_history",
                "value": inputs_below_minimum,
                "details": (
                    f"Valid input observations with fewer than "
                    f"{min_history_months} consecutive months."
                ),
            }]),
        ],
        ignore_index=True,
    )

    return MonthlyForecastingTrainingDataResult(
        dataset=dataset,
        validation_summary=summary,
        validation_issues=issues_frame,
        split_summary=split_summary,
    )


def select_training_feature_matrix(
    data: pd.DataFrame,
    configuration: str,
) -> pd.DataFrame:
    """Select one of the approved model feature configurations."""
    if configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(
            f"Unknown feature configuration: {configuration!r}. "
            f"Choose from {', '.join(FEATURE_CONFIGURATIONS)}."
        )
    features = FEATURE_CONFIGURATIONS[configuration]
    missing = set(features) - set(data.columns)
    if missing:
        raise ValueError(
            "Training data is missing model features: "
            + ", ".join(sorted(missing))
        )
    selected = data.loc[:, list(features)].copy()
    for column in features:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    return selected


def save_monthly_forecasting_training_data(
    result: MonthlyForecastingTrainingDataResult,
    dataset_path: Union[str, Path] = DATASET_PATH,
    report_dir: Union[str, Path] = REPORT_DIR,
    overwrite_dataset: bool = False,
) -> None:
    """Save versioned data and reports while protecting legacy paths and reports.

    When ``overwrite_dataset=True``, a non-legacy dataset CSV may be replaced,
    but existing validation/split report CSVs remain protected.
    """
    dataset_path = Path(dataset_path)
    report_dir = Path(report_dir)
    if dataset_path.resolve() == LEGACY_DATASET_PATH.resolve():
        raise ValueError("The legacy monthly forecasting dataset is protected.")
    resolved_report_dir = report_dir.resolve()
    for legacy_report_dir in LEGACY_REPORT_DIRS:
        legacy_resolved = legacy_report_dir.resolve()
        if (
            resolved_report_dir == legacy_resolved
            or legacy_resolved in resolved_report_dir.parents
        ):
            raise ValueError("Legacy report directories are protected.")

    output_paths = (
        report_dir / "validation_summary.csv",
        report_dir / "validation_issues.csv",
        report_dir / "split_summary.csv",
    )
    if not overwrite_dataset:
        output_paths = (dataset_path,) + output_paths
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output(s): "
            + ", ".join(str(path) for path in existing)
        )

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    result.dataset.to_csv(dataset_path, index=False)
    result.validation_summary.to_csv(
        report_dir / "validation_summary.csv",
        index=False,
    )
    result.validation_issues.to_csv(
        report_dir / "validation_issues.csv",
        index=False,
    )
    result.split_summary.to_csv(
        report_dir / "split_summary.csv",
        index=False,
    )


def run_monthly_forecasting_training_data(
    games_path: Optional[Union[str, Path]] = None,
    monthly_path: Optional[Union[str, Path]] = None,
    dataset_path: Union[str, Path] = DATASET_PATH,
    report_dir: Union[str, Path] = REPORT_DIR,
    min_history_months: int = MIN_HISTORY_MONTHS,
) -> MonthlyForecastingTrainingDataResult:
    """Load source datasets, build the versioned dataset, and save reports."""
    games = load_games(games_path or GAMES_PATH)
    monthly = load_monthly_players(monthly_path or MONTHLY_PATH)
    result = build_monthly_forecasting_training_dataset(
        monthly,
        games,
        min_history_months=min_history_months,
    )
    save_monthly_forecasting_training_data(
        result,
        dataset_path=dataset_path,
        report_dir=report_dir,
        overwrite_dataset=True,
    )
    return result


if __name__ == "__main__":
    run_monthly_forecasting_training_data()
