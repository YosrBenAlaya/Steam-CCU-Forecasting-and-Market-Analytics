"""Load the raw game datasets and save the integrated target table."""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.launch_advisor.target_construction import (
    TargetConstructionResult,
    build_targets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAMES_PATH = PROJECT_ROOT / "data" / "raw" / "games.csv"
MONTHLY_PATH = PROJECT_ROOT / "data" / "raw" / "steam_monthly_players.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

def load_games(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load games.csv and split its malformed Discount/DLC header in memory."""
    source_path = Path(path) if path is not None else GAMES_PATH

    with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
        headers = next(csv.reader(handle))

    malformed_header = "DiscountDLC count"
    if malformed_header not in headers:
        raise ValueError(
            f"Expected malformed header field {malformed_header!r} in "
            f"{source_path}."
        )

    column_index = headers.index(malformed_header)
    headers[column_index:column_index + 1] = ["Discount", "DLC count"]

    games = pd.read_csv(
        source_path,
        skiprows=1,
        header=None,
        names=headers,
        low_memory=False,
    )
    if games.shape[1] != len(headers):
        raise ValueError(
            f"Header correction produced {len(headers)} columns, but the "
            f"loaded data has {games.shape[1]}."
        )
    return games


def load_monthly_players(
    path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load monthly records while preserving month labels as text."""
    source_path = Path(path) if path is not None else MONTHLY_PATH
    return pd.read_csv(
        source_path,
        dtype={"month": "string"},
        low_memory=False,
    )


def _append_summary(
    rows: List[Dict[str, object]],
    dataset: str,
    check: str,
    value: object,
    column: str = "",
    details: str = "",
) -> None:
    """Add one readable check result to the validation summary."""
    rows.append({
        "dataset": dataset,
        "check": check,
        "column": column,
        "value": value,
        "details": details,
    })


def _add_dataset_profile(
    rows: List[Dict[str, object]],
    dataset_name: str,
    data: pd.DataFrame,
    row_grain: str,
    id_column: str,
) -> None:
    """Summarize shape, types, missing values, and numeric zeros."""
    _append_summary(rows, dataset_name, "row_count", len(data))
    _append_summary(rows, dataset_name, "column_count", data.shape[1])
    _append_summary(rows, dataset_name, "row_grain", row_grain)
    _append_summary(
        rows,
        dataset_name,
        "column_types",
        "; ".join(f"{column}: {dtype}" for column, dtype in data.dtypes.items()),
    )
    _append_summary(
        rows,
        dataset_name,
        "missing_cells_total",
        int(data.isna().sum().sum()),
        details="Missing values are reported, not filled.",
    )

    for column in data.columns:
        missing_count = int(data[column].isna().sum())
        if missing_count:
            missing_percent = 100 * missing_count / len(data) if len(data) else 0
            _append_summary(
                rows,
                dataset_name,
                "missing_values",
                missing_count,
                column,
                f"{missing_percent:.4f}% of rows; not imputed.",
            )

        if (
            column != id_column
            and pd.api.types.is_numeric_dtype(data[column])
            and not pd.api.types.is_bool_dtype(data[column])
        ):
            numeric_values = pd.to_numeric(data[column], errors="coerce")
            zero_count = int(numeric_values.eq(0).sum())
            if zero_count:
                _append_summary(
                    rows,
                    dataset_name,
                    "zero_values",
                    zero_count,
                    column,
                    "Diagnostic count only; no rows are removed.",
                )


def build_validation_summary(
    games: pd.DataFrame,
    monthly: pd.DataFrame,
    result: TargetConstructionResult,
) -> pd.DataFrame:
    """Create a concise, reproducible summary of loading and target checks."""
    rows: List[Dict[str, object]] = []
    _add_dataset_profile(
        rows,
        "Dataset 1",
        games,
        "one row per game",
        "AppID",
    )
    _add_dataset_profile(
        rows,
        "Dataset 2",
        monthly,
        "one row per game per calendar month",
        "steam_appid",
    )

    game_ids = pd.to_numeric(games["AppID"], errors="coerce")
    valid_game_ids = game_ids.notna() & np.isfinite(game_ids) & game_ids.mod(1).eq(0)
    valid_game_id_values = game_ids.loc[valid_game_ids].astype("int64")
    duplicate_game_mask = valid_game_id_values.duplicated(keep=False)
    duplicate_game_ids = set(valid_game_id_values.loc[duplicate_game_mask])

    release_dates = pd.to_datetime(
        games["Release date"].astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    )
    release_periods = release_dates.dt.to_period("M")
    target_periods = release_periods + 1

    monthly_ids = pd.to_numeric(monthly["steam_appid"], errors="coerce")
    valid_monthly_ids = (
        monthly_ids.notna()
        & np.isfinite(monthly_ids)
        & monthly_ids.mod(1).eq(0)
    )
    monthly_id_values = monthly_ids.loc[valid_monthly_ids].astype("int64")
    month_dates = pd.to_datetime(
        monthly["month"].astype("string").str.strip(),
        format="%b-%y",
        errors="coerce",
    )
    month_periods = month_dates.dt.to_period("M")
    valid_month_keys = valid_monthly_ids & month_periods.notna()

    monthly_key_frame = pd.DataFrame({
        "AppID": monthly_id_values.reindex(monthly.index),
        "month": month_periods,
    })
    monthly_key_frame = monthly_key_frame.loc[valid_month_keys]
    duplicate_month_mask = monthly_key_frame.duplicated(
        ["AppID", "month"], keep=False
    )
    duplicate_month_groups = int(
        monthly_key_frame.loc[duplicate_month_mask]
        .drop_duplicates(["AppID", "month"])
        .shape[0]
    )

    numeric_average = pd.to_numeric(monthly["avg_players"], errors="coerce")
    average_missing = monthly["avg_players"].isna()
    average_parse_failure = monthly["avg_players"].notna() & numeric_average.isna()
    average_non_finite = numeric_average.notna() & ~np.isfinite(numeric_average)
    average_negative = numeric_average.lt(0)

    _append_summary(
        rows, "Dataset 1", "invalid_appid_rows",
        int((~valid_game_ids).sum()),
    )
    _append_summary(
        rows, "Dataset 1", "unique_numeric_appids",
        int(valid_game_id_values.nunique()),
    )
    _append_summary(
        rows, "Dataset 1", "duplicate_appid_groups",
        int(valid_game_id_values.loc[duplicate_game_mask].nunique()),
    )
    _append_summary(
        rows, "Dataset 1", "unparseable_release_dates",
        int(release_dates.isna().sum()),
    )

    _append_summary(
        rows, "Dataset 2", "unique_numeric_appids",
        int(monthly_id_values.nunique()),
    )
    _append_summary(
        rows, "Dataset 2", "invalid_appid_rows",
        int((~valid_monthly_ids).sum()),
    )
    _append_summary(
        rows, "Dataset 2", "unparseable_month_labels",
        int(month_dates.isna().sum()),
    )
    _append_summary(
        rows, "Dataset 2", "duplicate_appid_month_groups",
        duplicate_month_groups,
    )
    _append_summary(
        rows, "Dataset 2", "missing_avg_players",
        int(average_missing.sum()),
        "avg_players",
        "An absent monthly row is not a zero.",
    )
    _append_summary(
        rows, "Dataset 2", "nonnumeric_avg_players",
        int(average_parse_failure.sum()),
        "avg_players",
    )
    _append_summary(
        rows, "Dataset 2", "non_finite_avg_players",
        int(average_non_finite.sum()),
        "avg_players",
    )
    _append_summary(
        rows, "Dataset 2", "negative_avg_players",
        int(average_negative.sum()),
        "avg_players",
    )
    _append_summary(
        rows, "Dataset 2", "zero_avg_players",
        int(numeric_average.eq(0).sum()),
        "avg_players",
        "Genuine zero observations are retained.",
    )

    monthly_appid_set = set(monthly_id_values.unique())
    metadata_appid_set = set(valid_game_id_values.unique())
    metadata_with_history = metadata_appid_set.intersection(monthly_appid_set)
    _append_summary(
        rows, "Integration", "metadata_games_with_monthly_history",
        len(metadata_with_history),
        details="AppID match between Dataset 1 and Dataset 2.",
    )
    _append_summary(
        rows, "Integration", "monthly_appids_without_metadata",
        len(monthly_appid_set - metadata_appid_set),
    )

    eligible_games = result.eligible_targets
    target_values = eligible_games["target_avg_ccu"]
    _append_summary(
        rows, "Integration", "eligible_target_rows", len(eligible_games),
    )
    _append_summary(
        rows, "Integration", "unique_eligible_appids",
        int(eligible_games["AppID"].nunique()),
    )
    _append_summary(
        rows, "Integration", "duplicate_eligible_appid_rows",
        int(eligible_games["AppID"].duplicated().sum()),
    )
    _append_summary(
        rows, "Integration", "zero_targets",
        int(target_values.eq(0).sum()),
        "target_avg_ccu",
    )
    _append_summary(
        rows, "Integration", "positive_targets",
        int(target_values.gt(0).sum()),
        "target_avg_ccu",
    )
    _append_summary(
        rows, "Integration", "invalid_eligible_targets",
        int((~np.isfinite(target_values) | target_values.lt(0)).sum()),
        "target_avg_ccu",
    )

    for status, count in result.population_status[
        "population_status"
    ].value_counts().items():
        _append_summary(
            rows, "Integration", "population_status_count", int(count),
            details=str(status),
        )

    issue_counts = result.validation_issues["issue"].value_counts()
    if issue_counts.empty:
        _append_summary(rows, "Validation", "issue_count", 0)
    else:
        for issue, count in issue_counts.items():
            _append_summary(
                rows, "Validation", "issue_count", int(count),
                details=str(issue),
            )

    _append_summary(
        rows,
        "Dataset 3",
        "prediction_input",
        "not used",
        details=(
            "Patch notes remain separate for secondary analysis. "
            "No patch files were loaded by this workflow."
        ),
    )

    valid_target_candidates = (
        valid_game_ids
        & release_periods.notna()
        & ~game_ids.isin(duplicate_game_ids)
    )
    candidate_ids = game_ids.loc[valid_target_candidates].astype("int64")
    candidate_periods = target_periods.loc[valid_target_candidates]
    candidate_with_history = candidate_ids.isin(monthly_appid_set)
    candidate_ids = candidate_ids.loc[candidate_with_history]
    candidate_periods = candidate_periods.loc[candidate_with_history]

    if month_periods.notna().any():
        first_month = month_periods.min()
        last_month = month_periods.max()
        monthly_keys = set(zip(
            monthly_id_values.loc[valid_month_keys].astype("int64"),
            month_periods.loc[valid_month_keys],
        ))
        before_dataset = candidate_periods.lt(first_month)
        after_dataset = candidate_periods.gt(last_month)
        within_dataset = candidate_periods.between(first_month, last_month)
        target_keys = zip(candidate_ids, candidate_periods)
        target_exists = pd.Series(
            [key in monthly_keys for key in target_keys],
            index=candidate_ids.index,
        )
        _append_summary(
            rows, "Integration", "monthly_coverage_start", str(first_month),
        )
        _append_summary(
            rows, "Integration", "monthly_coverage_end", str(last_month),
        )
        _append_summary(
            rows,
            "Integration",
            "target_month_before_dataset",
            int(before_dataset.sum()),
        )
        _append_summary(
            rows,
            "Integration",
            "target_month_after_dataset",
            int(after_dataset.sum()),
        )
        _append_summary(
            rows,
            "Integration",
            "target_month_missing_inside_dataset",
            int((within_dataset & ~target_exists).sum()),
        )

    return pd.DataFrame(rows)


def run_preparation(
    games_path: Optional[Union[str, Path]] = None,
    monthly_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> TargetConstructionResult:
    """Run the preparation workflow and save targets plus validation outputs."""
    games = load_games(games_path)
    monthly = load_monthly_players(monthly_path)
    result = build_targets(monthly, games)
    summary = build_validation_summary(games, monthly, result)

    destination = Path(output_dir) if output_dir is not None else PROCESSED_PATH
    destination.mkdir(parents=True, exist_ok=True)
    result.eligible_targets.to_csv(
        destination / "eligible_target_games.csv",
        index=False,
    )
    summary.to_csv(
        destination / "target_validation_summary.csv",
        index=False,
    )
    result.validation_issues.to_csv(
        destination / "target_validation_issues.csv",
        index=False,
    )
    result.validation_summary = summary
    return result


def main() -> None:
    """Run from the project root with ``python -m src.launch_advisor.data_preparation``."""
    result = run_preparation()
    print(f"Eligible targets saved: {len(result.eligible_targets):,}")
    print(result.validation_summary.loc[
        result.validation_summary["check"].isin([
            "row_count",
            "eligible_target_rows",
            "zero_targets",
            "positive_targets",
            "duplicate_eligible_appid_rows",
            "invalid_eligible_targets",
        ]),
        ["dataset", "check", "value"],
    ].to_string(index=False))
    print(f"Validation issues: {len(result.validation_issues):,}")


if __name__ == "__main__":
    main()
