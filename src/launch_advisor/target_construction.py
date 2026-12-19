"""Construct the first-full-calendar-month player activity target."""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class TargetConstructionResult:
    """Target rows and validation details from :func:`build_targets`."""

    eligible_targets: pd.DataFrame
    population_status: pd.DataFrame
    validation_summary: pd.DataFrame
    validation_issues: pd.DataFrame


REQUIRED_GAME_COLUMNS = {"AppID", "Name", "Release date"}
REQUIRED_MONTHLY_COLUMNS = {"steam_appid", "month", "avg_players"}
STATUS_VALUES = (
    "eligible",
    "invalid_appid",
    "duplicate_metadata_appid",
    "invalid_release_date",
    "duplicate_target_observation",
    "missing_target_month",
    "invalid_target_value",
)


def _numeric_app_ids(values: pd.Series) -> tuple:
    """Return integer AppIDs and a mask for valid numeric integer IDs."""
    numbers = pd.to_numeric(values, errors="coerce")
    valid = numbers.notna() & np.isfinite(numbers) & numbers.mod(1).eq(0)
    app_ids = pd.Series(pd.NA, index=values.index, dtype="Int64")
    app_ids.loc[valid] = numbers.loc[valid].astype("int64")
    return app_ids, valid


def _parse_release_dates(values: pd.Series) -> pd.Series:
    """Parse the original games.csv date format, for example 'Mar 15, 2024'."""
    return pd.to_datetime(
        values.astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    )


def _parse_months(values: pd.Series) -> pd.Series:
    """Parse Dataset 2 month labels, for example 'Mar-24'."""
    parsed = pd.to_datetime(
        values.astype("string").str.strip(),
        format="%b-%y",
        errors="coerce",
    )
    return parsed.dt.to_period("M")


def _record_issue(
    issues: List[Dict[str, object]],
    source: str,
    row_index: object,
    app_id: object,
    issue: str,
    target_month: object = None,
    details: str = "",
) -> None:
    """Keep a clear record of every invalid or ambiguous row."""
    issues.append({
        "source": source,
        "row_index": row_index,
        "AppID": app_id,
        "issue": issue,
        "target_month": (
            str(target_month) if target_month is not None else None
        ),
        "details": details,
    })


def build_targets(
    monthly_observations: pd.DataFrame,
    game_metadata: pd.DataFrame,
) -> TargetConstructionResult:
    """Build one average-CCU target for the month after official release.

    ``game_metadata`` must contain the ``AppID``, ``Name`` and ``Release date``
    columns from the corrected games.csv. ``monthly_observations`` must contain
    Dataset 2's ``steam_appid``, ``month`` and ``avg_players`` columns.

    Release day is ignored after the official release month is determined.
    A missing month is not filled, and duplicate observations for a target
    AppID/month are excluded as ambiguous rather than selecting one row.
    """
    missing_games = REQUIRED_GAME_COLUMNS - set(game_metadata.columns)
    if missing_games:
        raise ValueError(
            "Game metadata is missing required columns: "
            + ", ".join(sorted(missing_games))
        )

    missing_monthly = REQUIRED_MONTHLY_COLUMNS - set(monthly_observations.columns)
    if missing_monthly:
        raise ValueError(
            "Monthly data is missing required columns: "
            + ", ".join(sorted(missing_monthly))
        )

    games = game_metadata.copy().reset_index(drop=True)
    games["source_row"] = games.index
    games["numeric_appid"], games["valid_appid"] = _numeric_app_ids(
        games["AppID"]
    )
    games["release_date_text"] = games["Release date"]
    games["release_date_parsed"] = _parse_release_dates(games["Release date"])
    games["release_period"] = games["release_date_parsed"].dt.to_period("M")
    games["target_period"] = games["release_period"] + 1

    monthly = monthly_observations.copy().reset_index(drop=True)
    monthly["source_row"] = monthly.index
    monthly["numeric_appid"], monthly["valid_appid"] = _numeric_app_ids(
        monthly["steam_appid"]
    )
    monthly["month_period"] = _parse_months(monthly["month"])
    monthly["numeric_avg_players"] = pd.to_numeric(
        monthly["avg_players"], errors="coerce"
    )

    issues: List[Dict[str, object]] = []
    status_by_row: Dict[int, str] = {}

    # Report invalid metadata IDs and release dates before attempting any join.
    for row in games.loc[~games["valid_appid"]].itertuples(index=False):
        source_row = int(row.source_row)
        status_by_row[source_row] = "invalid_appid"
        _record_issue(
            issues, "metadata", source_row, row.AppID, "invalid_appid",
            details="AppID must be a finite numeric integer.",
        )

    for row in games.loc[
        games["valid_appid"] & games["release_date_parsed"].isna()
    ].itertuples(index=False):
        source_row = int(row.source_row)
        status_by_row[source_row] = "invalid_release_date"
        _record_issue(
            issues, "metadata", source_row, row.AppID, "invalid_release_date",
            details=(
                "Release date is not in '%b %d, %Y' format: "
                f"{row.release_date_text!r}."
            ),
        )

    duplicate_metadata_mask = games["numeric_appid"].duplicated(keep=False)
    duplicate_metadata_rows = games.loc[
        games["valid_appid"] & duplicate_metadata_mask
    ]
    duplicate_metadata_ids = set(
        duplicate_metadata_rows["numeric_appid"].astype("int64")
    )
    for row in duplicate_metadata_rows.itertuples(index=False):
        source_row = int(row.source_row)
        status_by_row[source_row] = "duplicate_metadata_appid"
        _record_issue(
            issues,
            "metadata",
            source_row,
            row.AppID,
            "duplicate_metadata_appid",
            details="This AppID appears more than once in game metadata.",
        )

    # Invalid monthly keys are recorded; they cannot identify a target month.
    for row in monthly.loc[~monthly["valid_appid"]].itertuples(index=False):
        _record_issue(
            issues,
            "monthly",
            int(row.source_row),
            row.steam_appid,
            "invalid_monthly_appid",
            details="Monthly AppID must be a finite numeric integer.",
        )

    for row in monthly.loc[
        monthly["valid_appid"] & monthly["month_period"].isna()
    ].itertuples(index=False):
        _record_issue(
            issues,
            "monthly",
            int(row.source_row),
            row.steam_appid,
            "invalid_month_label",
            details=f"Month is not in '%b-%y' format: {row.month!r}.",
        )

    valid_monthly = monthly.loc[
        monthly["valid_appid"] & monthly["month_period"].notna()
    ].copy()
    duplicate_month_mask = valid_monthly.duplicated(
        ["numeric_appid", "month_period"], keep=False
    )
    duplicate_month_rows = valid_monthly.loc[duplicate_month_mask]
    duplicate_target_keys = set(
        zip(
            duplicate_month_rows["numeric_appid"].astype("int64"),
            duplicate_month_rows["month_period"],
        )
    )
    duplicate_month_groups = duplicate_month_rows.groupby(
        ["numeric_appid", "month_period"], sort=False
    )
    for (app_id, month), group in duplicate_month_groups:
        for row in group.itertuples(index=False):
            _record_issue(
                issues,
                "monthly",
                int(row.source_row),
                row.steam_appid,
                "duplicate_monthly_observation",
                month,
                f"{len(group)} rows share this AppID and calendar month.",
            )

    # Only unique valid monthly keys are safe to match against metadata.
    unambiguous_monthly = valid_monthly.loc[~duplicate_month_mask].copy()
    target_month_lookup = {
        (int(row.numeric_appid), row.month_period): row
        for row in unambiguous_monthly.itertuples(index=False)
    }

    eligible_records: List[Dict[str, object]] = []
    for game in games.itertuples(index=False):
        source_row = int(game.source_row)
        app_id = game.numeric_appid
        target_period = game.target_period

        if source_row in status_by_row:
            continue

        numeric_app_id = int(app_id)
        if numeric_app_id in duplicate_metadata_ids:
            status_by_row[source_row] = "duplicate_metadata_appid"
            continue

        lookup_key = (numeric_app_id, target_period)
        target_month_text = str(target_period)
        if lookup_key in duplicate_target_keys:
            status_by_row[source_row] = "duplicate_target_observation"
            _record_issue(
                issues,
                "metadata",
                source_row,
                game.AppID,
                "duplicate_target_observation",
                target_period,
                "More than one monthly row matches this target month.",
            )
            continue

        monthly_row = target_month_lookup.get(lookup_key)
        if monthly_row is None:
            status_by_row[source_row] = "missing_target_month"
            continue

        target_value = monthly_row.numeric_avg_players
        if (
            pd.isna(target_value)
            or not np.isfinite(target_value)
            or target_value < 0
        ):
            status_by_row[source_row] = "invalid_target_value"
            _record_issue(
                issues,
                "monthly",
                int(monthly_row.source_row),
                game.AppID,
                "invalid_target_value",
                target_period,
                f"avg_players must be finite and nonnegative; got "
                f"{monthly_row.avg_players!r}.",
            )
            continue

        status_by_row[source_row] = "eligible"
        eligible_records.append({
            "AppID": numeric_app_id,
            "Name": game.Name,
            "Release date": game.release_date_text,
            "target_month": target_month_text,
            "target_avg_ccu": float(target_value),
        })

    # Every source metadata row has exactly one population status.
    status_records = []
    for game in games.itertuples(index=False):
        source_row = int(game.source_row)
        target_period = game.target_period
        status_records.append({
            "source_row": source_row,
            "AppID": game.AppID,
            "target_month": (
                str(target_period) if pd.notna(target_period) else None
            ),
            "population_status": status_by_row.get(
                source_row, "missing_target_month"
            ),
        })

    population_status = pd.DataFrame(status_records)
    validation_summary = pd.DataFrame([
        {
            "population_status": status,
            "game_count": int(
                population_status["population_status"].eq(status).sum()
            ),
        }
        for status in STATUS_VALUES
    ])
    validation_issues = pd.DataFrame(
        issues,
        columns=[
            "source", "row_index", "AppID", "issue", "target_month", "details"
        ],
    )
    eligible_targets = pd.DataFrame(
        eligible_records,
        columns=[
            "AppID", "Name", "Release date", "target_month", "target_avg_ccu"
        ],
    )

    if eligible_targets["AppID"].duplicated().any():
        raise RuntimeError("Internal validation failed: eligible AppIDs are not unique.")

    return TargetConstructionResult(
        eligible_targets=eligible_targets,
        population_status=population_status,
        validation_summary=validation_summary,
        validation_issues=validation_issues,
    )
