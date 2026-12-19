"""Reproducible exploratory analysis for the eligible launch-target population."""

import ast
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.launch_advisor.data_preparation import load_games


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGETS_PATH = PROJECT_ROOT / "data" / "processed" / "eligible_target_games.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
EDA_REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
TABLES_DIR = EDA_REPORT_DIR / "tables"
FIGURES_DIR = EDA_REPORT_DIR / "figures"
REPORT_PATH = EDA_REPORT_DIR / "steam_game_launch_eda.md"

TARGET_COLUMN = "target_avg_ccu"
LIST_FIELDS = (
    "Supported languages",
    "Full audio languages",
    "Developers",
    "Publishers",
    "Categories",
    "Genres",
    "Tags",
    "Screenshots",
)
BRACKETED_LIST_FIELDS = {"Supported languages", "Full audio languages"}
FREQUENCY_LIST_FIELDS = (
    "Genres",
    "Categories",
    "Developers",
    "Publishers",
    "Tags",
    "Supported languages",
    "Full audio languages",
)
POTENTIAL_NUMERIC_FIELDS = (
    "Price",
    "Required age",
    "Developer count",
    "Publisher count",
    "Release year",
)
PLATFORM_FIELDS = ("Windows", "Mac", "Linux")
FORBIDDEN_FIELD_REASONS = {
    "Estimated owners": "Estimated ownership is an outcome of post-launch sales.",
    "Peak CCU": "Peak CCU is a post-launch player-activity outcome.",
    "Discount": "This is the current sale discount, not a verified launch-time value.",
    "Reviews": "Review text is written after launch.",
    "Metacritic score": "Critic scores are published after release.",
    "Metacritic url": "The URL reveals the existence of a post-launch critic score.",
    "User score": "This score reflects post-launch user activity.",
    "Positive": "Positive review counts accumulate after launch.",
    "Negative": "Negative review counts accumulate after launch.",
    "Score rank": "The rank is derived from post-launch reviews.",
    "Recommendations": "Recommendations accumulate from post-launch activity.",
    "Average playtime forever": "Playtime is post-launch player behavior.",
    "Average playtime two weeks": "Playtime is post-launch player behavior.",
    "Median playtime forever": "Playtime is post-launch player behavior.",
    "Median playtime two weeks": "Playtime is post-launch player behavior.",
    "Tags": "Steam tags can be user-generated or changed after launch.",
}
DISPLAY_ONLY_FIELDS = {
    "Name": "Game name is retained for identification and descriptive reporting only.",
}
IDENTIFIER_FIELDS = {
    "AppID": "Used only to join metadata to the eligible-target population.",
}
POTENTIAL_FIELD_NOTES = {
    "Release date": (
        "Listed release dates may change; verify the value was known before "
        "the prediction date."
    ),
    "Required age": (
        "Current rating may not match the rating available at launch; verify "
        "with an archived launch-era store record."
    ),
    "Price": (
        "This is a current price, not necessarily launch price; verify the "
        "launch price and currency from a timestamped source."
    ),
    "Developers": (
        "Current names may differ from the launch listing; verify a dated "
        "pre-launch record."
    ),
    "Publishers": (
        "Current names may differ from the launch listing; verify a dated "
        "pre-launch record."
    ),
    "Genres": (
        "Current genre labels can change; verify labels in a dated "
        "pre-launch listing."
    ),
    "Categories": (
        "Some store categories can be added later; verify each category at "
        "prediction time."
    ),
    "Windows": "Current support may have changed after launch.",
    "Mac": "Mac support may have been added after launch.",
    "Linux": "Linux support may have been added after launch.",
}

NONNEGATIVE_COUNT_FIELDS = (
    "Peak CCU",
    "DLC count",
    "Metacritic score",
    "User score",
    "Positive",
    "Negative",
    "Recommendations",
    "Average playtime forever",
    "Average playtime two weeks",
    "Median playtime forever",
    "Median playtime two weeks",
    "Achievements",
)


def _summary_row(check: str, value: object, details: str = "") -> Dict[str, object]:
    return {"check": check, "value": value, "details": details}


def _valid_numeric_ids(values: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Return parsed IDs and a mask for finite integer identifiers."""
    numbers = pd.to_numeric(values, errors="coerce")
    valid = numbers.notna() & np.isfinite(numbers) & numbers.mod(1).eq(0)
    return numbers, valid


def join_eligible_targets(
    metadata: pd.DataFrame,
    targets: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Left-join metadata to targets without multiplying or dropping targets."""
    required_metadata = {"AppID", "Name", "Release date"}
    required_targets = {
        "AppID", "Name", "Release date", "target_month", TARGET_COLUMN
    }
    if not required_metadata.issubset(metadata.columns):
        raise ValueError(
            "Metadata is missing required columns: "
            + ", ".join(sorted(required_metadata - set(metadata.columns)))
        )
    if not required_targets.issubset(targets.columns):
        raise ValueError(
            "Eligible targets are missing required columns: "
            + ", ".join(sorted(required_targets - set(targets.columns)))
        )

    source_metadata = metadata.copy()
    eligible = targets.copy()
    source_metadata["AppID"], metadata_id_valid = _valid_numeric_ids(
        source_metadata["AppID"]
    )
    eligible["AppID"], target_id_valid = _valid_numeric_ids(eligible["AppID"])
    if not metadata_id_valid.all():
        raise ValueError(
            f"Metadata contains {(~metadata_id_valid).sum()} invalid AppID values."
        )
    if not target_id_valid.all():
        raise ValueError(
            f"Eligible targets contain {(~target_id_valid).sum()} invalid AppID values."
        )
    source_metadata["AppID"] = source_metadata["AppID"].astype("int64")
    eligible["AppID"] = eligible["AppID"].astype("int64")

    metadata_duplicate_rows = int(
        source_metadata["AppID"].duplicated(keep=False).sum()
    )
    target_duplicate_rows = int(eligible["AppID"].duplicated(keep=False).sum())
    if metadata_duplicate_rows:
        raise ValueError(
            f"Metadata has {metadata_duplicate_rows} rows with repeated AppIDs; "
            "the join was stopped to prevent row multiplication."
        )
    if target_duplicate_rows:
        raise ValueError(
            f"Eligible targets have {target_duplicate_rows} rows with repeated "
            "AppIDs; the join was stopped."
        )

    identity = eligible[["AppID", "Name", "Release date"]].merge(
        source_metadata[["AppID", "Name", "Release date"]],
        on="AppID",
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_target", "_metadata"),
    )
    name_matches = (
        identity["Name_target"].eq(identity["Name_metadata"])
        | (
            identity["Name_target"].isna()
            & identity["Name_metadata"].isna()
        )
    )
    date_matches = (
        identity["Release date_target"].eq(identity["Release date_metadata"])
        | (
            identity["Release date_target"].isna()
            & identity["Release date_metadata"].isna()
        )
    )
    matched_identity = identity["_merge"].eq("both")
    identity_mismatches = int(
        (matched_identity & ~(name_matches & date_matches)).sum()
    )

    extra_identity_columns = {"Name", "Release date"}
    metadata_for_join = source_metadata.drop(
        columns=list(extra_identity_columns),
    )
    joined = eligible.merge(
        metadata_for_join,
        on="AppID",
        how="left",
        validate="one_to_one",
        indicator="_metadata_match",
    )
    unmatched = int(joined["_metadata_match"].eq("left_only").sum())
    merged_row_count = len(joined)
    unique_joined_ids = int(joined["AppID"].nunique())
    metadata_columns = [
        column for column in source_metadata.columns if column != "AppID"
    ]
    metadata_missing_cells = int(joined[metadata_columns].isna().sum().sum())
    metadata_rows_not_in_targets = int(
        (~source_metadata["AppID"].isin(eligible["AppID"])).sum()
    )

    join_rows = [
        _summary_row("join_type", "left", "Eligible targets are the left table."),
        _summary_row("eligible_target_rows_before_join", len(eligible)),
        _summary_row("eligible_target_columns_before_join", eligible.shape[1]),
        _summary_row("metadata_rows_before_join", len(source_metadata)),
        _summary_row("metadata_columns_before_join", source_metadata.shape[1]),
        _summary_row("metadata_duplicate_appid_rows", metadata_duplicate_rows),
        _summary_row("target_duplicate_appid_rows", target_duplicate_rows),
        _summary_row("joined_rows", merged_row_count),
        _summary_row("joined_columns", joined.shape[1] - 1),
        _summary_row("unique_joined_appids", unique_joined_ids),
        _summary_row("unmatched_eligible_records", unmatched),
        _summary_row(
            "metadata_rows_not_in_target_population",
            metadata_rows_not_in_targets,
        ),
        _summary_row("metadata_missing_cells_after_join", metadata_missing_cells),
        _summary_row(
            "target_name_or_release_date_mismatches",
            identity_mismatches,
            "Compares copied identity fields with Dataset 1.",
        ),
    ]

    joined = joined.drop(columns="_metadata_match")
    return joined, pd.DataFrame(join_rows)


def load_eda_dataset(
    games_path: Optional[Union[str, Path]] = None,
    targets_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load corrected Dataset 1 and join it to the saved eligible targets."""
    metadata = load_games(games_path)
    target_path = Path(targets_path) if targets_path else TARGETS_PATH
    targets = pd.read_csv(target_path)
    return join_eligible_targets(metadata, targets)


def _parse_list_cell(
    value: object,
    bracketed_list: Optional[bool] = None,
) -> Tuple[List[str], bool]:
    """Parse a language list or comma-separated field without losing values."""
    if pd.isna(value):
        return [], False

    text = str(value).strip()
    if not text:
        return [], False
    if text == "[]":
        return [], False
    should_parse_brackets = (
        text.startswith("[") and len(text) > 1 and text[1] in "'\""
        if bracketed_list is None
        else bracketed_list
    )
    if should_parse_brackets and text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.endswith("]"):
                contents = text[1:-1].strip()
                parts = re.split(r",\s*(?=['\"])", contents)
                items = []
                for part in parts:
                    item = part.strip()
                    if len(item) >= 2 and item[0] == item[-1] and item[0] in "'\"":
                        item = item[1:-1]
                    elif item.startswith(("'", '"')):
                        item = item[1:]
                    elif item.endswith(("'", '"')):
                        item = item[:-1]
                    if item.strip():
                        items.append(item.strip())
                if items:
                    return items, True
            return [text], True
        if isinstance(parsed, (list, tuple)):
            return [
                str(item).strip()
                for item in parsed
                if str(item).strip()
            ], False
        return [text], True

    return [item.strip() for item in text.split(",") if item.strip()], False


def parse_list_items(
    value: object,
    field: Optional[str] = None,
) -> List[str]:
    """Return the items in a list-valued metadata cell."""
    bracketed = (
        field in BRACKETED_LIST_FIELDS
        if field is not None
        else None
    )
    return _parse_list_cell(value, bracketed)[0]


def calculate_target_distribution(targets: pd.Series) -> pd.DataFrame:
    """Calculate raw-target descriptive statistics without transforming it."""
    values = pd.to_numeric(targets, errors="coerce")
    valid = values.notna() & np.isfinite(values)
    clean = values.loc[valid]
    if clean.empty:
        raise ValueError("No finite target values are available for EDA.")

    quantiles = clean.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    zero_count = int(clean.eq(0).sum())
    metrics = [
        ("count", int(clean.size)),
        ("mean", float(clean.mean())),
        ("median", float(clean.median())),
        ("standard_deviation", float(clean.std())),
        ("minimum", float(clean.min())),
        ("25th_percentile", float(quantiles.loc[0.25])),
        ("median_quantile", float(quantiles.loc[0.50])),
        ("75th_percentile", float(quantiles.loc[0.75])),
        ("90th_percentile", float(quantiles.loc[0.90])),
        ("95th_percentile", float(quantiles.loc[0.95])),
        ("99th_percentile", float(quantiles.loc[0.99])),
        ("maximum", float(clean.max())),
        ("skewness", float(clean.skew())),
        ("zero_target_count", zero_count),
        ("zero_target_percent", float(100 * zero_count / clean.size)),
        ("positive_target_count", int(clean.gt(0).sum())),
        ("positive_target_percent", float(100 * clean.gt(0).mean())),
        (
            "mean_to_median_ratio",
            float(clean.mean() / clean.median())
            if clean.median() != 0
            else np.nan,
        ),
        ("non_finite_or_missing_values", int((~valid).sum())),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def calculate_iqr_outliers(
    data: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Count Tukey IQR flags; this function never removes observations."""
    rows = []
    for column in columns:
        if column not in data.columns:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        values = values.loc[values.notna() & np.isfinite(values)]
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        lower_count = int(values.lt(lower).sum())
        upper_count = int(values.gt(upper).sum())
        rows.append({
            "field": column,
            "count": int(values.size),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "lower_flag_count": lower_count,
            "upper_flag_count": upper_count,
            "total_flag_count": lower_count + upper_count,
            "flag_percent": 100 * (lower_count + upper_count) / values.size,
            "zero_iqr": iqr == 0,
            "decision": "Flag for inspection only; keep valid observations.",
        })
    return pd.DataFrame(rows)


def _classification_for_field(field: str) -> Tuple[str, str, str]:
    """Return the prediction-time class, reason, and evidence still needed."""
    if field == "target_month":
        return (
            "Target-construction metadata / not a feature",
            "It identifies the month used to construct the outcome.",
            "Do not include as a model input.",
        )
    if field == TARGET_COLUMN:
        return (
            "Outcome / not a feature",
            "This is the value the future model would predict.",
            "Do not include as a model input.",
        )
    if field in IDENTIFIER_FIELDS:
        return (
            "Join key / not a feature",
            IDENTIFIER_FIELDS[field],
            "No model use; retain only for joining and record tracking.",
        )
    if field in DISPLAY_ONLY_FIELDS:
        return (
            "C — descriptive/display-only",
            DISPLAY_ONLY_FIELDS[field],
            "No historical availability evidence is needed because it is not a feature.",
        )
    if field in FORBIDDEN_FIELD_REASONS:
        return (
            "A — forbidden",
            FORBIDDEN_FIELD_REASONS[field],
            "Exclude from all prediction inputs and target-guidance correlations.",
        )
    return (
        "B — potentially useful; verify historical availability",
        POTENTIAL_FIELD_NOTES.get(
            field,
            "This is current metadata; availability and values at prediction time are unverified.",
        ),
        (
            "Obtain a timestamped, pre-launch store/API snapshot or an independently "
            "archived launch-era record for this AppID."
        ),
    )


def build_feature_availability_register(
    columns: Iterable[str],
) -> pd.DataFrame:
    """Classify metadata fields without approving any current snapshot field."""
    rows = []
    for field in columns:
        category, reason, evidence = _classification_for_field(field)
        rows.append({
            "field": field,
            "classification": category,
            "reason": reason,
            "evidence_needed": evidence,
        })
    rows.extend([
        {
            "field": "target_month",
            "classification": "Target-construction metadata / not a feature",
            "reason": "It identifies the month used to construct the outcome.",
            "evidence_needed": "Do not include as a model input.",
        },
        {
            "field": TARGET_COLUMN,
            "classification": "Outcome / not a feature",
            "reason": "This is the value the future model would predict.",
            "evidence_needed": "Do not include as a model input.",
        },
        {
            "field": "Post-launch player activity",
            "classification": "A — forbidden",
            "reason": "Historical player activity is a post-launch outcome.",
            "evidence_needed": "Do not include as a model input.",
        },
        {
            "field": "Post-launch patch notes",
            "classification": "A — forbidden",
            "reason": "Patch notes describe post-launch update activity.",
            "evidence_needed": "Keep outside the prediction feature dataset.",
        },
    ])
    return pd.DataFrame(rows)


def _field_type(field: str, series: pd.Series) -> str:
    if field == "target_month":
        return "target-construction month"
    if field == TARGET_COLUMN:
        return "numeric target"
    if field == "AppID":
        return "identifier"
    if field == "Name":
        return "text; display-only"
    if field == "Release date":
        return "date stored as text"
    if field in LIST_FIELDS:
        return "multi-valued text/list"
    if field == "Movies":
        return "media/list field; all values are missing"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        if field in ("Required age", "Discount", "DLC count"):
            return "numeric; discrete/ordinal or count"
        return "numeric"
    return "text/categorical"


def _empty_list_count(series: pd.Series, field: str) -> int:
    empty_count = 0
    for value in series.dropna():
        items, _ = _parse_list_cell(
            value,
            field in BRACKETED_LIST_FIELDS,
        )
        if not items:
            empty_count += 1
    return empty_count


def _build_metadata_quality(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    missing_rows = []
    quality_rows = []
    for field in data.columns:
        series = data[field]
        missing_count = int(series.isna().sum())
        nonmissing = series.dropna()
        unique_count = int(nonmissing.nunique(dropna=True))
        empty_strings = 0
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            empty_strings = int(
                series.astype("string").str.strip().eq("").fillna(False).sum()
            )
        empty_lists = (
            _empty_list_count(series, field)
            if field in LIST_FIELDS
            else 0
        )
        category, reason, evidence = _classification_for_field(field)

        missing_rows.append({
            "field": field,
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_percent": 100 * missing_count / len(data) if len(data) else 0,
            "empty_string_count": empty_strings,
            "explicit_empty_list_count": empty_lists,
        })
        quality_rows.append({
            "field": field,
            "data_type": _field_type(field, series),
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_percent": 100 * missing_count / len(data) if len(data) else 0,
            "unique_nonmissing_values": unique_count,
            "empty_string_count": empty_strings,
            "explicit_empty_list_count": empty_lists,
            "availability_classification": category,
            "interpretation": reason,
            "historical_evidence_needed": evidence,
        })
    return pd.DataFrame(quality_rows), pd.DataFrame(missing_rows)


def _add_descriptive_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Create temporary grouping variables for EDA, not saved model features."""
    analysis = data.copy()
    analysis["_release_date_parsed"] = pd.to_datetime(
        analysis["Release date"].astype("string").str.strip(),
        format="%b %d, %Y",
        errors="coerce",
    )
    analysis["Release year"] = analysis["_release_date_parsed"].dt.year
    analysis["Release month"] = analysis["_release_date_parsed"].dt.month
    for field, output in (
        ("Developers", "Developer count"),
        ("Publishers", "Publisher count"),
    ):
        analysis[output] = analysis[field].apply(
            lambda value: (
                np.nan
                if pd.isna(value)
                else len(set(parse_list_items(value, field)))
            )
        )
    return analysis


def _numeric_summary(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in analysis.columns:
        if field == "AppID" or pd.api.types.is_bool_dtype(analysis[field]):
            continue
        if not pd.api.types.is_numeric_dtype(analysis[field]):
            continue
        values = pd.to_numeric(analysis[field], errors="coerce")
        finite = values.loc[values.notna() & np.isfinite(values)]
        category, reason, _ = _classification_for_field(field)
        row = {
            "field": field,
            "availability_classification": category,
            "interpretation": reason,
            "finite_count": int(finite.size),
            "missing_or_non_finite_count": int(len(analysis) - finite.size),
            "mean": finite.mean() if finite.size else np.nan,
            "standard_deviation": finite.std() if finite.size else np.nan,
            "minimum": finite.min() if finite.size else np.nan,
            "25th_percentile": finite.quantile(0.25) if finite.size else np.nan,
            "median": finite.median() if finite.size else np.nan,
            "75th_percentile": finite.quantile(0.75) if finite.size else np.nan,
            "90th_percentile": finite.quantile(0.90) if finite.size else np.nan,
            "99th_percentile": finite.quantile(0.99) if finite.size else np.nan,
            "maximum": finite.max() if finite.size else np.nan,
            "skewness": finite.skew() if finite.size else np.nan,
            "zero_count": int(finite.eq(0).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _frequency_rows(
    column: str,
    values: pd.Series,
    availability: str,
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    counts = values.value_counts(dropna=False)
    if limit is not None:
        counts = counts.head(limit)
    total = len(values)
    return [
        {
            "field": column,
            "value": "Missing" if pd.isna(value) else str(value),
            "count": int(count),
            "percent_of_eligible_games": (
                100 * int(count) / total if total else 0
            ),
            "availability_classification": availability,
        }
        for value, count in counts.items()
    ]


def _build_categorical_frequencies(
    analysis: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    for field in PLATFORM_FIELDS:
        if field in analysis:
            category, _, _ = _classification_for_field(field)
            rows.extend(
                _frequency_rows(field, analysis[field], category)
            )

    if "Required age" in analysis:
        rows.extend(
            _frequency_rows(
                "Required age",
                analysis["Required age"],
                _classification_for_field("Required age")[0],
            )
        )
    rows.extend(
        _frequency_rows(
            "Release year",
            analysis["Release year"],
            _classification_for_field("Release date")[0],
        )
    )
    rows.extend(
        _frequency_rows(
            "Release month",
            analysis["Release month"],
            _classification_for_field("Release date")[0],
        )
    )

    list_frequency_rows: List[Dict[str, object]] = []
    list_summary_rows = []
    for field in LIST_FIELDS:
        if field not in analysis:
            continue
        parsed_cells = analysis[field].apply(
            lambda value: _parse_list_cell(
                value,
                field in BRACKETED_LIST_FIELDS,
            )
        )
        item_lists = parsed_cells.apply(lambda result: list(dict.fromkeys(result[0])))
        parse_errors = int(parsed_cells.apply(lambda result: result[1]).sum())
        nonmissing_mask = analysis[field].notna()
        lengths = item_lists.loc[nonmissing_mask].apply(len)
        flattened = [
            item
            for items in item_lists
            for item in items
        ]
        item_counts = pd.Series(flattened, dtype="string").value_counts()
        list_summary_rows.append({
            "field": field,
            "nonmissing_cells": int(nonmissing_mask.sum()),
            "missing_cells": int(analysis[field].isna().sum()),
            "explicit_empty_lists": _empty_list_count(analysis[field], field),
            "cells_with_multiple_items": int(lengths.gt(1).sum()),
            "mean_items_per_nonmissing_cell": (
                float(lengths.mean()) if not lengths.empty else np.nan
            ),
            "median_items_per_nonmissing_cell": (
                float(lengths.median()) if not lengths.empty else np.nan
            ),
            "maximum_items_in_a_cell": (
                int(lengths.max()) if not lengths.empty else 0
            ),
            "distinct_items": int(item_counts.size),
            "items_used_once": int(item_counts.eq(1).sum()),
            "nonliteral_list_fallback_cells": parse_errors,
            "parser_note": (
                "Language lists use literal parsing with a quoted-item "
                "fallback; other list fields use comma separators."
            ),
        })
        if field in FREQUENCY_LIST_FIELDS:
            category, _, _ = _classification_for_field(field)
            for item, count in item_counts.head(25).items():
                list_frequency_rows.append({
                    "field": field,
                    "item": str(item),
                    "game_count": int(count),
                    "percent_of_eligible_games": (
                        100 * int(count) / len(analysis) if len(analysis) else 0
                    ),
                    "availability_classification": category,
                    "interpretation": (
                        "A game may contain several items; frequencies overlap."
                    ),
                })

    return (
        pd.DataFrame(rows),
        pd.DataFrame(list_summary_rows),
        pd.DataFrame(list_frequency_rows),
    )


def _build_suspicious_values(data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_rows(field: str, mask: pd.Series, reason: str) -> None:
        if not mask.any():
            return
        columns = ["AppID", "Name", field]
        selected = data.loc[mask, [column for column in columns if column in data]]
        for record in selected.itertuples(index=False, name=None):
            record_fields = [column for column in columns if column in data]
            row = dict(zip(record_fields, record))
            rows.append({
                "AppID": row.get("AppID"),
                "Name": row.get("Name"),
                "field": field,
                "value": row.get(field),
                "reason": reason,
            })

    if "Release date" in data:
        parsed = pd.to_datetime(
            data["Release date"].astype("string").str.strip(),
            format="%b %d, %Y",
            errors="coerce",
        )
        add_rows(
            "Release date",
            parsed.isna(),
            "Release date could not be parsed using the source format.",
        )

    numeric_rules = {
        "Price": (lambda values: values.lt(0), "Negative price."),
        "Required age": (
            lambda values: values.lt(0) | values.gt(21),
            "Age rating is outside the documented 0-21 range.",
        ),
        "Discount": (
            lambda values: values.lt(0) | values.gt(100),
            "Discount is outside the 0-100 percent range.",
        ),
    }
    for field in NONNEGATIVE_COUNT_FIELDS:
        numeric_rules[field] = (
            lambda values: values.lt(0),
            "A count or score is negative.",
        )
    numeric_fields = list(numeric_rules)
    numeric_fields.extend(
        field
        for field in data.columns
        if field not in numeric_rules
        and pd.api.types.is_numeric_dtype(data[field])
        and not pd.api.types.is_bool_dtype(data[field])
    )
    for field in numeric_fields:
        if field not in data:
            continue
        values = pd.to_numeric(data[field], errors="coerce")
        parse_failure = data[field].notna() & values.isna()
        non_finite = values.notna() & ~np.isfinite(values)
        add_rows(
            field,
            parse_failure | non_finite,
            "Numeric value is malformed or non-finite.",
        )
        if field in numeric_rules:
            rule, reason = numeric_rules[field]
            add_rows(field, values.notna() & rule(values), reason)

    for field in PLATFORM_FIELDS:
        if field in data:
            allowed = data[field].isin([True, False]) | data[field].isna()
            add_rows(
                field,
                ~allowed,
                "Platform support is not recorded as a boolean.",
            )

    return pd.DataFrame(
        rows,
        columns=["AppID", "Name", "field", "value", "reason"],
    )


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm's family-wise correction to a small list of p-values."""
    if not p_values:
        return []
    ordered = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = [1.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)
    for rank, original_index in enumerate(ordered):
        candidate = (count - rank) * float(p_values[original_index])
        running_max = max(running_max, candidate)
        adjusted[int(original_index)] = min(1.0, running_max)
    return adjusted


def _spearman_associations(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in POTENTIAL_NUMERIC_FIELDS:
        if field not in analysis:
            continue
        pair = pd.DataFrame({
            "feature": pd.to_numeric(analysis[field], errors="coerce"),
            "target": pd.to_numeric(analysis[TARGET_COLUMN], errors="coerce"),
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 3 or pair["feature"].nunique() < 2:
            rho = np.nan
            p_value = np.nan
        else:
            test = stats.spearmanr(
                pair["feature"],
                pair["target"],
                alternative="two-sided",
            )
            rho = float(test.statistic)
            p_value = float(test.pvalue)
        rows.append({
            "field": field,
            "n_complete_pairs": len(pair),
            "spearman_rho": rho,
            "p_value_two_sided": p_value,
            "availability_classification": (
                "B — potentially useful; verify historical availability"
            ),
            "interpretation": (
                "Exploratory association only; not causal and not feature approval."
            ),
        })
    results = pd.DataFrame(rows)
    if not results.empty:
        valid = results["p_value_two_sided"].notna()
        results["p_value_holm_adjusted"] = np.nan
        results.loc[valid, "p_value_holm_adjusted"] = _holm_adjust(
            results.loc[valid, "p_value_two_sided"].tolist()
        )
    return results


def _group_target_summary(
    group_field: str,
    group_value: str,
    values: pd.Series,
) -> Dict[str, object]:
    targets = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "group_field": group_field,
        "group_value": group_value,
        "game_count": int(targets.size),
        "target_mean": float(targets.mean()) if targets.size else np.nan,
        "target_median": float(targets.median()) if targets.size else np.nan,
        "target_q1": float(targets.quantile(0.25)) if targets.size else np.nan,
        "target_q3": float(targets.quantile(0.75)) if targets.size else np.nan,
    }


def _build_group_target_summaries(
    analysis: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    platform_rows = []
    for field in PLATFORM_FIELDS:
        if field not in analysis:
            continue
        for support_value in (True, False):
            mask = analysis[field].eq(support_value)
            row = _group_target_summary(
                field,
                str(support_value),
                analysis.loc[mask, TARGET_COLUMN],
            )
            row["share_of_eligible_games_percent"] = (
                100 * row["game_count"] / len(analysis) if len(analysis) else 0
            )
            platform_rows.append(row)

    age_rows = []
    if "Required age" in analysis:
        for age, group in analysis.groupby("Required age", dropna=False):
            age_rows.append(_group_target_summary(
                "Required age",
                "Missing" if pd.isna(age) else str(age),
                group[TARGET_COLUMN],
            ))

    list_group_rows = []
    for field in ("Genres", "Categories"):
        tokens_by_game = analysis[field].apply(
            lambda value: list(dict.fromkeys(parse_list_items(value, field)))
        )
        token_counts: Dict[str, int] = {}
        for tokens in tokens_by_game:
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
        top_tokens = sorted(
            token_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:15]
        for token, count in top_tokens:
            mask = tokens_by_game.apply(lambda tokens: token in tokens)
            row = _group_target_summary(
                field,
                token,
                analysis.loc[mask, TARGET_COLUMN],
            )
            row["game_count"] = count
            row["overlapping_group"] = True
            list_group_rows.append(row)

    release_year_rows = []
    year_counts = analysis["Release year"].value_counts().sort_index()
    for year, count in year_counts.items():
        if count < 30:
            continue
        mask = analysis["Release year"].eq(year)
        row = _group_target_summary(
            "Release year",
            str(int(year)),
            analysis.loc[mask, TARGET_COLUMN],
        )
        release_year_rows.append(row)

    release_month_rows = []
    for month, group in analysis.groupby("Release month", dropna=False):
        release_month_rows.append(_group_target_summary(
            "Release month",
            "Missing" if pd.isna(month) else str(int(month)),
            group[TARGET_COLUMN],
        ))

    return (
        pd.DataFrame(platform_rows),
        pd.DataFrame(age_rows),
        pd.DataFrame(list_group_rows),
        pd.DataFrame(release_year_rows + release_month_rows),
    )


def _price_group_test(analysis: pd.DataFrame) -> pd.DataFrame:
    """Compare targets by current zero vs positive price, not launch price."""
    price = pd.to_numeric(analysis["Price"], errors="coerce")
    target = pd.to_numeric(analysis[TARGET_COLUMN], errors="coerce")
    valid = price.notna() & target.notna() & np.isfinite(price) & np.isfinite(target)
    free_price = target.loc[valid & price.eq(0)]
    positive_price = target.loc[valid & price.gt(0)]

    record = {
        "test": "Mann-Whitney U, two-sided",
        "group_1": "Current listed Price = 0",
        "group_2": "Current listed Price > 0",
        "n_group_1": int(free_price.size),
        "n_group_2": int(positive_price.size),
        "median_target_group_1": (
            float(free_price.median()) if not free_price.empty else np.nan
        ),
        "median_target_group_2": (
            float(positive_price.median()) if not positive_price.empty else np.nan
        ),
        "null_hypothesis": "The two independent groups have the same target distribution.",
        "alternative_hypothesis": "The target distributions differ.",
        "assumption_note": (
            "Games are independent units; rank test is used for skew and ties. "
            "A significant result is not automatically a median difference."
        ),
        "availability_warning": (
            "Price is a current snapshot field, not verified launch-time price."
        ),
    }
    if min(record["n_group_1"], record["n_group_2"]) < 2:
        record.update({
            "u_statistic": np.nan,
            "p_value_two_sided": np.nan,
            "probability_group_1_target_higher": np.nan,
            "rank_biserial_effect": np.nan,
            "test_status": "Not tested: at least two observations are required per group.",
        })
    else:
        test = stats.mannwhitneyu(
            free_price,
            positive_price,
            alternative="two-sided",
            method="asymptotic",
        )
        probability = float(
            test.statistic / (free_price.size * positive_price.size)
        )
        record.update({
            "u_statistic": float(test.statistic),
            "p_value_two_sided": float(test.pvalue),
            "probability_group_1_target_higher": probability,
            "rank_biserial_effect": 2 * probability - 1,
            "test_status": "Completed; asymptotic p-value with tie correction.",
        })
    return pd.DataFrame([record])


def _build_correlation_matrix(analysis: pd.DataFrame) -> pd.DataFrame:
    columns = [
        TARGET_COLUMN,
        *[field for field in POTENTIAL_NUMERIC_FIELDS if field in analysis],
    ]
    numeric = analysis[columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    return numeric.corr(method="spearman", min_periods=3)


def build_eda_tables(
    data: pd.DataFrame,
    join_validation: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Build analysis tables while leaving the joined population unchanged."""
    if TARGET_COLUMN not in data:
        raise ValueError(f"Joined EDA data must contain {TARGET_COLUMN!r}.")
    if data["AppID"].duplicated().any():
        raise ValueError("EDA population contains duplicate AppIDs.")
    target_values = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    invalid_target = (
        target_values.isna()
        | ~np.isfinite(target_values)
        | target_values.lt(0)
    )
    if invalid_target.any():
        raise ValueError(
            f"The EDA population contains {int(invalid_target.sum())} invalid "
            "targets. No rows were dropped."
        )
    analysis = _add_descriptive_columns(data)
    quality, missingness = _build_metadata_quality(data)
    suspicious_values = _build_suspicious_values(data)
    suspicious_counts = suspicious_values["field"].value_counts()
    quality["suspicious_record_count"] = (
        quality["field"].map(suspicious_counts).fillna(0).astype("int64")
    )
    frequencies, list_summary, item_frequencies = _build_categorical_frequencies(
        analysis
    )
    platform, age, list_groups, combined_release_groups = (
        _build_group_target_summaries(analysis)
    )
    release_year_groups = combined_release_groups.loc[
        combined_release_groups["group_field"].eq("Release year")
    ].copy()
    release_month_groups = combined_release_groups.loc[
        combined_release_groups["group_field"].eq("Release month")
    ].copy()

    target_values = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    target_extremes = data.loc[
        target_values.nlargest(min(10, len(target_values))).index,
        ["AppID", "Name", "Release date", "target_month", TARGET_COLUMN],
    ].copy()
    target_extremes.insert(0, "extreme_field", TARGET_COLUMN)
    price_extremes = data.loc[
        pd.to_numeric(data["Price"], errors="coerce").nlargest(
            min(10, data["Price"].notna().sum())
        ).index,
        ["AppID", "Name", "Price"],
    ].copy()
    price_extremes = price_extremes.rename(columns={"Price": "extreme_value"})
    target_extremes = target_extremes.rename(
        columns={TARGET_COLUMN: "extreme_value"}
    )
    target_extremes["extreme_field"] = TARGET_COLUMN
    price_extremes.insert(0, "extreme_field", "Price")
    price_extremes["Release date"] = ""
    price_extremes["target_month"] = ""
    price_extremes["target_avg_ccu"] = np.nan
    extreme_observations = pd.concat(
        [
            target_extremes[
                [
                    "extreme_field", "AppID", "Name", "Release date",
                    "target_month", "extreme_value",
                ]
            ],
            price_extremes[
                [
                    "extreme_field", "AppID", "Name", "Release date",
                    "target_month", "extreme_value",
                ]
            ],
        ],
        ignore_index=True,
    )

    register = build_feature_availability_register(
        [column for column in data.columns if column not in {
            "target_month", TARGET_COLUMN
        }]
    )
    iqr_summary = calculate_iqr_outliers(
        analysis,
        [
            TARGET_COLUMN,
            "Price",
            "Required age",
            "Developer count",
            "Publisher count",
        ],
    )
    associations = _spearman_associations(analysis)

    return {
        "join_validation": join_validation,
        "target_distribution": calculate_target_distribution(data[TARGET_COLUMN]),
        "metadata_field_quality": quality,
        "missing_values": missingness,
        "release_date_summary": pd.DataFrame([{
            "valid_release_dates": int(analysis["_release_date_parsed"].notna().sum()),
            "unparseable_release_dates": int(analysis["_release_date_parsed"].isna().sum()),
            "earliest_release_date": analysis["_release_date_parsed"].min(),
            "latest_release_date": analysis["_release_date_parsed"].max(),
            "unique_release_years": int(analysis["Release year"].nunique()),
            "unique_release_months": int(analysis["Release month"].nunique()),
            "automatic_future_release_cutoff_applied": False,
        }]),
        "numeric_summary": _numeric_summary(analysis),
        "categorical_frequencies": frequencies,
        "list_field_summary": list_summary,
        "list_item_frequencies": item_frequencies,
        "iqr_outlier_summary": iqr_summary,
        "suspicious_values": suspicious_values,
        "extreme_observations": extreme_observations,
        "spearman_associations": associations,
        "spearman_correlation_matrix": _build_correlation_matrix(analysis),
        "platform_target_summary": platform,
        "required_age_target_summary": age,
        "list_group_target_summary": list_groups,
        "release_year_target_summary": release_year_groups,
        "release_month_target_summary": release_month_groups,
        "price_group_test": _price_group_test(analysis),
        "feature_availability_register": register,
    }


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def create_eda_figures(
    data: pd.DataFrame,
    tables: Dict[str, pd.DataFrame],
    output_dir: Union[str, Path] = FIGURES_DIR,
) -> List[Path]:
    """Create readable target and metadata figures, saving each one."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_paths: List[Path] = []

    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").dropna()
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(target, bins=60, color="steelblue", edgecolor="white")
    axis.set_title("First-following-month average CCU (raw values)")
    axis.set_xlabel("Average concurrent players (CCU)")
    axis.set_ylabel("Number of games")
    path = destination / "target_histogram_raw.png"
    _save_figure(figure, path)
    output_paths.append(path)

    figure, axis = plt.subplots(figsize=(5, 6))
    axis.boxplot(target, vert=True, showfliers=False, patch_artist=True,
                 boxprops={"facecolor": "lightsteelblue"})
    axis.set_yscale("symlog", linthresh=10)
    axis.set_title("Raw target boxplot (outlier markers hidden)")
    axis.set_ylabel("Average concurrent players (CCU; raw values)")
    path = destination / "target_boxplot_raw.png"
    _save_figure(figure, path)
    output_paths.append(path)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(np.log1p(target), bins=60, color="darkorange", edgecolor="white")
    axis.set_title("Diagnostic distribution of log1p(target_avg_ccu)")
    axis.set_xlabel("log(1 + average concurrent players)")
    axis.set_ylabel("Number of games")
    path = destination / "target_histogram_log1p.png"
    _save_figure(figure, path)
    output_paths.append(path)

    missing = tables["missing_values"].query("missing_count > 0").nlargest(
        15, "missing_percent"
    ).sort_values("missing_percent")
    if not missing.empty:
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.barh(missing["field"], missing["missing_percent"], color="slategray")
        axis.set_title("Metadata fields with the most missing values")
        axis.set_xlabel("Eligible games with missing value (%)")
        axis.set_ylabel("Dataset 1 field")
        path = destination / "metadata_missingness_top15.png"
        _save_figure(figure, path)
        output_paths.append(path)

    price = pd.to_numeric(data["Price"], errors="coerce").dropna()
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(price, bins=50, color="seagreen", edgecolor="white")
    axis.set_title("Current listed price in the eligible population")
    axis.set_xlabel("Price (US dollars, as documented in the midterm source)")
    axis.set_ylabel("Number of games")
    path = destination / "price_histogram_raw.png"
    _save_figure(figure, path)
    output_paths.append(path)

    age_counts = tables["categorical_frequencies"].loc[
        tables["categorical_frequencies"]["field"].eq("Required age")
    ].copy()
    if not age_counts.empty:
        age_counts["sort_value"] = pd.to_numeric(
            age_counts["value"], errors="coerce"
        )
        age_counts = age_counts.sort_values("sort_value")
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar(age_counts["value"], age_counts["count"], color="mediumpurple")
        axis.set_title("Required-age values in the eligible population")
        axis.set_xlabel("Required age (years)")
        axis.set_ylabel("Number of games")
        path = destination / "required_age_frequency.png"
        _save_figure(figure, path)
        output_paths.append(path)

    release_years = tables["categorical_frequencies"].loc[
        tables["categorical_frequencies"]["field"].eq("Release year")
    ].copy()
    release_years["sort_value"] = pd.to_numeric(
        release_years["value"], errors="coerce"
    )
    release_years = release_years.sort_values("sort_value")
    if not release_years.empty:
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.bar(release_years["value"], release_years["count"], color="cornflowerblue")
        axis.set_title("Eligible games by listed release year")
        axis.set_xlabel("Listed release year")
        axis.set_ylabel("Number of games")
        axis.tick_params(axis="x", rotation=45)
        path = destination / "release_year_frequency.png"
        _save_figure(figure, path)
        output_paths.append(path)

    for field, filename in (
        ("Genres", "top_genres.png"),
        ("Categories", "top_categories.png"),
    ):
        item_counts = tables["list_item_frequencies"].loc[
            tables["list_item_frequencies"]["field"].eq(field)
        ].head(15).sort_values("game_count")
        if item_counts.empty:
            continue
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.barh(item_counts["item"], item_counts["game_count"], color="teal")
        axis.set_title(f"Most common {field.lower()} (top 15)")
        axis.set_xlabel("Number of games listing this item")
        axis.set_ylabel(field)
        path = destination / filename
        _save_figure(figure, path)
        output_paths.append(path)

    for field, filename in (
        ("Genres", "genre_target_medians.png"),
        ("Categories", "category_target_medians.png"),
    ):
        groups = tables["list_group_target_summary"].loc[
            tables["list_group_target_summary"]["group_field"].eq(field)
        ].nlargest(10, "game_count").sort_values("target_median")
        if groups.empty:
            continue
        labels = [
            f"{row.group_value} (n={int(row.game_count)})"
            for row in groups.itertuples(index=False)
        ]
        figure, axis = plt.subplots(figsize=(10, 6))
        axis.barh(labels, groups["target_median"], color="darkcyan")
        axis.set_xscale("symlog", linthresh=10)
        axis.set_title(
            f"Descriptive target medians for common {field.lower()} labels"
        )
        axis.set_xlabel("Median raw target CCU (symlog display scale)")
        axis.set_ylabel(f"{field} (groups overlap)")
        path = destination / filename
        _save_figure(figure, path)
        output_paths.append(path)

    platform_summary = tables["platform_target_summary"]
    if not platform_summary.empty:
        figure, axis = plt.subplots(figsize=(8, 5))
        for x_position, field in enumerate(PLATFORM_FIELDS):
            rows = platform_summary.loc[
                platform_summary["group_field"].eq(field)
                & platform_summary["group_value"].eq("True")
            ]
            if rows.empty:
                continue
            row = rows.iloc[0]
            axis.scatter(
                x_position,
                row["target_median"],
                s=45 + min(row["game_count"], 4000) / 30,
                label=f"{field}: n={int(row['game_count'])}",
            )
        axis.set_xticks(range(len(PLATFORM_FIELDS)), PLATFORM_FIELDS)
        axis.set_yscale("symlog", linthresh=10)
        axis.set_title("Median target by current platform support (supported group)")
        axis.set_xlabel("Current platform support field")
        axis.set_ylabel("Median raw target CCU (symlog display scale)")
        path = destination / "platform_support_target_medians.png"
        _save_figure(figure, path)
        output_paths.append(path)

    price_values = pd.to_numeric(data["Price"], errors="coerce")
    target_values = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    zero_price_targets = target_values.loc[price_values.eq(0)].dropna()
    positive_price_targets = target_values.loc[price_values.gt(0)].dropna()
    if not zero_price_targets.empty and not positive_price_targets.empty:
        figure, axis = plt.subplots(figsize=(7, 5))
        axis.boxplot(
            [zero_price_targets, positive_price_targets],
            showfliers=False,
        )
        axis.set_xticks(
            [1, 2],
            [
                f"Price = 0\nn={len(zero_price_targets):,}",
                f"Price > 0\nn={len(positive_price_targets):,}",
            ],
        )
        axis.set_yscale("symlog", linthresh=10)
        axis.set_title("Target by current listed price group (raw target)")
        axis.set_ylabel("Average concurrent players (CCU; symlog display scale)")
        path = destination / "price_group_target_boxplot.png"
        _save_figure(figure, path)
        output_paths.append(path)

    correlation_matrix = tables["spearman_correlation_matrix"]
    if not correlation_matrix.empty:
        figure, axis = plt.subplots(figsize=(8, 7))
        image = axis.imshow(
            correlation_matrix.to_numpy(dtype=float),
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
        )
        axis.set_xticks(
            range(len(correlation_matrix.columns)),
            correlation_matrix.columns,
            rotation=45,
            ha="right",
        )
        axis.set_yticks(range(len(correlation_matrix.index)), correlation_matrix.index)
        for row_index in range(len(correlation_matrix.index)):
            for column_index in range(len(correlation_matrix.columns)):
                value = correlation_matrix.iloc[row_index, column_index]
                if pd.notna(value):
                    axis.text(
                        column_index,
                        row_index,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
        figure.colorbar(image, ax=axis, label="Spearman rank correlation")
        axis.set_title("Exploratory correlations among eligible metadata candidates")
        path = destination / "spearman_correlation_heatmap.png"
        _save_figure(figure, path)
        output_paths.append(path)

    return output_paths


def _markdown_table(data: pd.DataFrame, max_rows: int = 20) -> str:
    """Format a small DataFrame as a Markdown table without extra dependencies."""
    if data.empty:
        return "_No rows._"
    selected = data.head(max_rows).copy()
    headers = [str(column) for column in selected.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in selected.iterrows():
        values = []
        for value in row:
            if pd.isna(value):
                text = "—"
            elif isinstance(value, (float, np.floating)):
                text = f"{value:,.4g}"
            else:
                text = str(value)
            values.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    if len(data) > max_rows:
        lines.append(f"\n_Showing {max_rows} of {len(data)} rows; see the CSV table for all results._")
    return "\n".join(lines)


def _metric_value(table: pd.DataFrame, metric: str) -> float:
    return float(table.loc[table["metric"].eq(metric), "value"].iloc[0])


def write_eda_report(
    data: pd.DataFrame,
    tables: Dict[str, pd.DataFrame],
    figure_paths: Sequence[Path],
    report_path: Union[str, Path] = REPORT_PATH,
) -> Path:
    """Write a plain-English EDA report from the saved analysis tables."""
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    target_stats = tables["target_distribution"]
    missingness = tables["missing_values"]
    target_count = int(_metric_value(target_stats, "count"))
    zero_count = int(_metric_value(target_stats, "zero_target_count"))
    zero_percent = _metric_value(target_stats, "zero_target_percent")
    mean_value = _metric_value(target_stats, "mean")
    median_value = _metric_value(target_stats, "median")
    skewness = _metric_value(target_stats, "skewness")
    ratio = _metric_value(target_stats, "mean_to_median_ratio")

    missing_top = missingness.loc[
        missingness["missing_count"].gt(0)
    ].sort_values("missing_percent", ascending=False).head(8)
    price_test = tables["price_group_test"].iloc[0]
    age_zero = tables["categorical_frequencies"].loc[
        tables["categorical_frequencies"]["field"].eq("Required age")
        & tables["categorical_frequencies"]["value"].eq("0"),
        "count",
    ]
    age_zero_count = int(age_zero.iloc[0]) if not age_zero.empty else 0
    age_zero_percent = 100 * age_zero_count / len(data) if len(data) else 0
    price_stats = tables["numeric_summary"].loc[
        tables["numeric_summary"]["field"].eq("Price")
    ].iloc[0]
    date_stats = tables["release_date_summary"].iloc[0]
    windows_unsupported = tables["categorical_frequencies"].loc[
        tables["categorical_frequencies"]["field"].eq("Windows")
        & tables["categorical_frequencies"]["value"].eq("False"),
        "count",
    ]
    windows_unsupported_count = (
        int(windows_unsupported.iloc[0]) if not windows_unsupported.empty else 0
    )
    suspicious_count = len(tables["suspicious_values"])
    list_fallback_count = int(
        tables["list_field_summary"]["nonliteral_list_fallback_cells"].sum()
    )
    suspicious_summary = (
        f"The explicit validity checks recorded {suspicious_count} suspicious metadata "
        "records; see `suspicious_values.csv`."
        if suspicious_count
        else "The explicit validity checks found no suspicious metadata records."
    )
    genre_group_summary = tables["list_group_target_summary"].loc[
        tables["list_group_target_summary"]["group_field"].eq("Genres")
    ].head(8)
    category_group_summary = tables["list_group_target_summary"].loc[
        tables["list_group_target_summary"]["group_field"].eq("Categories")
    ].head(8)
    target_extremes = tables["extreme_observations"].loc[
        tables["extreme_observations"]["extreme_field"].eq(TARGET_COLUMN),
        ["AppID", "Name", "target_month", "extreme_value"],
    ].head(5)
    join = tables["join_validation"]
    join_value = lambda name: join.loc[join["check"].eq(name), "value"].iloc[0]
    source_rows = int(join_value("metadata_rows_before_join"))
    unmatched = int(join_value("unmatched_eligible_records"))
    joined_rows = int(join_value("joined_rows"))
    unique_ids = int(join_value("unique_joined_appids"))
    numeric_assoc = tables["spearman_associations"].copy()
    numeric_assoc["abs_rho"] = numeric_assoc["spearman_rho"].abs()
    numeric_assoc = numeric_assoc.sort_values("abs_rho", ascending=False)

    class_groups = tables["feature_availability_register"].groupby(
        "classification"
    )["field"].apply(list)
    lines = [
        "# Steam Game Launch Advisor — EDA and Data Understanding",
        "",
        "## Scope and reproducibility",
        "",
        "This stage examines the approved first-following-calendar-month `avg_players` target "
        "(average concurrent users/players online, not unique players). "
        "It does not train a model, select features, transform or overwrite the target, "
        "or use Dataset 2 history as a predictor. Dataset 3 patch-note files were not loaded.",
        "",
        "Run from the project root:",
        "",
        "```powershell",
        "python -m src.launch_advisor.eda",
        "```",
        "",
        "The workflow uses pandas, NumPy, Matplotlib, and SciPy. It loads Dataset 1 with "
        "the existing corrected-header loader and reads the saved eligible target table.",
        "",
        "## Population integration",
        "",
        f"The left join retained **{joined_rows:,} rows** and **{unique_ids:,} unique AppIDs** "
        f"from the eligible-target table. Dataset 1 had {source_rows:,} metadata rows. "
        f"There were **{unmatched:,} eligible records without a metadata match**. The join "
        "uses one-to-one validation, and no eligible rows are discarded. Dataset 1 records "
        "outside the target population are not added. The joined file is an EDA table, not a "
        "prediction feature matrix.",
        "",
        _markdown_table(join),
        "",
        "## Target distribution",
        "",
        f"The raw target has **{target_count:,}** finite values. There are **{zero_count:,} "
        f"exact zeros ({zero_percent:.4f}%)**; zero is retained as a real observation. "
        f"The mean is **{mean_value:,.3f} CCU** and the median is **{median_value:,.3f} CCU** "
        f"(mean/median = {ratio:,.2f}). The mean is therefore pulled far above the typical "
        f"game by the long upper tail. The skewness coefficient is **{skewness:,.2f}**, "
        "which indicates extreme right skew. Steam popularity is uneven: most eligible "
        "games have low first-month CCU, while a small number have very large audiences.",
        "",
        _markdown_table(target_stats),
        "",
        "The largest observed target values include:",
        "",
        _markdown_table(target_extremes, max_rows=5),
        "",
        "The raw histogram uses the original CCU values. The boxplot also uses raw values "
        "but uses a symmetric-log display axis and hides individual outlier markers for "
        "readability; all records remain in the data. The `log1p` histogram is diagnostic "
        "only. Given the skew, `log1p` is worth comparing in a later modeling stage, but "
        "this EDA does not assume it will perform better or replace the raw target.",
        "",
        "![Raw target histogram](figures/target_histogram_raw.png)",
        "",
        "![Raw target boxplot](figures/target_boxplot_raw.png)",
        "",
        "![Diagnostic log1p target histogram](figures/target_histogram_log1p.png)",
        "",
        "## Metadata quality, types, and structure",
        "",
        f"The joined EDA table has {len(data):,} rows and {data.shape[1]} columns. "
        "The saved `metadata_field_quality.csv` reports each field's storage type, "
        "analysis type, missing count and percentage, unique-value count, and "
        "prediction-time classification. `missing_values.csv` distinguishes missing "
        "values from numeric zero and explicit empty lists. Nothing is imputed or removed.",
        "",
        "List-valued fields were inspected before counting. Genre, category, developer, "
        "publisher, tag, and screenshot cells use comma-separated text; language cells "
        "include Python-style bracketed lists such as `['English', 'French']` and `[]`. "
        "`[]` is treated as an explicit empty list, not as a missing value. Frequencies "
        "for multi-valued fields overlap because one game may list several items. "
        "High-cardinality developer, publisher, and tag distributions are limited to "
        "the top 25 items in saved frequency tables. Tag frequencies are descriptive "
        "only; Tags are forbidden in target associations and prediction inputs.",
        "",
        f"Release dates parse using the source format `%b %d, %Y`. There are "
        f"{int(missingness.loc[missingness['field'].eq('Release date'), 'missing_count'].iloc[0]):,} "
        "missing release dates in this eligible population. Release year and month are "
        "temporary descriptive groupings only; they are not added to the saved EDA table. "
        f"The eligible release-date range is {str(date_stats['earliest_release_date'])[:10]} "
        f"through {str(date_stats['latest_release_date'])[:10]}; no future-release cutoff "
        "was applied.",
        "",
        "### Fields with the most missing values",
        "",
        _markdown_table(
            missing_top[["field", "missing_count", "missing_percent", "dtype"]],
            max_rows=8,
        ),
        "",
        "Missingness may reflect how much store information is available or how an "
        "attribute was collected. Its mechanism is not established by this analysis; "
        "missing values are not automatically treated as random.",
        "",
        "### Numeric and categorical distributions",
        "",
        "The numeric summary table includes descriptive statistics for numeric source "
        "columns. Post-launch fields in that table are descriptive-only and are not "
        "included in target associations. Price is reported in the source's documented "
        "US-dollar units and is a current snapshot value; zero denotes a current zero-price "
        f"listing, not necessarily the launch price. Price has a median of "
        f"${price_stats['median']:,.2f} and a maximum of ${price_stats['maximum']:,.2f} "
        "in this population.",
        "",
        f"Required age is zero for {age_zero_count:,} games "
        f"({age_zero_percent:.2f}%). Zero is the recorded source value, not a missing "
        f"rating; this concentration also creates many tied ranks. Windows is unsupported "
        f"for only {windows_unsupported_count:,} eligible game(s), so a two-group platform "
        "test would be uninformative. Mac and Linux support vary more. The category and genre frequency "
        "tables show the most common listed labels; their target summaries are descriptive "
        "and overlapping, not mutually exclusive group comparisons.",
        "",
        "![Metadata missingness](figures/metadata_missingness_top15.png)",
        "",
        "![Current price distribution](figures/price_histogram_raw.png)",
        "",
        "![Required age values](figures/required_age_frequency.png)",
        "",
        "![Release years](figures/release_year_frequency.png)",
        "",
        "![Top genres](figures/top_genres.png)",
        "",
        "![Top categories](figures/top_categories.png)",
        "",
        "## Outliers and suspicious values",
        "",
        "Tukey's IQR fences (`Q1 - 1.5 × IQR`, `Q3 + 1.5 × IQR`) are used as inspection "
        "flags, not deletion rules. For a strongly skewed or zero-concentrated variable, "
        "the upper fence can flag many legitimate observations. A zero IQR makes the rule "
        "especially uninformative for Required age or count-like fields. The target's "
        "largest observations can represent genuinely popular games; the earlier Phase 1 "
        "review also found high listed prices to be legitimate software listings. No "
        "valid target or price is removed.",
        "",
        _markdown_table(tables["iqr_outlier_summary"]),
        "",
        suspicious_summary,
        f"Recoverable list-parser fallbacks are counted separately in "
        f"`list_field_summary.csv` ({list_fallback_count} cells).",
        "No record is excluded by an IQR flag. The largest target and price observations "
        "are in `extreme_observations.csv` for transparent inspection.",
        "",
        "## Exploratory relationships with the target",
        "",
        "Only potential metadata candidates are compared with `target_avg_ccu`: Price, "
        "Required age, descriptive developer/publisher counts, and listed release year. "
        "Spearman's rank correlation is used because the target is heavily skewed and "
        "the questions concern monotonic association. Holm-adjusted p-values account for "
        "the small family of five exploratory comparisons. Large samples can make tiny "
        "associations statistically significant, so effect sizes and missingness matter.",
        "",
        _markdown_table(
            numeric_assoc[
                [
                    "field", "n_complete_pairs", "spearman_rho",
                    "p_value_two_sided", "p_value_holm_adjusted",
                ]
            ],
            max_rows=10,
        ),
        "",
        "The rank associations range from weak to modest. Required age has the largest positive "
        f"association (rho={numeric_assoc.iloc[0]['spearman_rho']:.3f}), followed by "
        "Price and the descriptive team-size counts; listed release year is close to "
        "zero. Several p-values are small, but that does not make these fields useful "
        "predictors. Required age's many zeros and the current-snapshot status of the "
        "other fields limit interpretation.",
        "",
        "For the planned current-price group test, the median target is "
        f"{price_test['median_target_group_1']:,.3f} CCU for Price = 0 and "
        f"{price_test['median_target_group_2']:,.3f} CCU for Price > 0. "
        f"The two-sided p-value is {price_test['p_value_two_sided']:.3g} and the "
        f"rank-biserial effect is {price_test['rank_biserial_effect']:.3f}. "
        + (
            "The test indicates a difference in the two target distributions at the "
            "5% level, but not a causal or launch-time price effect."
            if price_test["p_value_two_sided"] < 0.05
            else "The test does not show a distribution difference at the 5% level."
        ),
        "",
        "The single planned group test follows the midterm's free-versus-paid example, "
        "but uses current `Price = 0` versus current `Price > 0` and the approved target. "
        "Mann–Whitney U is a rank-based test for two independent groups. Its null is equal "
        "target distributions; without similar distribution shapes it is not simply a "
        "test of medians. The independent game is the unit, but skew, ties, group-size "
        "imbalance, confounding, and the current-price snapshot limit interpretation. "
        "This test is exploratory and does not establish a causal or launch-time price effect.",
        "",
        _markdown_table(tables["price_group_test"].drop(
            columns=["null_hypothesis", "alternative_hypothesis", "assumption_note",
                    "availability_warning"],
            errors="ignore",
        )),
        "",
        "Genre, category, age, platform, release-year, and release-month group summaries "
        "are descriptive. Multi-label genre/category groups overlap; no unadjusted "
        "significance claims are made for those comparisons.",
        "",
        "The group medians vary across common genre/category labels, but games can appear "
        "in several groups. These are descriptive summaries, not independent experiments.",
        "",
        "Top genre labels by frequency:",
        "",
        _markdown_table(
            genre_group_summary[
                ["group_value", "game_count", "target_median", "target_q1", "target_q3"]
            ],
            max_rows=8,
        ),
        "",
        "Top category labels by frequency:",
        "",
        _markdown_table(
            category_group_summary[
                ["group_value", "game_count", "target_median", "target_q1", "target_q3"]
            ],
            max_rows=8,
        ),
        "",
        "![Platform support group medians](figures/platform_support_target_medians.png)",
        "",
        "![Genre target medians](figures/genre_target_medians.png)",
        "",
        "![Category target medians](figures/category_target_medians.png)",
        "",
        "![Current price-group target distributions](figures/price_group_target_boxplot.png)",
        "",
        "![Exploratory Spearman correlation heatmap](figures/spearman_correlation_heatmap.png)",
        "",
        "An association does not prove that a metadata field causes player activity. "
        "No forbidden field is included in the target-correlation or target-group analysis.",
        "",
        "## Prediction-time availability and leakage",
        "",
        "The classes below describe whether a field may be considered in a future, "
        "pre-launch prediction—not whether it is correlated with the target. No current "
        "Dataset 1 field is approved for the model by this EDA.",
        "",
    ]
    for classification, fields in class_groups.items():
        lines.extend([
            f"### {classification}",
            "",
            ", ".join(f"`{field}`" for field in fields),
            "",
        ])
    lines.extend([
        "AppID is a join key only; `target_month` and `target_avg_ccu` are not predictors. "
        "Dataset 2's historical player observations and Dataset 3's post-launch patch "
        "notes are outside the prediction feature dataset. Dataset 3 was not loaded.",
        "",
        "The earlier Phase 1 register labeled some fields such as Required age, "
        "Developers, and Publishers as preliminary SAFE candidates. This EDA follows the "
        "current instruction and classifies them as requiring historical availability "
        "verification. Price, genres, categories, platform support, release date, and "
        "other current store metadata likewise need a timestamped pre-launch record. "
        "A strong association is not evidence that a value existed at prediction time.",
        "",
        "For each B-class field, the needed evidence is a reliable, timestamped store/API "
        "snapshot or archived launch-era record for the same AppID. In particular, verify "
        "launch price rather than current price, historical genre/category labels, team "
        "names, age rating, and platform support. Until then, these fields remain "
        "exploratory only.",
        "",
        "## Limitations and outputs",
        "",
        "The target population consists only of games with an observed following-calendar-"
        "month value. It is not every game in Dataset 1, and selection may depend on the "
        "coverage and availability of Dataset 2. Current metadata is a single snapshot, "
        "not a verified launch-day record. Group comparisons are unadjusted descriptive "
        "summaries; the Mann–Whitney test and Spearman tests are observational, not causal.",
        "",
        f"The EDA dataset and all tables are saved in `data/processed/` and "
        f"`reports/eda/tables/`; {len(figure_paths)} figures are in "
        "`reports/eda/figures/`. See the table CSVs for complete field-level counts "
        "and the availability register.",
        "",
        "Method references: the local [midterm notebook](../../reference_material/academic_reference/midterm_notebook.ipynb), "
        "[midterm rubric](../../reference_material/academic_reference/midterm_rubric.md), "
        "[course study notes](../../reference_material/academic_reference/course_materials/course_content.txt), "
        "and [Phase 1 findings and availability register](../../reference_material/phase1/reports/final_project/phase1_findings.md). "
        "The midterm's Peak CCU analyses and proposed snapshot cutoffs were not reused.",
        "",
    ])
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def run_eda(
    games_path: Optional[Union[str, Path]] = None,
    targets_path: Optional[Union[str, Path]] = None,
    processed_dir: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Run and save the complete Stage 2 EDA without changing raw data."""
    data, join_validation = load_eda_dataset(games_path, targets_path)
    tables = build_eda_tables(data, join_validation)
    output_processed = Path(processed_dir) if processed_dir else PROCESSED_PATH
    output_report = Path(report_dir) if report_dir else EDA_REPORT_DIR
    output_tables = output_report / "tables"
    output_figures = output_report / "figures"
    output_processed.mkdir(parents=True, exist_ok=True)
    output_tables.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        output_processed / "eligible_games_metadata_eda.csv",
        index=False,
    )
    for table_name, table in tables.items():
        table.to_csv(output_tables / f"{table_name}.csv", index=False)
    figures = create_eda_figures(data, tables, output_figures)
    report = write_eda_report(
        data,
        tables,
        figures,
        output_report / "steam_game_launch_eda.md",
    )

    target_stats = tables["target_distribution"].set_index("metric")["value"]
    print(
        f"EDA population: {len(data):,} rows, "
        f"{data['AppID'].nunique():,} unique AppIDs; "
        f"{int(target_stats['zero_target_count']):,} zero targets."
    )
    print(f"Metadata unmatched: {int(join_validation.loc[join_validation['check'].eq('unmatched_eligible_records'), 'value'].iloc[0]):,}")
    print(f"Figures saved: {len(figures)}; report: {report}")
    return {
        "data": data,
        "join_validation": join_validation,
        "tables": tables,
        "figures": figures,
        "report_path": report,
    }


def main() -> None:
    """Run from the project root with ``python -m src.launch_advisor.eda``."""
    run_eda()


if __name__ == "__main__":
    main()
