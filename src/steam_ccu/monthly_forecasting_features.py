"""Shared past-only features for monthly average-CCU forecasting.

Training and live API inference both call this module so they compute the
exact same features, avoiding train/serve skew.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd


BEHAVIORAL_FEATURES = (
    "input_avg_players",
    "lag_1_avg_players",
    "change_1m",
    "pct_change_1m",
    "mean_avg_players_2m",
    "mean_avg_players_3m",
    "trend_avg_players_3m",
)

INPUT_SEASONALITY_FEATURES = (
    "input_month_sin",
    "input_month_cos",
)

PREDICTION_SEASONALITY_FEATURES = (
    "prediction_month_sin",
    "prediction_month_cos",
)

CORE_FEATURES = BEHAVIORAL_FEATURES + INPUT_SEASONALITY_FEATURES

OPTIONAL_FEATURES = (
    "available_ccu_history_months",
    "game_age_months",
)

FEATURE_CONFIGURATIONS: Dict[str, Tuple[str, ...]] = {
    "core_no_seasonality": BEHAVIORAL_FEATURES,
    "core_input_seasonality": (
        BEHAVIORAL_FEATURES + INPUT_SEASONALITY_FEATURES
    ),
    "core_prediction_seasonality": (
        BEHAVIORAL_FEATURES + PREDICTION_SEASONALITY_FEATURES
    ),  # Selected production feature configuration (9 features, exact order).
    "core_plus_history_no_seasonality": (
        BEHAVIORAL_FEATURES + ("available_ccu_history_months",)
    ),
    "core_plus_history_input_seasonality": (
        BEHAVIORAL_FEATURES
        + ("available_ccu_history_months",)
        + INPUT_SEASONALITY_FEATURES
    ),
    "core_plus_history_prediction_seasonality": (
        BEHAVIORAL_FEATURES
        + ("available_ccu_history_months",)
        + PREDICTION_SEASONALITY_FEATURES
    ),
    "core": CORE_FEATURES,
    "core_plus_history": CORE_FEATURES + ("available_ccu_history_months",),
    "core_plus_game_age": CORE_FEATURES + ("game_age_months",),
    "core_plus_history_and_game_age": CORE_FEATURES + OPTIONAL_FEATURES,
}

ALL_FEATURES = (
    BEHAVIORAL_FEATURES
    + INPUT_SEASONALITY_FEATURES
    + PREDICTION_SEASONALITY_FEATURES
    + OPTIONAL_FEATURES
)
OBSERVATION_COLUMNS = ("month", "avg_players")

MonthValue = Union[str, date, datetime, pd.Timestamp, pd.Period]


@dataclass(frozen=True)
class MonthlyFeatureResult:
    """Features and coverage metadata for one input month."""

    input_month: pd.Period
    prediction_month: pd.Period
    total_available_ccu_months: int
    available_ccu_history_months: int
    features: pd.Series


def _parse_month(value: MonthValue) -> pd.Period:
    """Parse a month label or date into a calendar-month Period."""
    if isinstance(value, pd.Period):
        parsed_period = value.asfreq("M")
        if pd.isna(parsed_period):
            raise ValueError(f"Invalid calendar month: {value!r}.")
        return parsed_period

    if isinstance(value, (date, datetime, pd.Timestamp)):
        parsed_period = pd.Period(value, freq="M")
        if pd.isna(parsed_period):
            raise ValueError(f"Invalid calendar month: {value!r}.")
        return parsed_period

    text = str(value).strip()
    parsed_dataset_label = pd.to_datetime(
        text,
        format="%b-%y",
        errors="coerce",
    )
    if not pd.isna(parsed_dataset_label):
        return parsed_dataset_label.to_period("M")

    try:
        parsed_period = pd.Period(text, freq="M")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid calendar month: {value!r}.") from error
    if pd.isna(parsed_period):
        raise ValueError(f"Invalid calendar month: {value!r}.")
    return parsed_period


def _parse_launch_month(launch_date: Optional[object]) -> Optional[pd.Period]:
    """Parse a launch date while retaining only its calendar month."""
    if launch_date is None or pd.isna(launch_date):
        return None

    try:
        parsed_date = pd.Timestamp(launch_date)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid launch date: {launch_date!r}.") from error

    if pd.isna(parsed_date):
        return None
    return parsed_date.to_period("M")


def _normalize_observations(
    observations: pd.DataFrame,
    through_month: Optional[pd.Period] = None,
) -> pd.DataFrame:
    """Validate observations and retain valid rows through an optional cutoff."""
    if not isinstance(observations, pd.DataFrame):
        raise TypeError("observations must be a pandas DataFrame.")

    missing_columns = set(OBSERVATION_COLUMNS) - set(observations.columns)
    if missing_columns:
        raise ValueError(
            "Observations are missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if observations.empty:
        raise ValueError("At least one monthly observation is required.")

    monthly = observations.loc[:, list(OBSERVATION_COLUMNS)].copy()
    monthly["_period"] = monthly["month"].map(_parse_month)
    if through_month is not None:
        monthly = monthly.loc[monthly["_period"].le(through_month)].copy()
    if monthly.empty:
        raise ValueError("No observations are available through the input month.")

    raw_average = monthly["avg_players"]
    # Treat blank strings as missing observations rather than invalid text or zero.
    blank_strings = raw_average.map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    normalized_average = raw_average.mask(blank_strings, np.nan)
    numeric_average = pd.to_numeric(normalized_average, errors="coerce")
    invalid_text = normalized_average.notna() & numeric_average.isna()
    if invalid_text.any():
        raise ValueError("avg_players must contain numeric values or be missing.")

    supplied_values = numeric_average.notna()
    invalid_values = supplied_values & (
        ~np.isfinite(numeric_average) | numeric_average.lt(0)
    )
    if invalid_values.any():
        raise ValueError("Observed avg_players values must be finite and nonnegative.")

    monthly["_average"] = numeric_average

    # Duplicate rows for the same calendar month are ambiguous and cannot be merged.
    if monthly["_period"].duplicated().any():
        raise ValueError("Each calendar month may have at most one supplied row.")

    # Use mergesort so row ordering stays deterministic across pandas/numpy versions.
    valid_observations = monthly.loc[monthly["_average"].notna()].sort_values(
        "_period",
        kind="mergesort",
    )
    if valid_observations.empty:
        raise ValueError("At least one valid avg_players observation is required.")
    return valid_observations


def _consecutive_run_lengths(ordinals: np.ndarray) -> np.ndarray:
    """Count consecutive calendar months ending at each row (resets on gaps)."""
    lengths = np.empty(len(ordinals), dtype="int64")
    run_length = 0
    for index, ordinal in enumerate(ordinals):
        if index > 0 and ordinal - ordinals[index - 1] == 1:
            run_length += 1
        else:
            run_length = 1
        lengths[index] = run_length
    return lengths


def build_monthly_feature_history(
    observations: pd.DataFrame,
    launch_date: Optional[object] = None,
) -> pd.DataFrame:
    """Build features for every valid input month in one game's history.

    The result includes input and prediction months, coverage counts, and all
    candidate features. Extra columns in ``observations`` are ignored.
    """
    monthly = _normalize_observations(observations)
    periods = monthly["_period"].tolist()
    averages = monthly["_average"].to_numpy(dtype="float64")
    # Integer month ordinals let diff == 1 detect consecutive months across year ends.
    ordinals = np.array([period.ordinal for period in periods], dtype="int64")

    previous_averages = np.concatenate(([np.nan], averages[:-1]))
    previous_two_averages = np.full(len(averages), np.nan, dtype="float64")
    if len(averages) > 2:
        previous_two_averages[2:] = averages[:-2]
    consecutive_previous = np.concatenate(([False], np.diff(ordinals) == 1))
    consecutive_two_back = np.zeros(len(averages), dtype=bool)
    if len(averages) > 2:
        # Require both prior steps to be contiguous so gaps are never bridged.
        consecutive_two_back[2:] = (
            consecutive_previous[2:]
            & (ordinals[2:] - ordinals[:-2] == 2)
        )

    lag_average = np.where(consecutive_previous, previous_averages, np.nan)
    change = averages - lag_average
    # Leave pct_change_1m as NaN when prior CCU is genuine 0 to avoid division by zero.
    percent_change = np.divide(
        change,
        lag_average,
        out=np.full(len(averages), np.nan, dtype="float64"),
        where=np.isfinite(lag_average) & (lag_average != 0),
    )
    mean_two_months = (averages + lag_average) / 2
    mean_two_months[~consecutive_previous] = np.nan
    mean_three_months = (
        averages + lag_average + previous_two_averages
    ) / 3
    trend_three_months = (
        averages - previous_two_averages
    ) / 2
    mean_three_months[~consecutive_two_back] = np.nan
    trend_three_months[~consecutive_two_back] = np.nan

    available_history = _consecutive_run_lengths(ordinals)
    total_available = np.arange(1, len(monthly) + 1, dtype="int64")

    # Cyclical sin/cos encoding places December adjacent to January on a circle.
    input_month_numbers = np.array([period.month for period in periods])
    prediction_month_numbers = np.array([
        (period + 1).month for period in periods
    ])
    input_angles = 2 * np.pi * (input_month_numbers - 1) / 12
    prediction_angles = 2 * np.pi * (prediction_month_numbers - 1) / 12
    launch_month = _parse_launch_month(launch_date)
    if launch_month is None:
        game_age = np.full(len(monthly), np.nan, dtype="float64")
    else:
        game_age = np.array(
            [
                (period.year - launch_month.year) * 12
                + period.month
                - launch_month.month
                for period in periods
            ],
            dtype="float64",
        )

    feature_frame = pd.DataFrame(
        {
            "input_month": periods,
            "prediction_month": [period + 1 for period in periods],
            "total_available_ccu_months": total_available,
            "available_ccu_history_months": available_history,
            "input_avg_players": averages,
            "lag_1_avg_players": lag_average,
            "change_1m": change,
            "pct_change_1m": percent_change,
            "mean_avg_players_2m": mean_two_months,
            "mean_avg_players_3m": mean_three_months,
            "trend_avg_players_3m": trend_three_months,
            "input_month_sin": np.sin(input_angles),
            "input_month_cos": np.cos(input_angles),
            "prediction_month_sin": np.sin(prediction_angles),
            "prediction_month_cos": np.cos(prediction_angles),
            "game_age_months": game_age,
        }
    )
    return feature_frame.loc[
        :,
        [
            "input_month",
            "prediction_month",
            "total_available_ccu_months",
        ]
        + list(ALL_FEATURES),
    ]


def build_monthly_features(
    observations: pd.DataFrame,
    launch_date: Optional[object] = None,
    input_month: Optional[MonthValue] = None,
) -> MonthlyFeatureResult:
    """Build one shared feature row using observations through ``input_month``.

    If no input month is supplied, use the latest valid observation. Missing
    CCU values are treated as unobserved months, not as zeroes; negative and
    infinite observed values are rejected. Extra columns are ignored.
    """
    requested_month = (
        _parse_month(input_month) if input_month is not None else None
    )
    # Filter through requested_month before computing features to prevent future leakage.
    monthly = _normalize_observations(observations, requested_month)
    history = build_monthly_feature_history(monthly, launch_date)
    if requested_month is None:
        row = history.iloc[-1]
    else:
        matching_rows = history.loc[history["input_month"] == requested_month]
        if matching_rows.empty:
            raise ValueError(
                "input_month must have a valid observed avg_players value."
            )
        row = matching_rows.iloc[0]

    features = row.loc[list(ALL_FEATURES)].astype("float64")
    selected_month = row["input_month"]
    return MonthlyFeatureResult(
        input_month=selected_month,
        prediction_month=row["prediction_month"],
        total_available_ccu_months=int(row["total_available_ccu_months"]),
        available_ccu_history_months=int(row["available_ccu_history_months"]),
        features=features,
    )
