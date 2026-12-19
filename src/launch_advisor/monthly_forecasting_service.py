"""Small client-facing service for production monthly CCU prediction."""

from collections.abc import Iterable, Mapping
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Union

import joblib
import numpy as np
import pandas as pd

from src.launch_advisor.monthly_forecasting_features import build_monthly_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "monthly_forecasting_production"
    / "final_model.joblib"
)
MINIMUM_HISTORY_MONTHS = 6


def _current_calendar_month(reference_date: Optional[date] = None) -> pd.Period:
    """Return the active calendar month used to enforce future-only targets."""
    active_date = reference_date if reference_date is not None else date.today()
    return pd.Period(active_date, freq="M")


def _validate_future_prediction_window(
    input_month: pd.Period,
    prediction_month: pd.Period,
    reference_date: Optional[date] = None,
) -> None:
    """Ensure the one-month-ahead forecast targets a strict future calendar month."""
    current_month = _current_calendar_month(reference_date)
    target_month = current_month + 1
    required_start = current_month - (MINIMUM_HISTORY_MONTHS - 1)

    if input_month > current_month:
        raise ValueError(
            f"Observations cannot extend beyond the current calendar month ({current_month}). "
            f"Provide at least {MINIMUM_HISTORY_MONTHS} consecutive monthly observations ending in "
            f"{current_month} ({required_start} through {current_month}) to forecast {target_month}."
        )

    if prediction_month <= current_month:
        raise ValueError(
            f"Predictions must target a future calendar month after {current_month}. "
            f"Your latest observation ({input_month}) only forecasts {prediction_month}. "
            f"Because this model predicts one month ahead, enter at least {MINIMUM_HISTORY_MONTHS} "
            f"consecutive observations ending in {current_month} ({required_start} through {current_month}) "
            f"to forecast {target_month}."
        )


@lru_cache(maxsize=1)
def load_production_predictor():
    """Load the saved production predictor once per Python process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Production forecasting artifact not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


def _observations_frame(
    observations: Union[
        pd.DataFrame,
        Iterable[Mapping[str, object]],
    ],
) -> pd.DataFrame:
    """Convert supported observation inputs into the shared builder format."""
    if isinstance(observations, pd.DataFrame):
        frame = observations.copy()
    elif isinstance(observations, Iterable) and not isinstance(
        observations,
        (str, bytes),
    ):
        frame = pd.DataFrame(list(observations))
    else:
        raise TypeError(
            "observations must be a DataFrame or an iterable of month/CCU records."
        )

    missing = {"month", "avg_players"} - set(frame.columns)
    if missing:
        raise ValueError(
            "Observations are missing required columns: "
            + ", ".join(sorted(missing))
        )
    if frame.empty:
        raise ValueError("At least six monthly observations are required.")
    return frame.loc[:, ["month", "avg_players"]].copy()


def predict_next_month_ccu(
    game_name: str,
    observations: Union[
        pd.DataFrame,
        Iterable[Mapping[str, object]],
    ],
    *,
    reference_date: Optional[date] = None,
) -> Dict[str, object]:
    """Predict a future calendar month one step after the latest supplied month."""
    if not isinstance(game_name, str) or not game_name.strip():
        raise ValueError("game_name must be a non-empty string.")

    observation_frame = _observations_frame(observations)
    feature_result = build_monthly_features(observation_frame)

    consecutive_history = int(
        feature_result.available_ccu_history_months
    )
    if consecutive_history < MINIMUM_HISTORY_MONTHS:
        raise ValueError(
            "At least six consecutive valid monthly observations are required."
        )

    _validate_future_prediction_window(
        feature_result.input_month,
        feature_result.prediction_month,
        reference_date=reference_date,
    )

    predictor = load_production_predictor()
    predicted = np.asarray(
        predictor.predict(feature_result),
        dtype=float,
    )
    if predicted.shape != (1,) or not np.isfinite(predicted).all():
        raise ValueError(
            "Production predictor returned invalid next-month predictions."
        )

    prediction = float(np.maximum(predicted[0], 0.0))
    if not np.isfinite(prediction):
        raise ValueError(
            "Production predictor returned a non-finite next-month prediction."
        )

    return {
        "game_name": game_name.strip(),
        "input_month": str(feature_result.input_month),
        "prediction_month": str(feature_result.prediction_month),
        "predicted_avg_ccu": prediction,
        "consecutive_history_months": consecutive_history,
    }
