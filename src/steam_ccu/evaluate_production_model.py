"""Evaluate the saved production model on the held-out chronological test split.

Reads the versioned training dataset and serialized model artifact, validates
targets and predictions, writes overall and CCU-group metric CSVs to
``reports/monthly_forecasting_production/``, and prints a summary table.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.steam_ccu.monthly_forecasting_feature_experiments import chronological_split
from src.steam_ccu.monthly_forecasting_production import select_production_features


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/processed/monthly_forecasting_training_v1.csv"
MODEL_PATH = ROOT / "models/monthly_forecasting_production/final_model.joblib"
OUTPUT_DIR = ROOT / "reports/monthly_forecasting_production"

# Thresholds separating Low, Medium, and High CCU bands for segmented evaluation.
LOW_THRESHOLD = 3.93
MEDIUM_THRESHOLD = 31.86


def assign_ccu_groups(actual: np.ndarray) -> np.ndarray:
    """Assign Low, Medium, or High CCU groups without bucketing NaN into High."""
    values = np.asarray(actual, dtype=float)
    return np.select(
        [
            values <= LOW_THRESHOLD,
            values <= MEDIUM_THRESHOLD,
            values > MEDIUM_THRESHOLD,
        ],
        ["Low", "Medium", "High"],
        default="Unknown",
    )


def main() -> None:
    """Run held-out test evaluation and save metrics, group metrics, and predictions."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the held-out test split (never used during final model fitting).
    dataset = pd.read_csv(DATA_PATH)
    test_data = chronological_split(dataset)["test"].copy()

    model = joblib.load(MODEL_PATH)
    features = select_production_features(test_data)

    # 2. Predict on the log1p scale, invert with expm1, and reject non-finite values.
    actual = test_data["target_avg_players"].to_numpy(dtype=float)
    if not np.isfinite(actual).all():
        raise ValueError("Evaluation target values contain non-finite entries.")

    transformed = np.asarray(model.pipeline.predict(features), dtype=float)
    if not np.isfinite(transformed).all():
        raise ValueError("Model produced non-finite log1p predictions.")

    inverse_predicted = np.expm1(transformed)
    if not np.isfinite(inverse_predicted).all():
        raise ValueError("Inverse transformation produced non-finite predictions.")
    predicted = np.maximum(inverse_predicted, 0.0)

    # 3. Compute overall and CCU-group errors (floor denominator at 1 to avoid div-by-zero).
    absolute_error = np.abs(actual - predicted)
    percentage_error = absolute_error / np.maximum(actual, 1) * 100

    test_data["predicted_avg_players"] = predicted
    test_data["absolute_error"] = absolute_error
    test_data["absolute_percentage_error"] = percentage_error
    test_data["ccu_group"] = assign_ccu_groups(actual)

    metrics = pd.DataFrame([{
        "model": model.model_name,
        "training_rows": model.training_rows_,
        "test_rows": len(test_data),
        "test_start_month": test_data["target_month"].min(),
        "test_end_month": test_data["target_month"].max(),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "median_absolute_error": median_absolute_error(actual, predicted),
        "mean_APE": percentage_error.mean(),
        "median_APE": np.median(percentage_error),
        "within_10_percent": (percentage_error <= 10).mean() * 100,
        "within_20_percent": (percentage_error <= 20).mean() * 100,
    }])

    group_metrics = test_data.groupby("ccu_group", observed=True).agg(
        rows=("target_avg_players", "size"),
        MAE=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        median_APE=("absolute_percentage_error", "median"),
        mean_APE=("absolute_percentage_error", "mean"),
        within_10_pct=("absolute_percentage_error", lambda x: (x <= 10).mean() * 100),
        within_20_pct=("absolute_percentage_error", lambda x: (x <= 20).mean() * 100),
    ).reset_index()

    # 4. Save evaluation outputs and print a console summary.
    metrics.to_csv(OUTPUT_DIR / "production_test_metrics.csv", index=False)
    group_metrics.to_csv(OUTPUT_DIR / "production_test_group_metrics.csv", index=False)
    prediction_columns = [
        "AppID",
        "Name",
        "input_month",
        "target_month",
        "target_avg_players",
        "predicted_avg_players",
        "absolute_error",
        "absolute_percentage_error",
        "ccu_group",
    ]
    test_data[prediction_columns].to_csv(
        OUTPUT_DIR / "production_test_predictions.csv",
        index=False,
    )

    print("\nPRODUCTION MODEL EVALUATION")
    print(metrics.to_string(index=False))
    print("\nPERFORMANCE BY CCU GROUP")
    print(group_metrics.to_string(index=False))
    print(f"\nSaved files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
