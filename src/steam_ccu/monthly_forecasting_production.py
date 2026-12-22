"""Train and serve the deployable monthly CCU production predictor."""

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.steam_ccu.monthly_forecasting_feature_experiments import (
    chronological_split,
)
from src.steam_ccu.monthly_forecasting_features import (
    FEATURE_CONFIGURATIONS,
    MonthlyFeatureResult,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_forecasting_training_v1.csv"
)
MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting_production"
MODEL_FILENAME = "final_model.joblib"
FEATURE_CONFIGURATION = "core_prediction_seasonality"
TARGET_TRANSFORMATION = "log1p"
MINIMUM_HISTORY_MONTHS = 6
MODEL_NAME = "Extra Trees"

EXTRA_TREES_PARAMETERS = {
    "n_estimators": 60,
    "max_depth": 18,
    "max_features": 0.8,
    "min_samples_leaf": 10,
    "min_samples_split": 20,
    "random_state": 42,
    "n_jobs": -1,
}


def _coerce_numeric_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Convert selected feature columns to numeric, turning invalid values to NaN."""
    coerced = frame.copy()
    for column in columns:
        coerced[column] = pd.to_numeric(coerced[column], errors="coerce")
    return coerced


class ProductionForecastingPredictor:
    """Deployable wrapper for shared client feature construction.

    Note: The class name, module path, and serialized attributes (including
    ``training_rows_``) are stored inside ``final_model.joblib`` and must not
    be renamed without retraining and replacing the saved artifact.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        training_rows: int,
    ) -> None:
        self.pipeline = pipeline
        self.model_name = MODEL_NAME
        self.feature_configuration = FEATURE_CONFIGURATION
        self.feature_columns = tuple(
            FEATURE_CONFIGURATIONS[FEATURE_CONFIGURATION]
        )
        self.target_transformation = TARGET_TRANSFORMATION
        self.training_rows_ = training_rows
        self.minimum_history_months = MINIMUM_HISTORY_MONTHS

    @property
    def metadata(self) -> Dict[str, object]:
        """Return JSON-serializable model configuration details for API reporting."""
        return {
            "model_name": self.model_name,
            "feature_configuration": self.feature_configuration,
            "feature_columns": list(self.feature_columns),
            "target_transformation": self.target_transformation,
            "training_row_count": int(self.training_rows_),
            "minimum_history_months": int(self.minimum_history_months),
        }

    def predict(self, feature_result: MonthlyFeatureResult) -> np.ndarray:
        """Predict and return finite, nonnegative next-month average CCU."""
        if not isinstance(feature_result, MonthlyFeatureResult):
            raise TypeError(
                "Prediction input must be MonthlyFeatureResult."
            )
        if feature_result.available_ccu_history_months < MINIMUM_HISTORY_MONTHS:
            raise ValueError(
                "At least six consecutive monthly observations are required."
            )

        features = feature_result.features
        missing = set(self.feature_columns) - set(features.index)
        if missing:
            raise ValueError(
                "Prediction input is missing required features: "
                + ", ".join(sorted(missing))
            )

        # Preserve exact training column order expected by the scikit-learn pipeline.
        selected = _coerce_numeric_columns(
            features.loc[list(self.feature_columns)].to_frame().T,
            self.feature_columns,
        )

        # Validate both log1p predictions and expm1 outputs before returning CCU values.
        transformed = np.asarray(
            self.pipeline.predict(selected),
            dtype=float,
        )
        if not np.isfinite(transformed).all():
            raise ValueError("Model produced non-finite log1p predictions.")

        # Invert the log1p training target transform and prevent negative CCU predictions.
        predictions = np.expm1(transformed)
        if not np.isfinite(predictions).all():
            raise ValueError("Inverse transformation produced non-finite predictions.")
        return np.maximum(predictions, 0.0)


def select_production_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select the exact ordered production feature configuration."""
    columns = FEATURE_CONFIGURATIONS[FEATURE_CONFIGURATION]
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(
            "Dataset is missing production features: "
            + ", ".join(sorted(missing))
        )
    return _coerce_numeric_columns(data.loc[:, list(columns)], columns)


def build_production_pipeline() -> Pipeline:
    """Build median-imputed Extra Trees with no candidate alternatives."""
    return Pipeline([
        (
            "imputer",
            # Keep empty columns so valid NaNs (e.g. pct_change_1m after 0 CCU) never drop features.
            SimpleImputer(strategy="median", keep_empty_features=True),
        ),
        (
            "regressor",
            ExtraTreesRegressor(**EXTRA_TREES_PARAMETERS),
        ),
    ])


def train_production_predictor(
    dataset_path: Optional[Union[str, Path]] = None,
) -> ProductionForecastingPredictor:
    """Fit production Extra Trees on training plus validation rows."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    data = pd.read_csv(source_path)
    splits = chronological_split(data)
    # Combine training and validation for deployment while leaving the test split held out.
    combined = pd.concat(
        [splits["training"], splits["validation"]],
        ignore_index=True,
    )

    features = select_production_features(combined)
    targets = pd.to_numeric(
        combined["target_avg_players"],
        errors="coerce",
    ).to_numpy(dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError("Production targets must be finite.")
    if (targets < 0).any():
        raise ValueError("Production targets must be nonnegative.")

    pipeline = build_production_pipeline()
    # Fit on log1p(target) to handle heavy CCU skew while preserving genuine zero values.
    pipeline.fit(features, np.log1p(targets))
    return ProductionForecastingPredictor(
        pipeline=pipeline,
        training_rows=len(combined),
    )


def save_production_predictor(
    predictor: ProductionForecastingPredictor,
    model_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Save the complete deployable predictor and return its exact path."""
    destination = Path(model_dir) if model_dir else MODEL_DIR
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / MODEL_FILENAME
    joblib.dump(predictor, output_path)
    return output_path


def run_monthly_forecasting_production(
    dataset_path: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Train and save the final production predictor."""
    predictor = train_production_predictor(dataset_path)
    output_path = save_production_predictor(predictor, model_dir)
    return {
        "predictor": predictor,
        "artifact_path": output_path,
        "metadata": predictor.metadata,
    }

