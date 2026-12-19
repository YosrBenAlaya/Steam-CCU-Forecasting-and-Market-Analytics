"""Chronological model comparison for next-month average Steam CCU."""

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_forecasting_dataset.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_models"
MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting"
ML_ONLY_REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_models_ml_only"
ML_ONLY_MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting_ml_only"
MODEL_FILENAME = "final_model.joblib"
REPORT_FILENAME = "monthly_forecasting_models_report.md"
RANDOM_STATE = 42

TARGET_COLUMN = "target_avg_players"
PERSISTENCE_FEATURE = "input_avg_players"
FEATURE_COLUMNS = (
    "input_avg_players",
    "lag_1_avg_players",
    "change_1m",
    "pct_change_1m",
    "mean_avg_players_2m",
    "mean_avg_players_3m",
    "trend_avg_players_3m",
    "historical_max_peak_players",
    "months_since_first_observed_ccu",
    "input_month_sin",
    "input_month_cos",
)
IDENTIFIER_COLUMNS = ("AppID", "Name", "input_month", "target_month")
REQUIRED_COLUMNS = set(
    FEATURE_COLUMNS
    + IDENTIFIER_COLUMNS
    + (TARGET_COLUMN,)
)
SPLIT_EXPECTED_COUNTS = {
    "training": 497_664,
    "validation": 47_743,
    "test": 45_124,
}
SPLIT_BOUNDS = {
    "training": ("", "2023-09"),
    "validation": ("2023-10", "2024-09"),
    "test": ("2024-10", "2025-09"),
}
CCU_GROUP_BOUNDS = {
    "Low": (None, 3.93),
    "Medium": (3.93, 31.86),
    "High": (31.86, None),
}
PERSISTENCE_ID = "persistence"


@dataclass(frozen=True)
class CandidateSpec:
    """A model, target scale, and fixed hyperparameter configuration."""

    candidate_id: str
    model_name: str
    target_transformation: str
    parameters: Tuple[Tuple[str, object], ...]
    scale_features: bool

    @property
    def parameter_dict(self) -> Dict[str, object]:
        return dict(self.parameters)


class MonthlyForecastingPredictor:
    """Deployment wrapper that returns predictions on the original CCU scale."""

    def __init__(
        self,
        pipeline: Optional[Pipeline],
        target_transformation: str,
        model_name: str,
        training_rows: int,
    ) -> None:
        self.pipeline = pipeline
        self.target_transformation = target_transformation
        self.model_name = model_name
        self.training_rows_ = training_rows

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict raw-scale CCU using only the approved feature columns."""
        if self.pipeline is None:
            return persistence_predictions(data)
        features = select_feature_matrix(data)
        transformed_predictions = self.pipeline.predict(features)
        return inverse_target_predictions(
            transformed_predictions,
            self.target_transformation,
        )


def _parse_months(values: pd.Series) -> pd.Series:
    month_text = values.astype("string").str.strip()
    parsed = pd.to_datetime(
        month_text + "-01",
        format="%Y-%m-%d",
        errors="coerce",
    )
    return parsed.dt.to_period("M")


def _validate_required_columns(data: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            "Monthly forecasting data is missing required columns: "
            + ", ".join(sorted(missing))
        )


def _target_values(data: pd.DataFrame) -> np.ndarray:
    values = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("Target values must be finite and present.")
    if (values < 0).any():
        raise ValueError("Average CCU targets must be nonnegative.")
    return values


def select_feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the approved historical numeric features."""
    missing = set(FEATURE_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(
            "Data is missing model features: " + ", ".join(sorted(missing))
        )
    features = data.loc[:, list(FEATURE_COLUMNS)].copy()
    for column in FEATURE_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    return features


def chronological_split(
    data: pd.DataFrame,
    verify_expected_counts: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Split rows by target month and verify one-month input/target alignment."""
    _validate_required_columns(data)
    input_months = _parse_months(data["input_month"])
    target_months = _parse_months(data["target_month"])
    if input_months.isna().any() or target_months.isna().any():
        raise ValueError("Input and target months must be valid YYYY-MM values.")
    if not target_months.eq(input_months + 1).all():
        raise ValueError(
            "Every target month must be exactly one calendar month after input."
        )

    training_end = pd.Period("2023-09", freq="M")
    validation_start = pd.Period("2023-10", freq="M")
    validation_end = pd.Period("2024-09", freq="M")
    test_start = pd.Period("2024-10", freq="M")
    test_end = pd.Period("2025-09", freq="M")
    masks = {
        "training": target_months.le(training_end),
        "validation": (
            target_months.ge(validation_start)
            & target_months.le(validation_end)
        ),
        "test": target_months.ge(test_start) & target_months.le(test_end),
    }
    assigned = masks["training"] | masks["validation"] | masks["test"]
    if not assigned.all():
        raise ValueError(
            "Some target months are outside the configured train/validation/test "
            "boundaries."
        )

    splits = {
        name: data.loc[mask].copy().reset_index(drop=True)
        for name, mask in masks.items()
    }
    if verify_expected_counts:
        actual_counts = {name: len(split) for name, split in splits.items()}
        if actual_counts != SPLIT_EXPECTED_COUNTS:
            raise ValueError(
                "Chronological split counts differ from the audited reference: "
                f"expected {SPLIT_EXPECTED_COUNTS}, found {actual_counts}."
            )
    return splits


def expanding_window_month_folds(
    training_data: pd.DataFrame,
    n_splits: int = 3,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create expanding folds whose validation blocks contain whole target months."""
    if n_splits < 1:
        raise ValueError("n_splits must be at least one.")
    target_months = _parse_months(training_data["target_month"])
    if target_months.isna().any():
        raise ValueError("Cross-validation target months must be valid.")
    if target_months.max() > pd.Period("2023-09", freq="M"):
        raise ValueError("Cross-validation data must be limited to training months.")

    unique_months = sorted(target_months.unique())
    initial_train_size = len(unique_months) // 2
    validation_months = unique_months[initial_train_size:]
    if initial_train_size < 1 or len(validation_months) < n_splits:
        raise ValueError(
            "Not enough unique target months for the requested expanding folds."
        )

    month_blocks = np.array_split(np.asarray(validation_months, dtype=object), n_splits)
    folds = []
    for block in month_blocks:
        block_months = list(block)
        first_validation_month = block_months[0]
        train_mask = target_months.lt(first_validation_month)
        validation_mask = target_months.isin(block_months)
        train_indices = np.flatnonzero(train_mask.to_numpy())
        validation_indices = np.flatnonzero(validation_mask.to_numpy())
        if not len(train_indices) or not len(validation_indices):
            raise ValueError("An expanding fold has an empty train or validation window.")
        if target_months.iloc[train_indices].max() >= target_months.iloc[
            validation_indices
        ].min():
            raise AssertionError("A fold contains future training observations.")
        folds.append((train_indices, validation_indices))
    return folds


def transform_targets(
    values: Union[pd.Series, np.ndarray, Sequence[float]],
    transformation: str,
) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if not np.isfinite(values_array).all():
        raise ValueError("Targets must be finite.")
    if transformation == "raw":
        return values_array.copy()
    if transformation == "log1p":
        if (values_array < 0).any():
            raise ValueError("log1p targets must be nonnegative.")
        return np.log1p(values_array)
    raise ValueError(f"Unknown target transformation: {transformation!r}.")


def inverse_target_predictions(
    predictions: Union[pd.Series, np.ndarray, Sequence[float]],
    transformation: str,
) -> np.ndarray:
    predictions_array = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions_array).all():
        raise ValueError("Predictions must be finite.")
    if transformation == "raw":
        return predictions_array.copy()
    if transformation == "log1p":
        return np.maximum(np.expm1(predictions_array), 0.0)
    raise ValueError(f"Unknown target transformation: {transformation!r}.")


def calculate_metrics(
    actual: Union[pd.Series, np.ndarray, Sequence[float]],
    predicted: Union[pd.Series, np.ndarray, Sequence[float]],
) -> Dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    if actual_values.size == 0:
        raise ValueError("Metrics cannot be calculated for an empty split.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Metrics require finite actual and predicted values.")
    return {
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "r2": (
            float(r2_score(actual_values, predicted_values))
            if actual_values.size > 1 else np.nan
        ),
        "median_absolute_error": float(
            median_absolute_error(actual_values, predicted_values)
        ),
    }


def assign_ccu_groups(
    actual_targets: Union[pd.Series, np.ndarray, Sequence[float]],
) -> pd.Series:
    """Apply fixed training-derived CCU boundaries to actual targets."""
    if isinstance(actual_targets, pd.Series):
        values = pd.to_numeric(actual_targets, errors="coerce")
    else:
        values = pd.Series(pd.to_numeric(actual_targets, errors="coerce"))
    groups = pd.Series(pd.NA, index=values.index, dtype="string")
    groups.loc[values.notna() & values.le(3.93)] = "Low"
    groups.loc[values.gt(3.93) & values.le(31.86)] = "Medium"
    groups.loc[values.gt(31.86)] = "High"
    return groups


def group_metrics(
    actual: Union[pd.Series, np.ndarray, Sequence[float]],
    predicted: Union[pd.Series, np.ndarray, Sequence[float]],
    candidate_id: str,
    model_name: str,
    split_name: str,
) -> List[Dict[str, object]]:
    actual_series = pd.Series(np.asarray(actual, dtype=float))
    predicted_values = np.asarray(predicted, dtype=float)
    labels = assign_ccu_groups(actual_series)
    rows = []
    for group in ("Low", "Medium", "High"):
        selected = labels.eq(group).fillna(False).to_numpy()
        if selected.any():
            metrics = calculate_metrics(
                actual_series.to_numpy()[selected],
                predicted_values[selected],
            )
        else:
            metrics = {
                "mae": np.nan,
                "rmse": np.nan,
                "r2": np.nan,
                "median_absolute_error": np.nan,
            }
        rows.append({
            "candidate_id": candidate_id,
            "model_name": model_name,
            "split": split_name,
            "ccu_group": group,
            "boundary": {
                "Low": "target <= 3.93",
                "Medium": "3.93 < target <= 31.86",
                "High": "target > 31.86",
            }[group],
            "row_count": int(selected.sum()),
            **metrics,
        })
    return rows


def persistence_predictions(data: pd.DataFrame) -> np.ndarray:
    """Predict next-month CCU using the current input-month average."""
    if PERSISTENCE_FEATURE not in data:
        raise ValueError(f"Persistence requires {PERSISTENCE_FEATURE!r}.")
    values = pd.to_numeric(data[PERSISTENCE_FEATURE], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError(
            "Persistence requires a finite input_avg_players value for every row."
        )
    return values.copy()


def build_preprocessor(scale_features: bool) -> Pipeline:
    """Median-impute features, optionally scaling after imputation."""
    steps = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def _load_xgboost_regressor():
    try:
        module = importlib.import_module("xgboost")
        return getattr(module, "XGBRegressor"), "available"
    except (ImportError, OSError, AttributeError) as error:
        return None, f"not tested: XGBoost unavailable or incompatible ({error})"


def build_candidate_specs(
    include_xgboost: Optional[bool] = None,
) -> Tuple[List[CandidateSpec], str]:
    """Build a compact, fixed candidate list without exhaustive search."""
    candidates: List[CandidateSpec] = []

    def add_configurations(
        model_name: str,
        config_label: str,
        parameters: Dict[str, object],
        scale_features: bool,
    ) -> None:
        model_slug = model_name.lower().replace(" ", "_")
        for transformation in ("raw", "log1p"):
            candidate_id = (
                f"{model_slug}_{config_label}_{transformation}"
            )
            candidates.append(CandidateSpec(
                candidate_id=candidate_id,
                model_name=model_name,
                target_transformation=transformation,
                parameters=tuple(sorted(parameters.items())),
                scale_features=scale_features,
            ))

    add_configurations("Linear Regression", "default", {}, True)
    add_configurations(
        "Ridge",
        "alpha_1_0",
        {"alpha": 1.0},
        True,
    )
    add_configurations(
        "Random Forest",
        "moderate",
        {
            "n_estimators": 40,
            "max_depth": 18,
            "max_features": 0.8,
            "min_samples_split": 20,
            "min_samples_leaf": 10,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
        False,
    )
    add_configurations(
        "HistGradientBoosting",
        "moderate",
        {
            "learning_rate": 0.08,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "max_depth": 10,
            "min_samples_leaf": 30,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_STATE,
        },
        False,
    )

    xgboost_status = "not tested by request"
    if include_xgboost is not False:
        xgboost_regressor, xgboost_status = _load_xgboost_regressor()
        if xgboost_regressor is not None:
            add_configurations(
                "XGBoost",
                "moderate",
                {
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "n_estimators": 100,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "min_child_weight": 5,
                    "gamma": 0.0,
                    "objective": "reg:squarederror",
                    "random_state": RANDOM_STATE,
                    "n_jobs": -1,
                    "verbosity": 0,
                },
                False,
            )
    return candidates, xgboost_status


def _build_estimator(spec: CandidateSpec) -> RegressorMixin:
    parameters = spec.parameter_dict
    if spec.model_name == "Linear Regression":
        return LinearRegression(**parameters)
    if spec.model_name == "Ridge":
        return Ridge(**parameters)
    if spec.model_name == "Random Forest":
        return RandomForestRegressor(**parameters)
    if spec.model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(**parameters)
    if spec.model_name == "XGBoost":
        xgboost_regressor, status = _load_xgboost_regressor()
        if xgboost_regressor is None:
            raise RuntimeError(status)
        return xgboost_regressor(**parameters)
    raise ValueError(f"Unsupported model name: {spec.model_name!r}.")


def make_candidate_pipeline(spec: CandidateSpec) -> Pipeline:
    steps = [
        ("preprocessor", build_preprocessor(spec.scale_features)),
        ("regressor", _build_estimator(spec)),
    ]
    return Pipeline(steps)


def fit_candidate(
    spec: CandidateSpec,
    features: pd.DataFrame,
    targets: Union[pd.Series, np.ndarray, Sequence[float]],
) -> Pipeline:
    pipeline = make_candidate_pipeline(spec)
    transformed_targets = transform_targets(
        targets,
        spec.target_transformation,
    )
    pipeline.fit(features, transformed_targets)
    return pipeline


def predict_candidate(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target_transformation: str,
) -> np.ndarray:
    transformed_predictions = pipeline.predict(features)
    return inverse_target_predictions(
        transformed_predictions,
        target_transformation,
    )


def _prediction_frame(
    metadata: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    candidate_id: str,
    model_name: str,
    target_transformation: str,
) -> pd.DataFrame:
    missing = set(IDENTIFIER_COLUMNS) - set(metadata.columns)
    if missing:
        raise ValueError(
            "Prediction metadata is missing: " + ", ".join(sorted(missing))
        )
    predictions = metadata.loc[:, list(IDENTIFIER_COLUMNS)].copy()
    predictions["actual_target"] = actual
    predictions["predicted_target"] = predicted
    predictions["candidate_id"] = candidate_id
    predictions["model_name"] = model_name
    predictions["target_transformation"] = target_transformation
    return predictions


def _evaluate_predictions(
    data: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    candidate_id: str,
    model_name: str,
    transformation: str,
    split_name: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    metrics = calculate_metrics(actual, predicted)
    detail = {
        "candidate_id": candidate_id,
        "model_name": model_name,
        "target_transformation": transformation,
        "split": split_name,
        **metrics,
    }
    groups = group_metrics(
        actual,
        predicted,
        candidate_id,
        model_name,
        split_name,
    )
    return detail, groups


def run_expanding_window_cv(
    training_data: pd.DataFrame,
    candidate_specs: Sequence[CandidateSpec],
    n_splits: int = 3,
    include_persistence: bool = True,
) -> pd.DataFrame:
    """Score candidates using training-only expanding-window folds."""
    folds = expanding_window_month_folds(training_data, n_splits)
    features = select_feature_matrix(training_data)
    targets = _target_values(training_data)
    rows = []

    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        fold_train_features = features.iloc[train_indices]
        fold_validation_features = features.iloc[validation_indices]
        fold_train_targets = targets[train_indices]
        fold_validation_targets = targets[validation_indices]

        if include_persistence:
            baseline = persistence_predictions(
                training_data.iloc[validation_indices]
            )
            rows.append({
                "candidate_id": PERSISTENCE_ID,
                "model_name": "Persistence",
                "target_transformation": "raw",
                "fold": fold_number,
                **calculate_metrics(fold_validation_targets, baseline),
            })

        for spec in candidate_specs:
            pipeline = fit_candidate(
                spec,
                fold_train_features,
                fold_train_targets,
            )
            predictions = predict_candidate(
                pipeline,
                fold_validation_features,
                spec.target_transformation,
            )
            rows.append({
                "candidate_id": spec.candidate_id,
                "model_name": spec.model_name,
                "target_transformation": spec.target_transformation,
                "fold": fold_number,
                **calculate_metrics(fold_validation_targets, predictions),
            })
    return pd.DataFrame(rows)


def summarize_cross_validation(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ("mae", "rmse", "r2", "median_absolute_error")
    summary = results.groupby(
        ["candidate_id", "model_name", "target_transformation"],
        as_index=False,
    )[list(metrics)].agg(["mean", "std"])
    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    return summary.rename(columns={
        "mae_mean": "cv_mae_mean",
        "mae_std": "cv_mae_std",
        "rmse_mean": "cv_rmse_mean",
        "rmse_std": "cv_rmse_std",
        "r2_mean": "cv_r2_mean",
        "r2_std": "cv_r2_std",
        "median_absolute_error_mean": "cv_median_absolute_error_mean",
        "median_absolute_error_std": "cv_median_absolute_error_std",
    })


def compare_candidates(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    candidate_specs: Sequence[CandidateSpec],
    include_persistence: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit on training rows and compare predictions on training/validation."""
    training_features = select_feature_matrix(training_data)
    validation_features = select_feature_matrix(validation_data)
    training_targets = _target_values(training_data)
    validation_targets = _target_values(validation_data)
    comparison_rows = []
    detail_rows = []
    group_rows = []
    validation_predictions = []

    def add_candidate(
        candidate_id: str,
        model_name: str,
        transformation: str,
        parameters: str,
        training_prediction: np.ndarray,
        validation_prediction: np.ndarray,
    ) -> None:
        train_metrics = calculate_metrics(training_targets, training_prediction)
        validation_metrics = calculate_metrics(
            validation_targets,
            validation_prediction,
        )
        comparison_rows.append({
            "candidate_id": candidate_id,
            "model_name": model_name,
            "target_transformation": transformation,
            "parameters": parameters,
            **{f"training_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        })
        train_detail, train_groups = _evaluate_predictions(
            training_data,
            training_targets,
            training_prediction,
            candidate_id,
            model_name,
            transformation,
            "Training",
        )
        validation_detail, validation_groups = _evaluate_predictions(
            validation_data,
            validation_targets,
            validation_prediction,
            candidate_id,
            model_name,
            transformation,
            "Validation",
        )
        detail_rows.extend((train_detail, validation_detail))
        group_rows.extend(train_groups)
        group_rows.extend(validation_groups)
        validation_predictions.append(_prediction_frame(
            validation_data,
            validation_targets,
            validation_prediction,
            candidate_id,
            model_name,
            transformation,
        ))

    if include_persistence:
        training_baseline = persistence_predictions(training_data)
        validation_baseline = persistence_predictions(validation_data)
        add_candidate(
            PERSISTENCE_ID,
            "Persistence",
            "raw",
            json.dumps({"feature": PERSISTENCE_FEATURE}, sort_keys=True),
            training_baseline,
            validation_baseline,
        )

    for spec in candidate_specs:
        pipeline = fit_candidate(spec, training_features, training_targets)
        training_prediction = predict_candidate(
            pipeline,
            training_features,
            spec.target_transformation,
        )
        validation_prediction = predict_candidate(
            pipeline,
            validation_features,
            spec.target_transformation,
        )
        add_candidate(
            spec.candidate_id,
            spec.model_name,
            spec.target_transformation,
            json.dumps(spec.parameter_dict, sort_keys=True),
            training_prediction,
            validation_prediction,
        )

    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(detail_rows),
        pd.DataFrame(group_rows),
        pd.concat(validation_predictions, ignore_index=True),
    )


def select_best_candidate(
    comparison: pd.DataFrame,
    validation_group_metrics: pd.DataFrame,
    cv_summary: pd.DataFrame,
) -> Tuple[str, str, pd.DataFrame]:
    """Select by validation MAE with persistence-group non-inferiority checks.

    A machine-learning candidate must beat persistence on overall validation
    MAE and must not have worse validation MAE in any CCU group represented in
    the validation split. Eligible candidates are then ranked by validation
    MAE, validation RMSE, train/validation MAE gap, and CV MAE variability.
    """
    required = {
        "candidate_id",
        "model_name",
        "training_mae",
        "validation_mae",
        "validation_rmse",
    }
    if not required.issubset(comparison.columns):
        raise ValueError("Candidate comparison is missing required metrics.")
    baseline_rows = comparison.loc[
        comparison["candidate_id"].eq(PERSISTENCE_ID)
    ]
    if len(baseline_rows) != 1:
        raise ValueError("Comparison must contain exactly one persistence baseline.")
    baseline = baseline_rows.iloc[0]

    validation_groups = validation_group_metrics.loc[
        validation_group_metrics["split"].eq("Validation")
    ]
    baseline_groups = validation_groups.loc[
        validation_groups["candidate_id"].eq(PERSISTENCE_ID)
    ].set_index("ccu_group")["mae"]
    represented_groups = baseline_groups.dropna().index.tolist()

    eligible_ids = []
    reasons = {}
    for _, row in comparison.iterrows():
        candidate_id = row["candidate_id"]
        if candidate_id == PERSISTENCE_ID:
            continue
        if not np.isfinite(row["validation_mae"]) or (
            row["validation_mae"] >= baseline["validation_mae"]
        ):
            reasons[candidate_id] = "Did not improve overall validation MAE over persistence."
            continue

        candidate_groups = validation_groups.loc[
            validation_groups["candidate_id"].eq(candidate_id)
        ].set_index("ccu_group")["mae"]
        group_is_noninferior = True
        for group in represented_groups:
            candidate_error = candidate_groups.get(group, np.nan)
            if not np.isfinite(candidate_error) or candidate_error > baseline_groups[group]:
                group_is_noninferior = False
                break
        if group_is_noninferior:
            eligible_ids.append(candidate_id)
            reasons[candidate_id] = (
                "Improved overall validation MAE and was no worse than persistence "
                "in each represented CCU group."
            )
        else:
            reasons[candidate_id] = (
                "Improved overall validation MAE but was worse than persistence "
                "in at least one represented CCU group."
            )

    comparison_result = comparison.copy()
    comparison_result["selection_eligible"] = comparison_result[
        "candidate_id"
    ].isin(eligible_ids)
    comparison_result["selection_reason"] = comparison_result["candidate_id"].map(
        reasons
    )

    if not eligible_ids:
        selected_id = PERSISTENCE_ID
        selection_reason = (
            "Persistence selected: no machine-learning candidate improved overall "
            "validation MAE while remaining non-inferior in all represented CCU groups."
        )
    else:
        cv_mae_std = cv_summary.set_index("candidate_id")["cv_mae_std"]
        eligible = comparison_result.loc[
            comparison_result["candidate_id"].isin(eligible_ids)
        ].copy()
        eligible["absolute_train_validation_mae_gap"] = (
            eligible["validation_mae"] - eligible["training_mae"]
        ).abs()
        eligible["cv_mae_std"] = eligible["candidate_id"].map(cv_mae_std)
        eligible = eligible.sort_values(
            [
                "validation_mae",
                "validation_rmse",
                "absolute_train_validation_mae_gap",
                "cv_mae_std",
            ],
            na_position="last",
            kind="mergesort",
        )
        selected_id = str(eligible.iloc[0]["candidate_id"])
        selection_reason = reasons[selected_id]

    comparison_result["selected"] = comparison_result[
        "candidate_id"
    ].eq(selected_id)
    comparison_result.loc[
        comparison_result["selected"],
        "selection_reason",
    ] = selection_reason
    return selected_id, selection_reason, comparison_result


def select_best_ml_candidate(
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
) -> Tuple[str, str, pd.DataFrame]:
    """Rank valid ML candidates using validation metrics and CV stability."""
    required = {
        "candidate_id",
        "model_name",
        "training_mae",
        "validation_mae",
        "validation_rmse",
    }
    if not required.issubset(comparison.columns):
        raise ValueError("ML candidate comparison is missing required metrics.")
    if comparison["candidate_id"].duplicated().any():
        raise ValueError("ML candidate comparison contains duplicate candidate IDs.")
    if comparison["candidate_id"].eq(PERSISTENCE_ID).any():
        raise ValueError("ML-only selection cannot include a Persistence candidate.")
    if not {"candidate_id", "cv_mae_std"}.issubset(cv_summary.columns):
        raise ValueError("Cross-validation summary is missing candidate CV metrics.")
    if cv_summary["candidate_id"].duplicated().any():
        raise ValueError("Cross-validation summary contains duplicate candidate IDs.")

    cv_metric_columns = [
        column for column in cv_summary.columns
        if column.startswith("cv_")
    ]
    cv_metrics = cv_summary.set_index("candidate_id")[cv_metric_columns]
    comparison_result = comparison.copy()
    for column in cv_metric_columns:
        comparison_result[column] = comparison_result["candidate_id"].map(
            cv_metrics[column]
        )

    comparison_metric_columns = [
        column for column in comparison_result.columns
        if column.startswith(("training_", "validation_"))
    ]
    metric_columns = comparison_metric_columns + cv_metric_columns
    valid_ids = []
    reasons = {}
    for index, row in comparison_result.iterrows():
        candidate_id = row["candidate_id"]
        invalid_metrics = [
            column for column in metric_columns
            if not np.isfinite(pd.to_numeric(row[column], errors="coerce"))
        ]
        if invalid_metrics:
            reasons[candidate_id] = (
                "Excluded because metrics are missing or non-finite: "
                + ", ".join(invalid_metrics)
                + "."
            )
            continue
        valid_ids.append(candidate_id)
        reasons[candidate_id] = (
            "Valid; ranked by validation MAE, validation RMSE, absolute "
            "training/validation MAE gap, then CV MAE standard deviation."
        )

    comparison_result["selection_eligible"] = comparison_result[
        "candidate_id"
    ].isin(valid_ids)
    comparison_result["selection_reason"] = comparison_result[
        "candidate_id"
    ].map(reasons)
    if not valid_ids:
        invalid_reasons = "; ".join(
            f"{candidate_id}: {reason}"
            for candidate_id, reason in reasons.items()
        )
        raise ValueError(
            "No ML candidate has valid finite metrics for selection. "
            + invalid_reasons
        )

    eligible = comparison_result.loc[
        comparison_result["selection_eligible"]
    ].copy()
    eligible["absolute_train_validation_mae_gap"] = (
        eligible["validation_mae"] - eligible["training_mae"]
    ).abs()
    eligible = eligible.sort_values(
        [
            "validation_mae",
            "validation_rmse",
            "absolute_train_validation_mae_gap",
            "cv_mae_std",
        ],
        kind="mergesort",
    )
    selected_id = str(eligible.iloc[0]["candidate_id"])
    selection_reason = (
        "Selected the valid ML candidate with the lowest validation MAE; "
        "ties were broken by validation RMSE, absolute train/validation MAE "
        "gap, and CV MAE standard deviation."
    )
    comparison_result["selected"] = comparison_result[
        "candidate_id"
    ].eq(selected_id)
    comparison_result.loc[
        comparison_result["selected"],
        "selection_reason",
    ] = selection_reason
    return selected_id, selection_reason, comparison_result


def retrain_selected_model(
    selected_candidate_id: str,
    candidate_specs: Sequence[CandidateSpec],
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
) -> MonthlyForecastingPredictor:
    """Refit the chosen configuration on training plus validation only."""
    combined = pd.concat(
        [training_data, validation_data],
        ignore_index=True,
    )
    if selected_candidate_id == PERSISTENCE_ID:
        return MonthlyForecastingPredictor(
            pipeline=None,
            target_transformation="raw",
            model_name="Persistence",
            training_rows=len(combined),
        )

    matching_specs = [
        spec for spec in candidate_specs
        if spec.candidate_id == selected_candidate_id
    ]
    if len(matching_specs) != 1:
        raise ValueError("Selected candidate must match exactly one model specification.")
    spec = matching_specs[0]
    pipeline = fit_candidate(
        spec,
        select_feature_matrix(combined),
        _target_values(combined),
    )
    return MonthlyForecastingPredictor(
        pipeline=pipeline,
        target_transformation=spec.target_transformation,
        model_name=spec.model_name,
        training_rows=len(combined),
    )


def _split_audit(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split_name, data in splits.items():
        bounds = SPLIT_BOUNDS[split_name]
        target_months = _parse_months(data["target_month"])
        rows.append({
            "split": split_name,
            "target_month_start": bounds[0],
            "target_month_end": bounds[1],
            "expected_rows": SPLIT_EXPECTED_COUNTS[split_name],
            "actual_rows": len(data),
            "row_count_matches_reference": (
                len(data) == SPLIT_EXPECTED_COUNTS[split_name]
            ),
            "minimum_target_month": (
                str(target_months.min()) if len(data) else ""
            ),
            "maximum_target_month": (
                str(target_months.max()) if len(data) else ""
            ),
        })
    return pd.DataFrame(rows)


def _feature_importance_table(
    final_model: MonthlyForecastingPredictor,
) -> pd.DataFrame:
    if final_model.pipeline is None:
        return pd.DataFrame(columns=["feature", "importance", "model_name"])
    estimator = final_model.pipeline.named_steps["regressor"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance", "model_name"])
    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": estimator.feature_importances_,
        "model_name": final_model.model_name,
    }).sort_values("importance", ascending=False)


def _safe_output_directories(report_dir: Path, model_dir: Path) -> None:
    existing = [path for path in (report_dir, model_dir) if path.exists()]
    if existing:
        raise FileExistsError(
            "Experiment destinations already exist; refusing to overwrite: "
            + ", ".join(str(path) for path in existing)
        )


def _save_comparison_figures(
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    selected_candidate_id: str,
    figure_dir: Path,
) -> None:
    model_rows = comparison.sort_values("validation_mae")
    figure, axis = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(model_rows))
    width = 0.4
    axis.bar(
        positions - width / 2,
        model_rows["validation_mae"],
        width,
        label="Validation MAE",
    )
    axis.bar(
        positions + width / 2,
        model_rows["validation_rmse"],
        width,
        label="Validation RMSE",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(model_rows["candidate_id"], rotation=80, ha="right")
    axis.set_yscale("log")
    axis.set(title="Validation model comparison", ylabel="Error (CCU, log axis)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "validation_model_comparison.png", dpi=150)
    plt.close(figure)

    validation_groups = group_metrics_table.loc[
        group_metrics_table["split"].eq("Validation")
        & group_metrics_table["candidate_id"].isin(
            [PERSISTENCE_ID, selected_candidate_id]
        )
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    for candidate_id, rows in validation_groups.groupby("candidate_id"):
        axis.plot(
            rows["ccu_group"],
            rows["mae"],
            marker="o",
            label=candidate_id,
        )
    axis.set(
        title="Validation MAE by fixed CCU group",
        xlabel="Actual-target CCU group",
        ylabel="MAE (CCU)",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "validation_mae_by_ccu_group.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 6))
    cv_rows = cv_summary.sort_values("cv_mae_mean")
    axis.bar(cv_rows["candidate_id"], cv_rows["cv_mae_mean"])
    axis.errorbar(
        np.arange(len(cv_rows)),
        cv_rows["cv_mae_mean"],
        yerr=cv_rows["cv_mae_std"].fillna(0),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axis.set_xticks(np.arange(len(cv_rows)))
    axis.set_xticklabels(cv_rows["candidate_id"], rotation=80, ha="right")
    axis.set(title="Expanding-window cross-validation MAE", ylabel="Mean MAE (CCU)")
    figure.tight_layout()
    figure.savefig(figure_dir / "cross_validation_comparison.png", dpi=150)
    plt.close(figure)

    _save_prediction_diagnostics(
        validation_predictions.loc[
            validation_predictions["candidate_id"].eq(selected_candidate_id)
        ],
        "Validation",
        figure_dir,
    )
    _save_prediction_diagnostics(test_predictions, "Test", figure_dir)


def _save_prediction_diagnostics(
    predictions: pd.DataFrame,
    split_name: str,
    figure_dir: Path,
) -> None:
    if predictions.empty:
        return
    actual = predictions["actual_target"].to_numpy(dtype=float)
    predicted = predictions["predicted_target"].to_numpy(dtype=float)
    residuals = actual - predicted

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predicted, alpha=0.2, s=8)
    lower = min(float(np.min(actual)), float(np.min(predicted)), 0.0)
    upper = max(float(np.max(actual)), float(np.max(predicted)), 1.0)
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="black")
    axis.set(
        title=f"{split_name}: actual versus predicted CCU",
        xlabel="Actual average CCU",
        ylabel="Predicted average CCU",
    )
    axis.set_xscale("symlog", linthresh=1)
    axis.set_yscale("symlog", linthresh=1)
    figure.tight_layout()
    figure.savefig(
        figure_dir / f"{split_name.lower()}_actual_vs_predicted.png",
        dpi=150,
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(residuals, bins=60, color="#4472C4")
    axis.set(
        title=f"{split_name}: residual distribution",
        xlabel="Residual (actual - predicted CCU)",
        ylabel="Rows",
    )
    figure.tight_layout()
    figure.savefig(
        figure_dir / f"{split_name.lower()}_residual_distribution.png",
        dpi=150,
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(predicted, residuals, alpha=0.2, s=8)
    axis.axhline(0, linestyle="--", color="black")
    axis.set(
        title=f"{split_name}: residuals versus predictions",
        xlabel="Predicted average CCU",
        ylabel="Residual (actual - predicted CCU)",
    )
    axis.set_xscale("symlog", linthresh=1)
    axis.set_yscale("symlog", linthresh=1)
    figure.tight_layout()
    figure.savefig(
        figure_dir / f"{split_name.lower()}_residuals_vs_predicted.png",
        dpi=150,
    )
    plt.close(figure)


def _markdown_table(data: pd.DataFrame) -> str:
    headers = list(data.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in data.iterrows():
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


def _write_report(
    path: Path,
    split_audit: pd.DataFrame,
    comparison: pd.DataFrame,
    selection_reason: str,
    detailed_metrics: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    xgboost_status: str,
    feature_importance: pd.DataFrame,
) -> None:
    selected = comparison.loc[comparison["selected"]].iloc[0]
    test_metrics = detailed_metrics.loc[
        detailed_metrics["split"].eq("Test")
    ]
    report = f"""# Monthly next-month average CCU model comparison

## Prediction task

The model predicts `target_avg_players` for the calendar month immediately
after the input month. This is a supervised regression problem because the
target is a nonnegative numerical CCU value.

## Features and preprocessing

Candidates use only these historical numerical features:

{", ".join(FEATURE_COLUMNS)}.

AppID and Name are retained for identification only. Target month, raw input
month, Dataset 1 metadata, listed-release game age, and the target itself are
not model features. Numerical missing values are median-imputed inside a
scikit-learn pipeline. Linear Regression and Ridge also scale after imputation.
Each cross-validation fold fits its own preprocessing pipeline on that fold's
training rows.

## Chronological data splits

{_markdown_table(split_audit)}

Rows are split by target month, never randomly. Expanding-window folds are made
from unique training target months, keeping each month wholly within one fold.
The persistence baseline predicts the next month using `input_avg_players`.

## Candidate comparison and selection

Both raw-target and log1p-target versions are compared for eligible machine
learning candidates. All metrics are evaluated after inverse transformation
on the original CCU scale. The fixed validation period selects the final
configuration; training scores are diagnostic only.

The selected configuration is **{selected["candidate_id"]}**. {selection_reason}

{_markdown_table(comparison.sort_values("validation_mae"))}

The selection rule requires a machine-learning candidate to improve overall
validation MAE over persistence and be no worse than persistence in each
represented validation CCU group. If no candidate meets both conditions,
persistence is retained. Remaining eligible candidates are ranked by
validation MAE, validation RMSE, train/validation MAE gap, and cross-validation
MAE variability. Test metrics are not used in this rule.

## CCU group performance

The groups use fixed training-derived boundaries: Low is target CCU <= 3.93,
Medium is 3.93 < target CCU <= 31.86, and High is target CCU > 31.86. The same
boundaries are used for validation and test.

{_markdown_table(group_metrics_table)}

## Final test evaluation

After selection, the selected configuration is refit on training plus
validation data, then evaluated on the untouched test period once.

{_markdown_table(test_metrics)}

## Optional XGBoost status

{xgboost_status}

## Feature importance

{_markdown_table(feature_importance) if not feature_importance.empty else "The selected final estimator does not expose feature importance."}

Tree-based feature importance describes how the estimator used the supplied
features; it does not establish causal influence.

## Figures

Figures are saved beside this report under `figures/`. Metrics remain on the
original CCU scale; logarithmic axes are used only where noted for display.

## Limitations

- The monthly observations repeatedly represent the same games.
- Dataset 1 metadata and game age are deliberately excluded from this first
  experiment.
- Median imputation can hide informative missingness; missing values are not
  treated as zero.
- Log1p training changes the relative error emphasis. All candidates are
  compared using original-scale metrics.
- Results apply to games with existing monthly observations, not cold-start
  games without CCU history.
"""
    path.write_text(report, encoding="utf-8")


def _write_ml_only_report(
    path: Path,
    split_audit: pd.DataFrame,
    comparison: pd.DataFrame,
    selected_id: str,
    selection_reason: str,
    detailed_metrics: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    xgboost_status: str,
    feature_importance: pd.DataFrame,
    candidate_count: int,
) -> None:
    selected = comparison.loc[comparison["candidate_id"].eq(selected_id)].iloc[0]
    test_metrics = detailed_metrics.loc[
        detailed_metrics["split"].eq("Test")
        & detailed_metrics["candidate_id"].eq(selected_id)
    ]
    selected_groups = group_metrics_table.loc[
        group_metrics_table["candidate_id"].eq(selected_id)
        & group_metrics_table["split"].isin(("Validation", "Test"))
    ]
    report = f"""# Monthly next-month average CCU: ML-only comparison

## Prediction task

This is a supervised monthly regression task. Each prediction estimates
`target_avg_players`, the average concurrent users in exactly the calendar
month after the input month.

## Candidates and preprocessing

This experiment compares {candidate_count} machine-learning candidate
configurations, using both raw and log1p target transformations. Persistence
is intentionally excluded because this experiment compares machine-learning
models only. No other non-ML baseline is used.

Candidates use only these historical numerical features:

{", ".join(FEATURE_COLUMNS)}.

Missing feature values are median-imputed inside each model pipeline. Linear
Regression and Ridge also scale features after imputation. Preprocessing is
fitted separately within each expanding-window CV fold.

## Chronological evaluation

{_markdown_table(split_audit)}

Rows are split by target month, never randomly. Expanding-window folds use
whole target months from the training period. Validation metrics are used for
model selection. The test period is accessed only after the selected
configuration is fixed and is used once for final evaluation.

## Validation-based selection

The selected candidate is **{selected_id}**. Its validation MAE is
{selected["validation_mae"]:.5g} CCU and its validation RMSE is
{selected["validation_rmse"]:.5g} CCU. {selection_reason}

Candidates with missing or non-finite training, validation, or CV metrics are
excluded, with the reason recorded in the comparison table. CCU-group
performance is reported for interpretation, but is not a selection gate.

{_markdown_table(comparison.sort_values("validation_mae"))}

## Selected model: final test metrics

After selection, this configuration was refit on training plus validation
data, then evaluated on the untouched test period.

{_markdown_table(test_metrics)}

## Selected model: CCU-group performance

The fixed groups are Low (target CCU <= 3.93), Medium (3.93 < target CCU <=
31.86), and High (target CCU > 31.86). Group metrics are descriptive and do
not affect selection.

{_markdown_table(selected_groups)}

## XGBoost availability

{xgboost_status}

## Feature importance

{_markdown_table(feature_importance) if not feature_importance.empty else "The selected estimator does not expose feature importance."}

Tree-based feature importance describes how the estimator used the supplied
features; it does not establish causal influence.

## Limitations

- The results apply to games with existing monthly CCU observations, not
  cold-start games without CCU history.
- Monthly rows repeatedly represent the same games, so rows are not
  independent observations.
- Median imputation can hide informative missingness; missing values are not
  treated as zero.
- Log1p training changes error emphasis. All candidates are evaluated after
  inverse transformation on the original CCU scale.
- Validation and test performance may differ; no accuracy claim is made
  without interpreting the measured results.
"""
    path.write_text(report, encoding="utf-8")


def _prediction_row_for_test(
    data: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    candidate_id: str,
    model_name: str,
    transformation: str,
) -> pd.DataFrame:
    return _prediction_frame(
        data,
        actual,
        predicted,
        candidate_id,
        model_name,
        transformation,
    )


def run_monthly_forecasting_models(
    dataset_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    n_cv_splits: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Run model comparison, select on validation, and test the selection once."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    reports_path = Path(report_dir) if report_dir else REPORT_DIR
    models_path = Path(model_dir) if model_dir else MODEL_DIR
    _safe_output_directories(reports_path, models_path)

    data = pd.read_csv(source_path)
    splits = chronological_split(data, verify_expected_counts=True)
    training = splits["training"]
    validation = splits["validation"]
    test = splits["test"]
    candidate_specs, xgboost_status = build_candidate_specs()

    cv_results = run_expanding_window_cv(
        training,
        candidate_specs,
        n_splits=n_cv_splits,
    )
    cv_summary = summarize_cross_validation(cv_results)
    (
        comparison,
        detailed_metrics,
        train_validation_groups,
        validation_predictions,
    ) = compare_candidates(training, validation, candidate_specs)
    selected_id, selection_reason, comparison = select_best_candidate(
        comparison,
        train_validation_groups,
        cv_summary,
    )
    final_model = retrain_selected_model(
        selected_id,
        candidate_specs,
        training,
        validation,
    )

    # Test targets and predictions are first accessed after the candidate is fixed.
    test_actual = _target_values(test)
    test_prediction = final_model.predict(test)
    test_predictions = _prediction_row_for_test(
        test,
        test_actual,
        test_prediction,
        selected_id,
        final_model.model_name,
        final_model.target_transformation,
    )
    test_baseline = persistence_predictions(test)
    if selected_id != PERSISTENCE_ID:
        test_predictions = pd.concat(
            [
                test_predictions,
                _prediction_row_for_test(
                    test,
                    test_actual,
                    test_baseline,
                    PERSISTENCE_ID,
                    "Persistence",
                    "raw",
                ),
            ],
            ignore_index=True,
        )

    test_detail_rows = []
    test_group_rows = []
    for candidate_id in dict.fromkeys((selected_id, PERSISTENCE_ID)):
        selected_predictions = test_predictions.loc[
            test_predictions["candidate_id"].eq(candidate_id)
        ]
        model_name = str(selected_predictions["model_name"].iloc[0])
        transformation = str(
            selected_predictions["target_transformation"].iloc[0]
        )
        detail, groups = _evaluate_predictions(
            test,
            test_actual,
            selected_predictions["predicted_target"].to_numpy(),
            candidate_id,
            model_name,
            transformation,
            "Test",
        )
        test_detail_rows.append(detail)
        test_group_rows.extend(groups)

    detailed_metrics = pd.concat(
        [detailed_metrics, pd.DataFrame(test_detail_rows)],
        ignore_index=True,
    )
    group_metrics_table = pd.concat(
        [train_validation_groups, pd.DataFrame(test_group_rows)],
        ignore_index=True,
    )
    split_audit = _split_audit(splits)
    feature_importance = _feature_importance_table(final_model)
    xgboost_table = pd.DataFrame([{
        "package": "xgboost",
        "status": xgboost_status,
    }])

    tables = {
        "model_comparison": comparison,
        "cross_validation_results": cv_results,
        "detailed_metrics": detailed_metrics,
        "ccu_group_metrics": group_metrics_table,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
        "feature_importance": feature_importance,
        "xgboost_status": xgboost_table,
    }

    reports_path.mkdir(parents=True)
    models_path.mkdir(parents=True)
    figures_path = reports_path / "figures"
    figures_path.mkdir()
    for name, table in tables.items():
        table.to_csv(reports_path / f"{name}.csv", index=False)
    _save_comparison_figures(
        comparison,
        cv_summary,
        group_metrics_table,
        validation_predictions,
        test_predictions.loc[
            test_predictions["candidate_id"].eq(selected_id)
        ],
        selected_id,
        figures_path,
    )
    _write_report(
        reports_path / REPORT_FILENAME,
        split_audit,
        comparison,
        selection_reason,
        detailed_metrics,
        group_metrics_table,
        xgboost_status,
        feature_importance,
    )
    joblib.dump(final_model, models_path / MODEL_FILENAME)
    return tables


def run_monthly_forecasting_models_ml_only(
    dataset_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    n_cv_splits: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Run the separate ML-only experiment without any non-ML baseline."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    reports_path = Path(report_dir) if report_dir else ML_ONLY_REPORT_DIR
    models_path = Path(model_dir) if model_dir else ML_ONLY_MODEL_DIR
    _safe_output_directories(reports_path, models_path)

    data = pd.read_csv(source_path)
    splits = chronological_split(data, verify_expected_counts=True)
    training = splits["training"]
    validation = splits["validation"]
    test = splits["test"]
    candidate_specs, xgboost_status = build_candidate_specs()

    cv_results = run_expanding_window_cv(
        training,
        candidate_specs,
        n_splits=n_cv_splits,
        include_persistence=False,
    )
    cv_summary = summarize_cross_validation(cv_results)
    (
        comparison,
        detailed_metrics,
        train_validation_groups,
        validation_predictions,
    ) = compare_candidates(
        training,
        validation,
        candidate_specs,
        include_persistence=False,
    )
    selected_id, selection_reason, comparison = select_best_ml_candidate(
        comparison,
        cv_summary,
    )
    final_model = retrain_selected_model(
        selected_id,
        candidate_specs,
        training,
        validation,
    )

    # Test targets are first accessed after the ML candidate is selected.
    test_actual = _target_values(test)
    test_prediction = final_model.predict(test)
    test_predictions = _prediction_row_for_test(
        test,
        test_actual,
        test_prediction,
        selected_id,
        final_model.model_name,
        final_model.target_transformation,
    )
    test_detail, test_groups = _evaluate_predictions(
        test,
        test_actual,
        test_prediction,
        selected_id,
        final_model.model_name,
        final_model.target_transformation,
        "Test",
    )
    detailed_metrics = pd.concat(
        [detailed_metrics, pd.DataFrame([test_detail])],
        ignore_index=True,
    )
    group_metrics_table = pd.concat(
        [train_validation_groups, pd.DataFrame(test_groups)],
        ignore_index=True,
    )
    split_audit = _split_audit(splits)
    feature_importance = _feature_importance_table(final_model)
    xgboost_table = pd.DataFrame([{
        "package": "xgboost",
        "status": xgboost_status,
    }])

    tables = {
        "model_comparison": comparison,
        "cross_validation_results": cv_results,
        "detailed_metrics": detailed_metrics,
        "ccu_group_metrics": group_metrics_table,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
        "feature_importance": feature_importance,
        "xgboost_status": xgboost_table,
    }

    reports_path.mkdir(parents=True)
    models_path.mkdir(parents=True)
    figures_path = reports_path / "figures"
    figures_path.mkdir()
    for name, table in tables.items():
        table.to_csv(reports_path / f"{name}.csv", index=False)
    _save_comparison_figures(
        comparison,
        cv_summary,
        group_metrics_table,
        validation_predictions,
        test_predictions,
        selected_id,
        figures_path,
    )
    _write_ml_only_report(
        reports_path / REPORT_FILENAME,
        split_audit,
        comparison,
        selected_id,
        selection_reason,
        detailed_metrics,
        group_metrics_table,
        xgboost_status,
        feature_importance,
        len(candidate_specs),
    )
    joblib.dump(final_model, models_path / MODEL_FILENAME)
    return tables


def main() -> None:
    tables = run_monthly_forecasting_models()
    print(f"Model candidates compared: {len(tables['model_comparison'])}")
    print(f"Reports: {REPORT_DIR}")
    print(f"Selected model artifact: {MODEL_DIR / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
