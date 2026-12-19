"""Metadata-enhanced models for monthly next-calendar-month Steam CCU."""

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
from scipy.sparse import csr_matrix, issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from src.launch_advisor import monthly_forecasting_models as shared


PROJECT_ROOT = shared.PROJECT_ROOT
DATASET_PATH = shared.DATASET_PATH
REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_metadata_models"
MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting_metadata"
NUMERICAL_ONLY_REPORT_DIR = shared.ML_ONLY_REPORT_DIR
MODEL_FILENAME = "final_model.joblib"
REPORT_FILENAME = "monthly_forecasting_metadata_models_report.md"
RANDOM_STATE = shared.RANDOM_STATE
TARGET_COLUMN = shared.TARGET_COLUMN
IDENTIFIER_COLUMNS = shared.IDENTIFIER_COLUMNS
HISTORICAL_FEATURES = shared.FEATURE_COLUMNS
MULTILABEL_FEATURES = ("Genres", "Categories")
PLATFORM_FEATURES = ("Windows", "Mac", "Linux")
METADATA_NUMERIC_FEATURES = ("Price", "Required age", "game_age_months")
NUMERIC_FEATURES = HISTORICAL_FEATURES + METADATA_NUMERIC_FEATURES
MODEL_FEATURES = (
    HISTORICAL_FEATURES
    + MULTILABEL_FEATURES
    + METADATA_NUMERIC_FEATURES[:2]
    + PLATFORM_FEATURES
    + ("game_age_months",)
)
REQUIRED_COLUMNS = set(
    MODEL_FEATURES + IDENTIFIER_COLUMNS + (TARGET_COLUMN,)
)
XGBOOST_PARAMETERS = {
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
}


class MultiLabelIndicatorEncoder(BaseEstimator, TransformerMixin):
    """Encode comma-separated labels with training-only binary indicators."""

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(MULTILABEL_FEATURES):
            raise ValueError(
                "Multi-label input must contain Genres and Categories columns."
            )
        self.classes_by_column_ = [
            tuple(sorted({
                label
                for value in values[:, column_index]
                for label in parse_multilabel_value(value)
            }))
            for column_index in range(values.shape[1])
        ]
        self.class_indices_ = [
            {label: index for index, label in enumerate(classes)}
            for classes in self.classes_by_column_
        ]
        self.feature_names_in_ = np.asarray(
            MULTILABEL_FEATURES,
            dtype=object,
        )
        return self

    def transform(self, X):
        if not hasattr(self, "classes_by_column_"):
            raise ValueError("The multi-label encoder must be fitted first.")
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(MULTILABEL_FEATURES):
            raise ValueError(
                "Multi-label input must contain Genres and Categories columns."
            )

        row_indices = []
        column_indices = []
        for column_index in range(len(MULTILABEL_FEATURES)):
            classes = self.class_indices_[column_index]
            missing_column = sum(
                len(column_classes) + 1
                for column_classes in self.classes_by_column_[:column_index]
            ) + len(self.classes_by_column_[column_index])
            column_offset = sum(
                len(column_classes) + 1
                for column_classes in self.classes_by_column_[:column_index]
            )
            for row_index, value in enumerate(values[:, column_index]):
                labels = parse_multilabel_value(value)
                if is_missing_multilabel_value(value):
                    row_indices.append(row_index)
                    column_indices.append(missing_column)
                for label in labels:
                    class_index = classes.get(label)
                    if class_index is not None:
                        row_indices.append(row_index)
                        column_indices.append(column_offset + class_index)

        total_columns = sum(
            len(classes) + 1 for classes in self.classes_by_column_
        )
        return csr_matrix(
            (
                np.ones(len(row_indices), dtype=np.float32),
                (row_indices, column_indices),
            ),
            shape=(values.shape[0], total_columns),
            dtype=np.float32,
        )

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "classes_by_column_"):
            raise ValueError("The multi-label encoder must be fitted first.")
        names = []
        for feature_name, classes in zip(
            MULTILABEL_FEATURES,
            self.classes_by_column_,
        ):
            names.extend(f"{feature_name}={label}" for label in classes)
            names.append(f"{feature_name}__missing")
        return np.asarray(names, dtype=object)


class PlatformBooleanEncoder(BaseEstimator, TransformerMixin):
    """Convert platform booleans to 0/1 while keeping missing values missing."""

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(PLATFORM_FEATURES):
            raise ValueError("Platform input must contain Windows, Mac, and Linux.")
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(PLATFORM_FEATURES):
            raise ValueError("Platform input must contain Windows, Mac, and Linux.")
        converted = np.empty(values.shape, dtype=float)
        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                converted[row_index, column_index] = _platform_value(
                    values[row_index, column_index]
                )
        return converted

    def get_feature_names_out(self, input_features=None):
        return np.asarray(PLATFORM_FEATURES, dtype=object)


class AdaptiveTruncatedSVD(BaseEstimator, TransformerMixin):
    """Compress sparse labels for HistGradientBoosting's dense-input API."""

    def __init__(self, maximum_components=32, random_state=RANDOM_STATE):
        self.maximum_components = maximum_components
        self.random_state = random_state

    def fit(self, X, y=None):
        rows, columns = X.shape
        component_count = min(
            self.maximum_components,
            max(1, columns - 1),
            max(1, rows - 1),
        )
        self.svd_ = None
        if columns > 1 and rows > 1:
            self.svd_ = TruncatedSVD(
                n_components=component_count,
                random_state=self.random_state,
            ).fit(X)
        self.n_components_ = component_count if self.svd_ is not None else columns
        return self

    def transform(self, X):
        if not hasattr(self, "n_components_"):
            raise ValueError("The categorical reducer must be fitted first.")
        if self.svd_ is not None:
            return self.svd_.transform(X)
        if issparse(X):
            return X.toarray()
        return np.asarray(X)

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "n_components_"):
            raise ValueError("The categorical reducer must be fitted first.")
        return np.asarray(
            [f"category_component_{index + 1}" for index in range(self.n_components_)],
            dtype=object,
        )


class MetadataForecastingPredictor:
    """Saved model wrapper that returns nonnegative CCU on the original scale."""

    def __init__(
        self,
        pipeline: Pipeline,
        target_transformation: str,
        model_name: str,
        training_rows: int,
    ) -> None:
        self.pipeline = pipeline
        self.target_transformation = target_transformation
        self.model_name = model_name
        self.training_rows_ = training_rows

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        return predict_candidate(
            self.pipeline,
            data,
            self.target_transformation,
        )


def is_missing_multilabel_value(value) -> bool:
    if value is None or pd.isna(value):
        return True
    return isinstance(value, str) and not value.strip()


def parse_multilabel_value(value) -> List[str]:
    """Split comma-separated labels, trimming whitespace and removing repeats."""
    if is_missing_multilabel_value(value):
        return []
    labels = [label.strip() for label in str(value).split(",")]
    return list(dict.fromkeys(label for label in labels if label))


def _platform_value(value) -> float:
    if value is None or pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value in (0, 1):
            return float(value)
        raise ValueError(f"Invalid platform indicator value: {value!r}.")
    normalized = str(value).strip().lower()
    if normalized in ("true", "1"):
        return 1.0
    if normalized in ("false", "0"):
        return 0.0
    raise ValueError(f"Invalid platform indicator value: {value!r}.")


def select_metadata_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select the approved historical and Dataset 1 model inputs only."""
    missing = set(MODEL_FEATURES) - set(data.columns)
    if missing:
        raise ValueError(
            "Data is missing metadata model features: "
            + ", ".join(sorted(missing))
        )
    features = data.loc[:, list(MODEL_FEATURES)].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in PLATFORM_FEATURES:
        features[column] = features[column].map(_platform_value)
    return features


def build_preprocessor(model_name: str) -> ColumnTransformer:
    """Build fold-fitted imputers and encoders without dense one-hot expansion."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )),
    ])
    platform_pipeline = Pipeline([
        ("encode", PlatformBooleanEncoder()),
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )),
    ])
    categorical_steps = [("encode", MultiLabelIndicatorEncoder())]
    if model_name == "HistGradientBoosting":
        categorical_steps.append(("reduce", AdaptiveTruncatedSVD()))
    categorical_pipeline = Pipeline(categorical_steps)
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("platform", platform_pipeline, list(PLATFORM_FEATURES)),
            ("multilabel", categorical_pipeline, list(MULTILABEL_FEATURES)),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def _load_xgboost_regressor():
    try:
        module = importlib.import_module("xgboost")
        regressor = getattr(module, "XGBRegressor")
        regressor(**XGBOOST_PARAMETERS)
        version = getattr(module, "__version__", "unknown version")
        return regressor, f"available ({version})"
    except (ImportError, OSError, AttributeError, TypeError, ValueError) as error:
        return None, f"unavailable or incompatible: {error}"


def build_candidate_specs(
    include_xgboost: Optional[bool] = None,
) -> Tuple[List[shared.CandidateSpec], str]:
    """Create one fixed configuration per model and both target scales."""
    candidates: List[shared.CandidateSpec] = []

    configurations = [
        ("Ridge", "alpha_1_0", {"alpha": 1.0}, True),
        (
            "Random Forest",
            "moderate",
            {
                "max_depth": 18,
                "max_features": 0.8,
                "min_samples_leaf": 10,
                "min_samples_split": 20,
                "n_estimators": 40,
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            },
            False,
        ),
        (
            "Extra Trees",
            "moderate",
            {
                "max_depth": 18,
                "max_features": 0.8,
                "min_samples_leaf": 10,
                "min_samples_split": 20,
                "n_estimators": 60,
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            },
            False,
        ),
        (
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
        ),
    ]
    xgboost_status = "not checked"
    if include_xgboost is not False:
        xgboost_regressor, xgboost_status = _load_xgboost_regressor()
        if xgboost_regressor is not None:
            configurations.append((
                "XGBoost",
                "moderate",
                XGBOOST_PARAMETERS,
                False,
            ))

    for model_name, config_label, parameters, scale_features in configurations:
        model_slug = model_name.lower().replace(" ", "_")
        for transformation in ("raw", "log1p"):
            candidates.append(shared.CandidateSpec(
                candidate_id=f"{model_slug}_{config_label}_{transformation}",
                model_name=model_name,
                target_transformation=transformation,
                parameters=tuple(sorted(parameters.items())),
                scale_features=scale_features,
            ))
    return candidates, xgboost_status


def _build_estimator(spec: shared.CandidateSpec):
    parameters = spec.parameter_dict
    if spec.model_name == "Ridge":
        return Ridge(**parameters)
    if spec.model_name == "Random Forest":
        return RandomForestRegressor(**parameters)
    if spec.model_name == "Extra Trees":
        return ExtraTreesRegressor(**parameters)
    if spec.model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(**parameters)
    if spec.model_name == "XGBoost":
        regressor, status = _load_xgboost_regressor()
        if regressor is None:
            raise RuntimeError(status)
        return regressor(**parameters)
    raise ValueError(f"Unsupported metadata model: {spec.model_name!r}.")


def make_candidate_pipeline(spec: shared.CandidateSpec) -> Pipeline:
    steps = [("preprocessor", build_preprocessor(spec.model_name))]
    if spec.scale_features:
        steps.append(("scaler", StandardScaler(with_mean=False)))
    steps.append(("regressor", _build_estimator(spec)))
    return Pipeline(steps)


def fit_candidate(
    spec: shared.CandidateSpec,
    data: pd.DataFrame,
) -> Pipeline:
    pipeline = make_candidate_pipeline(spec)
    features = select_metadata_features(data)
    targets = shared._target_values(data)
    pipeline.fit(
        features,
        shared.transform_targets(targets, spec.target_transformation),
    )
    return pipeline


def retrain_selected_model(
    selected_spec: shared.CandidateSpec,
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
) -> MetadataForecastingPredictor:
    combined = pd.concat(
        [training_data, validation_data],
        ignore_index=True,
    )
    pipeline = fit_candidate(selected_spec, combined)
    return MetadataForecastingPredictor(
        pipeline=pipeline,
        target_transformation=selected_spec.target_transformation,
        model_name=selected_spec.model_name,
        training_rows=len(combined),
    )


def inverse_target_predictions(
    values: Union[pd.Series, np.ndarray, Sequence[float]],
    transformation: str,
) -> np.ndarray:
    """Return original-scale nonnegative CCU, clipping negative forecasts at zero."""
    predictions = shared.inverse_target_predictions(values, transformation)
    return np.maximum(predictions, 0.0)


def predict_candidate(
    pipeline: Pipeline,
    data: pd.DataFrame,
    transformation: str,
) -> np.ndarray:
    features = select_metadata_features(data)
    transformed_predictions = pipeline.predict(features)
    return inverse_target_predictions(
        transformed_predictions,
        transformation,
    )


def _empty_metrics() -> Dict[str, float]:
    return {
        "mae": np.nan,
        "rmse": np.nan,
        "r2": np.nan,
        "median_absolute_error": np.nan,
    }


def _candidate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Tuple[Dict[str, float], Optional[str]]:
    if predicted.shape != actual.shape:
        return _empty_metrics(), "prediction length does not match target length"
    if not np.isfinite(predicted).all():
        return _empty_metrics(), "predictions contain non-finite values"
    return shared.calculate_metrics(actual, predicted), None


def _group_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    candidate_id: str,
    model_name: str,
    split_name: str,
) -> List[Dict[str, object]]:
    if np.isfinite(predicted).all():
        return shared.group_metrics(
            actual,
            predicted,
            candidate_id,
            model_name,
            split_name,
        )
    labels = shared.assign_ccu_groups(actual)
    rows = []
    for group in ("Low", "Medium", "High"):
        selected = labels.eq(group).fillna(False).to_numpy()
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
            **_empty_metrics(),
        })
    return rows


def run_expanding_window_cv(
    training_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
    n_splits: int = 3,
) -> pd.DataFrame:
    """Evaluate every candidate with a newly fitted pipeline per fold."""
    folds = shared.expanding_window_month_folds(training_data, n_splits)
    targets = shared._target_values(training_data)
    rows = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        folds,
        start=1,
    ):
        fold_training = training_data.iloc[train_indices]
        fold_validation = training_data.iloc[validation_indices]
        validation_targets = targets[validation_indices]
        for spec in candidate_specs:
            candidate_error = ""
            try:
                pipeline = fit_candidate(spec, fold_training)
                predictions = predict_candidate(
                    pipeline,
                    fold_validation,
                    spec.target_transformation,
                )
                metrics, error = _candidate_metrics(
                    validation_targets,
                    predictions,
                )
                candidate_error = error or ""
            except (ValueError, TypeError, RuntimeError, FloatingPointError) as error:
                predictions = np.full(len(fold_validation), np.nan)
                metrics = _empty_metrics()
                candidate_error = str(error)
            rows.append({
                "candidate_id": spec.candidate_id,
                "model_name": spec.model_name,
                "target_transformation": spec.target_transformation,
                "fold": fold_number,
                **metrics,
                "candidate_error": candidate_error,
            })
    return pd.DataFrame(rows)


def summarize_cross_validation(results: pd.DataFrame) -> pd.DataFrame:
    summary = shared.summarize_cross_validation(results)
    if "candidate_error" not in results:
        return summary
    failed_ids = results.loc[
        results["candidate_error"].astype("string").fillna("").ne(""),
        "candidate_id",
    ].unique()
    metric_columns = [
        column for column in summary.columns
        if column.startswith("cv_")
    ]
    summary.loc[
        summary["candidate_id"].isin(failed_ids),
        metric_columns,
    ] = np.nan
    return summary


def compare_candidates(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit on training rows and return model, group, and prediction tables."""
    training_targets = shared._target_values(training_data)
    validation_targets = shared._target_values(validation_data)
    comparison_rows = []
    detailed_rows = []
    group_rows = []
    validation_predictions = []

    for spec in candidate_specs:
        candidate_error = ""
        try:
            pipeline = fit_candidate(spec, training_data)
            training_prediction = predict_candidate(
                pipeline,
                training_data,
                spec.target_transformation,
            )
            validation_prediction = predict_candidate(
                pipeline,
                validation_data,
                spec.target_transformation,
            )
        except (ValueError, TypeError, RuntimeError, FloatingPointError) as error:
            training_prediction = np.full(len(training_data), np.nan)
            validation_prediction = np.full(len(validation_data), np.nan)
            candidate_error = str(error)

        training_metrics, training_error = _candidate_metrics(
            training_targets,
            training_prediction,
        )
        validation_metrics, validation_error = _candidate_metrics(
            validation_targets,
            validation_prediction,
        )
        candidate_error = "; ".join(filter(
            None,
            (candidate_error, training_error, validation_error),
        ))
        parameters = spec.parameter_dict
        comparison_rows.append({
            "candidate_id": spec.candidate_id,
            "model_name": spec.model_name,
            "target_transformation": spec.target_transformation,
            "parameters": json_parameters(parameters),
            **{
                f"training_{key}": value
                for key, value in training_metrics.items()
            },
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
            "candidate_error": candidate_error,
        })
        detailed_rows.extend([
            {
                "candidate_id": spec.candidate_id,
                "model_name": spec.model_name,
                "target_transformation": spec.target_transformation,
                "split": "Training",
                **training_metrics,
            },
            {
                "candidate_id": spec.candidate_id,
                "model_name": spec.model_name,
                "target_transformation": spec.target_transformation,
                "split": "Validation",
                **validation_metrics,
            },
        ])
        group_rows.extend(_group_metrics(
            training_targets,
            training_prediction,
            spec.candidate_id,
            spec.model_name,
            "Training",
        ))
        group_rows.extend(_group_metrics(
            validation_targets,
            validation_prediction,
            spec.candidate_id,
            spec.model_name,
            "Validation",
        ))
        validation_predictions.append(_prediction_frame(
            validation_data,
            validation_targets,
            validation_prediction,
            spec,
        ))

    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(detailed_rows),
        pd.DataFrame(group_rows),
        pd.concat(validation_predictions, ignore_index=True),
    )


def json_parameters(parameters: Dict[str, object]) -> str:
    return json.dumps(parameters, sort_keys=True)


def _prediction_frame(
    metadata: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    spec: shared.CandidateSpec,
) -> pd.DataFrame:
    predictions = metadata.loc[:, list(IDENTIFIER_COLUMNS)].copy()
    predictions["actual_target"] = actual
    predictions["predicted_target"] = predicted
    predictions["candidate_id"] = spec.candidate_id
    predictions["model_name"] = spec.model_name
    predictions["target_transformation"] = spec.target_transformation
    return predictions


def feature_importance_table(
    model: MetadataForecastingPredictor,
) -> pd.DataFrame:
    pipeline = model.pipeline
    estimator = pipeline.named_steps["regressor"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance", "model_name"])
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = estimator.feature_importances_
    if len(names) != len(importances):
        raise ValueError("Feature importance count does not match transformed features.")
    return pd.DataFrame({
        "feature": names,
        "importance": importances,
        "model_name": model.model_name,
    }).sort_values("importance", ascending=False)


def preprocessing_audit(
    pipeline: Pipeline,
    selected_spec: shared.CandidateSpec,
    fit_rows: int,
) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    categorical_pipeline = preprocessor.named_transformers_["multilabel"]
    encoder = categorical_pipeline.named_steps["encode"]
    rows = [
        {
            "feature_group": "historical and metadata numeric",
            "features": ", ".join(NUMERIC_FEATURES),
            "method": "Median imputation",
            "fit_rows": fit_rows,
            "details": "Fitted on training plus validation for final model; CV refits per fold.",
        },
        {
            "feature_group": "platform support",
            "features": ", ".join(PLATFORM_FEATURES),
            "method": "Boolean to 0/1, then median imputation",
            "fit_rows": fit_rows,
            "details": "Missing values remain missing until the pipeline imputer.",
        },
        {
            "feature_group": "Genres and Categories",
            "features": ", ".join(MULTILABEL_FEATURES),
            "method": "Trimmed multi-label binary indicators",
            "fit_rows": fit_rows,
            "details": (
                f"Training vocabulary sizes: Genres={len(encoder.classes_by_column_[0])}, "
                f"Categories={len(encoder.classes_by_column_[1])}; unknown labels ignored; "
                "missing values have separate indicators."
            ),
        },
    ]
    if selected_spec.model_name == "HistGradientBoosting":
        reducer = categorical_pipeline.named_steps["reduce"]
        rows.append({
            "feature_group": "categorical dimensionality",
            "features": "Genres and Categories indicators",
            "method": "Adaptive TruncatedSVD",
            "fit_rows": fit_rows,
            "details": (
                f"{reducer.n_components_} dense components for HistGradientBoosting, "
                "which does not accept sparse input."
            ),
        })
    if selected_spec.model_name == "Ridge":
        rows.append({
            "feature_group": "all transformed features",
            "features": "All pipeline output",
            "method": "StandardScaler(with_mean=False)",
            "fit_rows": fit_rows,
            "details": "Centering is disabled to preserve sparse matrices.",
        })
    return pd.DataFrame(rows)


def _experiment_comparison(
    selected_id: str,
    comparison: pd.DataFrame,
    detailed_metrics: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    split_audit: pd.DataFrame,
    numeric_report_dir: Path = NUMERICAL_ONLY_REPORT_DIR,
) -> pd.DataFrame:
    """Compare selected metadata results with immutable numeric-only outputs."""
    file_names = (
        "model_comparison.csv",
        "detailed_metrics.csv",
        "ccu_group_metrics.csv",
        "split_audit.csv",
    )
    missing_files = [
        name for name in file_names
        if not (numeric_report_dir / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "The completed numerical-only report is incomplete: "
            + ", ".join(missing_files)
        )

    old_comparison, old_details, old_groups, old_splits = (
        pd.read_csv(numeric_report_dir / name)
        for name in file_names
    )
    old_selected_rows = old_comparison.loc[old_comparison["selected"].astype(bool)]
    new_selected_rows = comparison.loc[comparison["candidate_id"].eq(selected_id)]
    if len(old_selected_rows) != 1 or len(new_selected_rows) != 1:
        raise ValueError("Expected one selected model in each experiment.")
    old_selected = old_selected_rows.iloc[0]
    new_selected = new_selected_rows.iloc[0]
    old_selected_id = old_selected["candidate_id"]

    expected_bounds = {
        name: (bounds[0], bounds[1], shared.SPLIT_EXPECTED_COUNTS[name])
        for name, bounds in shared.SPLIT_BOUNDS.items()
    }
    for audit in (old_splits, split_audit):
        for _, row in audit.iterrows():
            expected = expected_bounds[row["split"]]
            actual_start = row["target_month_start"]
            if pd.isna(actual_start):
                actual_start = ""
            if (
                actual_start != expected[0]
                or row["target_month_end"] != expected[1]
                or int(row["actual_rows"]) != expected[2]
            ):
                raise ValueError(
                    "Numerical-only and metadata experiment splits must match "
                    "the audited chronological boundaries."
                )

    old_test = old_details.loc[
        old_details["candidate_id"].eq(old_selected_id)
        & old_details["split"].eq("Test")
    ]
    new_test = detailed_metrics.loc[
        detailed_metrics["candidate_id"].eq(selected_id)
        & detailed_metrics["split"].eq("Test")
    ]
    if len(old_test) != 1 or len(new_test) != 1:
        raise ValueError("Expected one final test-metrics row per selected model.")
    old_test = old_test.iloc[0]
    new_test = new_test.iloc[0]

    rows = []

    def add_metric(scope, group, metric, old_value, new_value):
        improvement = np.nan
        if metric == "MAE" and pd.notna(old_value) and old_value != 0:
            improvement = (old_value - new_value) / old_value * 100.0
        rows.append({
            "scope": scope,
            "group": group,
            "metric": metric,
            "numerical_only": old_value,
            "metadata_enhanced": new_value,
            "mae_improvement_percent": improvement,
        })

    rows.extend([
        {
            "scope": "Selection",
            "group": "Selected configuration",
            "metric": "Model family",
            "numerical_only": old_selected["model_name"],
            "metadata_enhanced": new_selected["model_name"],
            "mae_improvement_percent": np.nan,
        },
        {
            "scope": "Selection",
            "group": "Selected configuration",
            "metric": "Target transformation",
            "numerical_only": old_selected["target_transformation"],
            "metadata_enhanced": new_selected["target_transformation"],
            "mae_improvement_percent": np.nan,
        },
    ])
    add_metric(
        "Validation",
        "Overall",
        "MAE",
        old_selected["validation_mae"],
        new_selected["validation_mae"],
    )
    add_metric(
        "Validation",
        "Overall",
        "RMSE",
        old_selected["validation_rmse"],
        new_selected["validation_rmse"],
    )
    for metric, old_column, new_column in (
        ("MAE", "mae", "mae"),
        ("RMSE", "rmse", "rmse"),
        ("R2", "r2", "r2"),
    ):
        add_metric(
            "Test",
            "Overall",
            metric,
            old_test[old_column],
            new_test[new_column],
        )
    for split_name in ("Validation", "Test"):
        old_group_rows = old_groups.loc[
            old_groups["candidate_id"].eq(old_selected_id)
            & old_groups["split"].eq(split_name)
        ].set_index("ccu_group")
        new_group_rows = group_metrics_table.loc[
            group_metrics_table["candidate_id"].eq(selected_id)
            & group_metrics_table["split"].eq(split_name)
        ].set_index("ccu_group")
        for group in ("Low", "Medium", "High"):
            if group not in old_group_rows.index or group not in new_group_rows.index:
                raise ValueError(
                    f"Missing {split_name} {group} group metric for comparison."
                )
            add_metric(
                split_name,
                group,
                "MAE",
                old_group_rows.loc[group, "mae"],
                new_group_rows.loc[group, "mae"],
            )
    return pd.DataFrame(rows)


def _comparison_conclusions(comparison: pd.DataFrame) -> str:
    def change_for(scope, group, metric="MAE"):
        row = comparison.loc[
            comparison["scope"].eq(scope)
            & comparison["group"].eq(group)
            & comparison["metric"].eq(metric)
        ].iloc[0]
        return float(row["mae_improvement_percent"])

    validation_change = change_for("Validation", "Overall")
    test_change = change_for("Test", "Overall")
    validation_groups = [
        change_for("Validation", group)
        for group in ("Low", "Medium", "High")
    ]
    test_groups = [
        change_for("Test", group)
        for group in ("Low", "Medium", "High")
    ]
    consistency = (
        "Metadata reduced MAE in all three groups on both validation and test."
        if all(value > 0 for value in validation_groups + test_groups)
        else (
            "Metadata did not reduce MAE in every CCU group on both periods; "
            "the group table shows where performance improved or deteriorated."
        )
    )
    overall = (
        "Metadata improved"
        if validation_change > 0 and test_change > 0
        else "Metadata did not improve MAE on both validation and test"
    )
    return (
        f"{overall}: validation MAE changed by {validation_change:.2f}% and "
        f"test MAE changed by {test_change:.2f}% versus the numerical-only "
        f"experiment. {consistency}"
    )


def _write_report(
    path: Path,
    comparison: pd.DataFrame,
    selected_id: str,
    selection_reason: str,
    detailed_metrics: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    split_audit: pd.DataFrame,
    experiment_comparison: pd.DataFrame,
    xgboost_status: str,
    candidate_count: int,
    family_count: int,
) -> None:
    selected = comparison.loc[comparison["candidate_id"].eq(selected_id)].iloc[0]
    test_metrics = detailed_metrics.loc[
        detailed_metrics["candidate_id"].eq(selected_id)
        & detailed_metrics["split"].eq("Test")
    ]
    selected_groups = group_metrics_table.loc[
        group_metrics_table["candidate_id"].eq(selected_id)
        & group_metrics_table["split"].isin(("Validation", "Test"))
    ]
    report = f"""# Monthly next-month average CCU: metadata-enhanced experiment

## Prediction task

This is a supervised monthly regression task for known games with monthly CCU
history. It predicts `target_avg_players`, the average concurrent users in
exactly the calendar month after the input month. This is not cold-start launch
prediction.

## Features and metadata timing limitation

The model uses the same historical numerical CCU features as the numerical-only
experiment, plus Genres, Categories, Price, Windows, Mac, Linux, Required age,
and `game_age_months`. AppID, Name, target month, target, developers,
publishers, language fields, first-observed dates, and metadata diagnostics
are not model inputs. Dataset 3 patch notes are not used.

Dataset 1 is a current/static metadata snapshot, not a verified historical
snapshot for every input month. Genres, categories, price, platform support,
and required age may have changed after an input month. Metadata may therefore
introduce temporal information leakage. This comparison measures whether the
available Dataset 1 metadata improves results, but it cannot prove that every
metadata value was historically available. It is not a fully historical
backtest of metadata.

## Chronological evaluation

{shared._markdown_table(split_audit)}

The existing chronological train, validation, and test boundaries and
expanding-window CV strategy are reused. Preprocessing is fitted independently
inside each fold. Validation results select the model; test targets are first
used after selection.

## Preprocessing and candidate comparison

Comma-separated Genres and Categories are split into trimmed labels and
encoded as binary indicators. Encoders learn their vocabularies from training
data only; unknown validation or test labels are ignored, and missing values
have explicit indicators. Price, Required age, and game age use numeric
median imputation. Platform booleans are converted to 0/1, while missing
values stay missing until median imputation. Zero prices and negative game
ages are retained.

HistGradientBoosting requires dense input, so its sparse multi-label block is
compressed with fold-fitted TruncatedSVD to at most 32 components. Other tree
models and Ridge retain the sparse indicator representation. Ridge uses
scaling with centering disabled to avoid densifying sparse data.

This experiment compares {candidate_count} fixed machine-learning
configurations across {family_count} available model families, each with raw
and log1p target transformations. There are five families when XGBoost is
available. The target is transformed only during fit;
predictions are returned to the original CCU scale and clipped at zero.
Candidates with missing or non-finite metrics are excluded, with reasons in
the comparison table.

## Validation-based model selection

Selected candidate: **{selected_id}** ({selected["model_name"]},
{selected["target_transformation"]}). Validation MAE:
{selected["validation_mae"]:.5g} CCU; validation RMSE:
{selected["validation_rmse"]:.5g} CCU. {selection_reason}

CCU-group metrics are diagnostic only and are not a selection gate. The
tie-breakers are validation RMSE, absolute training/validation MAE gap, then
cross-validation MAE standard deviation. Test results are not used to select
models or tune configurations.

{shared._markdown_table(comparison.sort_values("validation_mae"))}

## Comparison with numerical-only ML experiment

The comparison uses the already generated numerical-only ML report artifacts
and checks that its split boundaries and row counts match this experiment.
Positive MAE change percentages mean the metadata-enhanced model reduced MAE;
negative values mean MAE increased.

{_comparison_conclusions(experiment_comparison)}

{shared._markdown_table(experiment_comparison)}

## Selected model final test metrics

The selected pipeline was refit on training plus validation before its single
final evaluation on the untouched test period.

{shared._markdown_table(test_metrics)}

## Selected model validation/test CCU-group metrics

The fixed training-derived groups are Low (target CCU <= 3.93), Medium
(3.93 < target CCU <= 31.86), and High (target CCU > 31.86). Group metrics
remain diagnostic and do not determine eligibility.

{shared._markdown_table(selected_groups)}

## XGBoost availability

{xgboost_status}

## Limitations

- Historical availability of current Dataset 1 metadata is not verified.
- The metadata comparison is not a fully historical metadata backtest.
- Monthly rows repeat games and are not independent observations.
- Median imputation can hide informative missingness.
- TruncatedSVD makes the categorical representation usable by
  HistGradientBoosting but reduces label-level interpretability.
- Model performance on this historical population does not establish
  performance for games without monthly CCU history.
- Performance differences are predictive comparisons, not evidence that
  metadata causes an improvement.
"""
    path.write_text(report, encoding="utf-8")


def _save_figures(
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
    selected_id: str,
    figure_dir: Path,
) -> None:
    ordered = comparison.sort_values("validation_mae")
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(ordered["candidate_id"], ordered["validation_mae"])
    axis.set(
        title="Metadata candidate validation MAE",
        xlabel="Candidate",
        ylabel="MAE (CCU)",
    )
    axis.tick_params(axis="x", labelrotation=75)
    figure.tight_layout()
    figure.savefig(figure_dir / "validation_mae_comparison.png", dpi=150)
    plt.close(figure)

    cv_ordered = cv_summary.sort_values("cv_mae_mean")
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(cv_ordered["candidate_id"], cv_ordered["cv_mae_mean"])
    axis.errorbar(
        np.arange(len(cv_ordered)),
        cv_ordered["cv_mae_mean"],
        yerr=cv_ordered["cv_mae_std"].fillna(0),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    axis.set(
        title="Expanding-window CV MAE",
        xlabel="Candidate",
        ylabel="Mean MAE (CCU)",
    )
    axis.set_xticks(np.arange(len(cv_ordered)))
    axis.set_xticklabels(cv_ordered["candidate_id"], rotation=75, ha="right")
    figure.tight_layout()
    figure.savefig(figure_dir / "cross_validation_mae.png", dpi=150)
    plt.close(figure)

    selected_groups = group_metrics_table.loc[
        group_metrics_table["candidate_id"].eq(selected_id)
        & group_metrics_table["split"].isin(("Validation", "Test"))
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    for split_name, rows in selected_groups.groupby("split"):
        axis.plot(
            rows["ccu_group"],
            rows["mae"],
            marker="o",
            label=split_name,
        )
    axis.set(
        title="Selected model MAE by CCU group",
        xlabel="Actual-target CCU group",
        ylabel="MAE (CCU)",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "selected_group_mae.png", dpi=150)
    plt.close(figure)

    for predictions, split_name in (
        (validation_predictions.loc[
            validation_predictions["candidate_id"].eq(selected_id)
        ], "validation"),
        (test_predictions, "test"),
    ):
        if predictions.empty:
            continue
        actual = predictions["actual_target"].to_numpy(dtype=float)
        predicted = predictions["predicted_target"].to_numpy(dtype=float)
        figure, axis = plt.subplots(figsize=(7, 6))
        axis.scatter(actual, predicted, alpha=0.2, s=8)
        upper = max(float(np.max(actual)), float(np.max(predicted)), 1.0)
        axis.plot([0, upper], [0, upper], linestyle="--", color="black")
        axis.set(
            title=f"{split_name.title()}: actual versus predicted CCU",
            xlabel="Actual average CCU",
            ylabel="Predicted average CCU",
        )
        axis.set_xscale("symlog", linthresh=1)
        axis.set_yscale("symlog", linthresh=1)
        figure.tight_layout()
        figure.savefig(
            figure_dir / f"{split_name}_actual_vs_predicted.png",
            dpi=150,
        )
        plt.close(figure)


def run_monthly_forecasting_metadata_models(
    dataset_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    n_cv_splits: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Run the separate metadata-enhanced experiment."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    reports_path = Path(report_dir) if report_dir else REPORT_DIR
    models_path = Path(model_dir) if model_dir else MODEL_DIR
    shared._safe_output_directories(reports_path, models_path)

    data = pd.read_csv(source_path)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            "Monthly forecasting metadata is missing required columns: "
            + ", ".join(sorted(missing))
        )
    splits = shared.chronological_split(data, verify_expected_counts=True)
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
        training_validation_groups,
        validation_predictions,
    ) = compare_candidates(training, validation, candidate_specs)
    selected_id, selection_reason, comparison = (
        shared.select_best_ml_candidate(comparison, cv_summary)
    )
    selected_spec = next(
        spec for spec in candidate_specs
        if spec.candidate_id == selected_id
    )
    final_model = retrain_selected_model(
        selected_spec,
        training,
        validation,
    )

    # Test targets are first accessed after the candidate is selected and refit.
    test_actual = shared._target_values(test)
    test_predictions_values = final_model.predict(test)
    test_predictions = _prediction_frame(
        test,
        test_actual,
        test_predictions_values,
        selected_spec,
    )
    test_metrics, test_error = _candidate_metrics(
        test_actual,
        test_predictions_values,
    )
    detailed_metrics = pd.concat(
        [
            detailed_metrics,
            pd.DataFrame([{
                "candidate_id": selected_id,
                "model_name": selected_spec.model_name,
                "target_transformation": selected_spec.target_transformation,
                "split": "Test",
                **test_metrics,
                "candidate_error": test_error or "",
            }]),
        ],
        ignore_index=True,
    )
    group_metrics_table = pd.concat(
        [
            training_validation_groups,
            pd.DataFrame(_group_metrics(
                test_actual,
                test_predictions_values,
                selected_id,
                selected_spec.model_name,
                "Test",
            )),
        ],
        ignore_index=True,
    )
    split_audit = shared._split_audit(splits)
    importance = feature_importance_table(final_model)
    preparation_audit = preprocessing_audit(
        final_model.pipeline,
        selected_spec,
        final_model.training_rows_,
    )
    experiment_comparison = _experiment_comparison(
        selected_id,
        comparison,
        detailed_metrics,
        group_metrics_table,
        split_audit,
    )
    xgboost_table = pd.DataFrame([{
        "package": "xgboost",
        "status": xgboost_status,
    }])

    tables = {
        "model_comparison": comparison,
        "detailed_metrics": detailed_metrics,
        "cross_validation_results": cv_results,
        "ccu_group_metrics": group_metrics_table,
        "feature_importance": importance,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
        "preprocessing_audit": preparation_audit,
        "xgboost_status": xgboost_table,
        "experiment_comparison": experiment_comparison,
    }

    reports_path.mkdir(parents=True)
    models_path.mkdir(parents=True)
    figure_dir = reports_path / "figures"
    figure_dir.mkdir()
    for name, table in tables.items():
        table.to_csv(reports_path / f"{name}.csv", index=False)
    _save_figures(
        comparison,
        cv_summary,
        group_metrics_table,
        validation_predictions,
        test_predictions,
        selected_id,
        figure_dir,
    )
    _write_report(
        reports_path / REPORT_FILENAME,
        comparison,
        selected_id,
        selection_reason,
        detailed_metrics,
        group_metrics_table,
        split_audit,
        experiment_comparison,
        xgboost_status,
        len(candidate_specs),
        len({spec.model_name for spec in candidate_specs}),
    )
    joblib.dump(final_model, models_path / MODEL_FILENAME)
    return tables


if __name__ == "__main__":
    run_monthly_forecasting_metadata_models()
