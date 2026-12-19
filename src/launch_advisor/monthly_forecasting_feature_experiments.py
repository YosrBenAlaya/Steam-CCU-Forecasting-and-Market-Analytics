"""Compare feature configurations for direct next-month CCU prediction."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline

from src.launch_advisor import monthly_forecasting_models as shared
from src.launch_advisor import monthly_forecasting_residual_models as residual
from src.launch_advisor.monthly_forecasting_features import (
    BEHAVIORAL_FEATURES,
    FEATURE_CONFIGURATIONS as SHARED_FEATURE_CONFIGURATIONS,
    INPUT_SEASONALITY_FEATURES,
    PREDICTION_SEASONALITY_FEATURES,
    MonthlyFeatureResult,
)


PROJECT_ROOT = shared.PROJECT_ROOT
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_forecasting_training_v1.csv"
)
REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_feature_experiments"
MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting_feature_experiments"
MODEL_FILENAME = "final_model.joblib"
REPORT_FILENAME = "monthly_forecasting_feature_experiments_report.md"
TARGET_COLUMN = "target_avg_players"
PERSISTENCE_ID = "persistence"
RANDOM_STATE = shared.RANDOM_STATE
N_CV_SPLITS = 3

FEATURE_CONFIGURATION_NAMES = (
    "core_no_seasonality",
    "core_input_seasonality",
    "core_prediction_seasonality",
    "core_plus_history_no_seasonality",
    "core_plus_history_input_seasonality",
    "core_plus_history_prediction_seasonality",
)
FEATURE_CONFIGURATIONS = {
    name: SHARED_FEATURE_CONFIGURATIONS[name]
    for name in FEATURE_CONFIGURATION_NAMES
}
ALLOWED_MODELS = (
    "Extra Trees",
    "Random Forest",
    "XGBoost",
    "HistGradientBoosting",
)
REQUIRED_DATA_COLUMNS = {
    "input_month",
    "target_month",
    "target_avg_players",
    "input_avg_players",
    *{
        feature
        for configuration in FEATURE_CONFIGURATIONS.values()
        for feature in configuration
    },
}
SPLIT_BOUNDS = shared.SPLIT_BOUNDS


class FeatureExperimentPredictor:
    """Prediction wrapper using only the selected shared feature columns."""

    def __init__(
        self,
        pipeline: Pipeline,
        feature_configuration: str,
        model_name: str,
        training_rows: int,
    ) -> None:
        if feature_configuration not in FEATURE_CONFIGURATIONS:
            raise ValueError(
                f"Unknown feature configuration: {feature_configuration!r}."
            )
        self.pipeline = pipeline
        self.feature_configuration = feature_configuration
        self.feature_columns = FEATURE_CONFIGURATIONS[feature_configuration]
        self.model_name = model_name
        self.training_rows_ = training_rows

    def predict(
        self,
        feature_input: Union[
            MonthlyFeatureResult,
            pd.DataFrame,
            pd.Series,
        ],
    ) -> np.ndarray:
        """Predict nonnegative CCU from shared client or training features."""
        if isinstance(feature_input, MonthlyFeatureResult):
            features = feature_input.features.to_frame().T
        elif isinstance(feature_input, pd.Series):
            features = feature_input.to_frame().T
        elif isinstance(feature_input, pd.DataFrame):
            features = feature_input.copy()
        else:
            raise TypeError(
                "Prediction input must be MonthlyFeatureResult, Series, or DataFrame."
            )

        missing = set(self.feature_columns) - set(features.columns)
        if missing:
            raise ValueError(
                "Prediction input is missing selected model features: "
                + ", ".join(sorted(missing))
            )
        selected = features.loc[:, list(self.feature_columns)].copy()
        for column in self.feature_columns:
            selected[column] = pd.to_numeric(selected[column], errors="coerce")

        predictions = np.asarray(self.pipeline.predict(selected), dtype=float)
        if not np.isfinite(predictions).all():
            raise ValueError("Model produced non-finite next-month CCU predictions.")
        return np.maximum(predictions, 0.0)


def build_candidate_specs(
    include_xgboost: Optional[bool] = None,
) -> Tuple[List[shared.CandidateSpec], str]:
    """Build four fixed tree-model candidates from residual experiment settings."""
    residual_specs, xgboost_status = residual.build_candidate_specs(
        include_xgboost=include_xgboost
    )
    specs = []
    for spec in residual_specs:
        if spec.model_name not in ALLOWED_MODELS:
            continue
        model_slug = spec.model_name.lower().replace(" ", "_")
        specs.append(shared.CandidateSpec(
            candidate_id=f"{model_slug}_moderate_direct",
            model_name=spec.model_name,
            target_transformation="raw",
            parameters=spec.parameters,
            scale_features=spec.scale_features,
        ))
    if include_xgboost is False:
        xgboost_status = "not checked by request"
    return specs, xgboost_status


def _build_estimator(spec: shared.CandidateSpec):
    parameters = spec.parameter_dict
    if spec.model_name == "Extra Trees":
        return ExtraTreesRegressor(**parameters)
    if spec.model_name == "Random Forest":
        return RandomForestRegressor(**parameters)
    if spec.model_name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(**parameters)
    if spec.model_name == "XGBoost":
        try:
            import xgboost
            regressor = xgboost.XGBRegressor
            regressor(**parameters)
        except (ImportError, OSError, AttributeError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"XGBoost unavailable or incompatible: {error}"
            ) from error
        return regressor(**parameters)
    raise ValueError(f"Unsupported feature-experiment model: {spec.model_name!r}.")


def make_candidate_pipeline(spec: shared.CandidateSpec) -> Pipeline:
    return Pipeline([
        ("preprocessor", shared.build_preprocessor(spec.scale_features)),
        ("regressor", _build_estimator(spec)),
    ])


def _select_features(data: pd.DataFrame, configuration: str) -> pd.DataFrame:
    if configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(f"Unknown feature configuration: {configuration!r}.")
    columns = FEATURE_CONFIGURATIONS[configuration]
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing {configuration} features: "
            + ", ".join(sorted(missing))
        )
    selected = data.loc[:, list(columns)].copy()
    for column in columns:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    return selected


def fit_candidate(
    spec: shared.CandidateSpec,
    data: pd.DataFrame,
    feature_configuration: str,
) -> Pipeline:
    """Fit direct raw-target regression with train-only preprocessing."""
    targets = shared._target_values(data)
    pipeline = make_candidate_pipeline(spec)
    pipeline.fit(_select_features(data, feature_configuration), targets)
    return pipeline


def _predict(
    pipeline: Pipeline,
    data: pd.DataFrame,
    feature_configuration: str,
) -> np.ndarray:
    predictions = np.asarray(
        pipeline.predict(_select_features(data, feature_configuration)),
        dtype=float,
    )
    if not np.isfinite(predictions).all():
        raise ValueError("Candidate produced non-finite predictions.")
    return np.maximum(predictions, 0.0)


def _parse_target_months(data: pd.DataFrame) -> pd.Series:
    input_months = shared._parse_months(data["input_month"])
    target_months = shared._parse_months(data["target_month"])
    if input_months.isna().any() or target_months.isna().any():
        raise ValueError("Input and target months must be valid YYYY-MM values.")
    if not target_months.eq(input_months + 1).all():
        raise ValueError(
            "Every target month must be exactly one month after input month."
        )
    return target_months


def chronological_split(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split by existing target-month boundaries without reference row counts."""
    missing = REQUIRED_DATA_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            "Feature experiment dataset is missing columns: "
            + ", ".join(sorted(missing))
        )
    targets = _parse_target_months(data)
    training_end = pd.Period("2023-09", freq="M")
    validation_start = pd.Period("2023-10", freq="M")
    validation_end = pd.Period("2024-09", freq="M")
    test_start = pd.Period("2024-10", freq="M")
    test_end = pd.Period("2025-09", freq="M")
    masks = {
        "training": targets.le(training_end),
        "validation": targets.ge(validation_start) & targets.le(validation_end),
        "test": targets.ge(test_start) & targets.le(test_end),
    }
    assigned = masks["training"] | masks["validation"] | masks["test"]
    if not assigned.all():
        raise ValueError("Dataset contains targets outside configured boundaries.")
    return {
        name: data.loc[mask].copy().reset_index(drop=True)
        for name, mask in masks.items()
    }


def _metrics_or_invalid(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Tuple[Dict[str, float], Optional[str]]:
    try:
        metrics = shared.calculate_metrics(actual, predicted)
    except (ValueError, FloatingPointError) as error:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "median_absolute_error": np.nan,
        }, str(error)
    if not all(np.isfinite(value) for value in metrics.values()):
        return metrics, "one or more required metrics are non-finite"
    return metrics, None


def run_expanding_window_cv(
    training_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
    n_splits: int = N_CV_SPLITS,
) -> pd.DataFrame:
    """Score each feature/model pair on expanding training-only month folds."""
    if n_splits != N_CV_SPLITS:
        raise ValueError("This experiment requires exactly three CV folds.")
    folds = shared.expanding_window_month_folds(training_data, n_splits)
    rows = []
    actual_fold_count = len(folds)

    for configuration in FEATURE_CONFIGURATION_NAMES:
        for spec in candidate_specs:
            candidate_id = f"{configuration}__{spec.candidate_id}"
            for fold_number, (train_indices, validation_indices) in enumerate(
                folds,
                start=1,
            ):
                fold_training = training_data.iloc[train_indices]
                fold_validation = training_data.iloc[validation_indices]
                error = ""
                try:
                    pipeline = fit_candidate(
                        spec,
                        fold_training,
                        configuration,
                    )
                    predictions = _predict(
                        pipeline,
                        fold_validation,
                        configuration,
                    )
                    metrics, metric_error = _metrics_or_invalid(
                        shared._target_values(fold_validation),
                        predictions,
                    )
                    error = metric_error or ""
                except (
                    ValueError,
                    TypeError,
                    RuntimeError,
                    FloatingPointError,
                ) as caught:
                    metrics = {
                        "mae": np.nan,
                        "rmse": np.nan,
                        "r2": np.nan,
                        "median_absolute_error": np.nan,
                    }
                    error = str(caught)
                rows.append({
                    "candidate_id": candidate_id,
                    "feature_configuration": configuration,
                    "model_name": spec.model_name,
                    "fold": fold_number,
                    "expected_fold_count": actual_fold_count,
                    **metrics,
                    "candidate_error": error,
                })
    return pd.DataFrame(rows)


def summarize_cross_validation(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize CV metrics and explicit fold eligibility per candidate."""
    required_metrics = ("mae", "rmse", "r2", "median_absolute_error")
    required = {
        "candidate_id",
        "feature_configuration",
        "model_name",
        "fold",
        "candidate_error",
        *required_metrics,
    }
    missing = required - set(results.columns)
    if missing:
        raise ValueError(
            "CV results are missing columns: " + ", ".join(sorted(missing))
        )

    summaries = []
    for candidate_id, group in results.groupby("candidate_id", sort=False):
        numeric = group.loc[:, list(required_metrics)].apply(
            pd.to_numeric,
            errors="coerce",
        )
        finite = np.isfinite(numeric.to_numpy()).all(axis=1)
        error_empty = group["candidate_error"].map(
            lambda value: isinstance(value, str) and not value.strip()
        ).to_numpy()
        successful = finite & error_empty
        successful_metrics = numeric.loc[successful]
        expected = pd.to_numeric(
            group.get("expected_fold_count", pd.Series(N_CV_SPLITS, index=group.index)),
            errors="coerce",
        )
        expected_fold_count = (
            int(expected.max()) if expected.notna().any() else N_CV_SPLITS
        )
        summary = {
            "candidate_id": candidate_id,
            "feature_configuration": group["feature_configuration"].iloc[0],
            "model_name": group["model_name"].iloc[0],
            "cv_total_folds": int(group["fold"].nunique()),
            "cv_expected_folds": expected_fold_count,
            "cv_successful_folds": int(successful.sum()),
            "cv_failed_folds": int(len(group) - successful.sum()),
        }
        for metric in required_metrics:
            values = successful_metrics[metric]
            summary[f"cv_{metric}_mean"] = (
                float(values.mean()) if not values.empty else np.nan
            )
            summary[f"cv_{metric}_std"] = (
                float(values.std()) if len(values) > 1 else np.nan
            )
        summaries.append(summary)
    return pd.DataFrame(summaries)


def _prediction_rows(
    data: pd.DataFrame,
    predictions: np.ndarray,
    candidate_id: str,
    configuration: str,
    model_name: str,
    split: str,
) -> pd.DataFrame:
    result = data.loc[
        :,
        [
            column
            for column in (
                "AppID",
                "Name",
                "input_month",
                "target_month",
                "split",
                "total_available_ccu_months",
                "available_ccu_history_months",
            )
            if column in data.columns
        ],
    ].copy()
    result["actual_target"] = shared._target_values(data)
    result["predicted_target"] = predictions
    result["candidate_id"] = candidate_id
    result["feature_configuration"] = configuration
    result["model_name"] = model_name
    result["evaluation_split"] = split
    return result


def _group_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    candidate_id: str,
    configuration: str,
    model_name: str,
    split: str,
) -> List[Dict[str, object]]:
    rows = shared.group_metrics(
        actual,
        predicted,
        candidate_id,
        model_name,
        split,
    )
    for row in rows:
        row["feature_configuration"] = configuration
    return rows


def compare_candidates(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit on training rows and compare every feature/model pair on validation."""
    training_target = shared._target_values(training_data)
    validation_target = shared._target_values(validation_data)
    comparison_rows = []
    detail_rows = []
    group_rows = []
    prediction_frames = []

    for configuration in FEATURE_CONFIGURATION_NAMES:
        persistence_id = f"{PERSISTENCE_ID}__{configuration}"
        for split_name, data, actual in (
            ("Training", training_data, training_target),
            ("Validation", validation_data, validation_target),
        ):
            prediction = residual.persistence_predictions(data)
            metrics, error = _metrics_or_invalid(actual, prediction)
            detail_rows.append({
                "candidate_id": persistence_id,
                "feature_configuration": configuration,
                "model_name": "Persistence",
                "split": split_name,
                **metrics,
                "candidate_error": error or "",
            })
            group_rows.extend(_group_metrics(
                actual,
                prediction,
                persistence_id,
                configuration,
                "Persistence",
                split_name,
            ))
            if split_name == "Validation":
                prediction_frames.append(_prediction_rows(
                    data,
                    prediction,
                    persistence_id,
                    configuration,
                    "Persistence",
                    split_name,
                ))
        training_metrics = shared.calculate_metrics(
            training_target,
            residual.persistence_predictions(training_data),
        )
        validation_metrics = shared.calculate_metrics(
            validation_target,
            residual.persistence_predictions(validation_data),
        )
        comparison_rows.append({
            "candidate_id": persistence_id,
            "feature_configuration": configuration,
            "model_name": "Persistence",
            "parameters": json.dumps({"feature": "input_avg_players"}),
            **{f"training_{key}": value for key, value in training_metrics.items()},
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
            "candidate_error": "",
        })

        for spec in candidate_specs:
            candidate_id = f"{configuration}__{spec.candidate_id}"
            error = ""
            try:
                pipeline = fit_candidate(spec, training_data, configuration)
                training_prediction = _predict(
                    pipeline,
                    training_data,
                    configuration,
                )
                validation_prediction = _predict(
                    pipeline,
                    validation_data,
                    configuration,
                )
            except (
                ValueError,
                TypeError,
                RuntimeError,
                FloatingPointError,
            ) as caught:
                error = str(caught)
                training_prediction = np.full(len(training_data), np.nan)
                validation_prediction = np.full(len(validation_data), np.nan)

            training_metrics, training_error = _metrics_or_invalid(
                training_target,
                training_prediction,
            )
            validation_metrics, validation_error = _metrics_or_invalid(
                validation_target,
                validation_prediction,
            )
            error = "; ".join(
                part for part in (error, training_error, validation_error) if part
            )
            comparison_rows.append({
                "candidate_id": candidate_id,
                "feature_configuration": configuration,
                "model_name": spec.model_name,
                "parameters": json.dumps(spec.parameter_dict, sort_keys=True),
                **{
                    f"training_{key}": value
                    for key, value in training_metrics.items()
                },
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
                "candidate_error": error,
            })
            for split_name, data, actual, prediction in (
                ("Training", training_data, training_target, training_prediction),
                ("Validation", validation_data, validation_target, validation_prediction),
            ):
                metrics, metric_error = _metrics_or_invalid(actual, prediction)
                detail_rows.append({
                    "candidate_id": candidate_id,
                    "feature_configuration": configuration,
                    "model_name": spec.model_name,
                    "split": split_name,
                    **metrics,
                    "candidate_error": metric_error or "",
                })
                if np.isfinite(prediction).all():
                    group_rows.extend(_group_metrics(
                        actual,
                        prediction,
                        candidate_id,
                        configuration,
                        spec.model_name,
                        split_name,
                    ))
            prediction_frames.append(_prediction_rows(
                validation_data,
                validation_prediction,
                candidate_id,
                configuration,
                spec.model_name,
                "Validation",
            ))

    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(detail_rows),
        pd.DataFrame(group_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )


def select_best_candidate(
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    expected_folds: int = N_CV_SPLITS,
) -> Tuple[str, str, pd.DataFrame]:
    """Select an eligible ML candidate by validation metrics, never test."""
    cv = cv_summary.set_index("candidate_id")
    result = comparison.copy()
    cv_fields = (
        "cv_mae_std",
        "cv_total_folds",
        "cv_expected_folds",
        "cv_successful_folds",
        "cv_failed_folds",
    )
    for field in cv_fields:
        result[field] = result["candidate_id"].map(cv[field])

    eligible_ids = []
    reasons = {}
    for _, row in result.iterrows():
        candidate_id = row["candidate_id"]
        if row["model_name"] == "Persistence":
            reasons[candidate_id] = (
                "Persistence is retained as a benchmark, not an ML winner."
            )
            continue

        numeric_fields = (
            "training_mae",
            "training_rmse",
            "training_r2",
            "training_median_absolute_error",
            "validation_mae",
            "validation_rmse",
            "validation_r2",
            "validation_median_absolute_error",
            "cv_mae_std",
        )
        invalid = [
            field
            for field in numeric_fields
            if not np.isfinite(pd.to_numeric(row[field], errors="coerce"))
        ]
        if invalid:
            reasons[candidate_id] = (
                "Excluded because required metrics are missing or non-finite: "
                + ", ".join(invalid)
                + "."
            )
            continue

        total = pd.to_numeric(row["cv_total_folds"], errors="coerce")
        expected = pd.to_numeric(row["cv_expected_folds"], errors="coerce")
        successful = pd.to_numeric(row["cv_successful_folds"], errors="coerce")
        failed = pd.to_numeric(row["cv_failed_folds"], errors="coerce")
        if (
            not np.isfinite([total, expected, successful, failed]).all()
            or total != expected_folds
            or expected != expected_folds
            or successful != expected_folds
            or failed != 0
        ):
            reasons[candidate_id] = (
                f"Excluded because all {expected_folds} expected CV folds "
                "did not succeed."
            )
            continue
        if row["candidate_error"]:
            reasons[candidate_id] = (
                "Excluded because training or validation evaluation failed."
            )
            continue
        eligible_ids.append(candidate_id)
        reasons[candidate_id] = "Eligible ML candidate."

    result["selection_eligible"] = result["candidate_id"].isin(eligible_ids)
    result["selection_reason"] = result["candidate_id"].map(reasons)
    if not eligible_ids:
        raise ValueError("No feature/model candidate is eligible for selection.")

    eligible = result.loc[result["selection_eligible"]].copy()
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
    reason = (
        "Selected the eligible ML candidate with the lowest validation MAE; "
        "ties use validation RMSE, absolute training/validation MAE gap, "
        "then CV MAE standard deviation. Test metrics are not used."
    )
    result["selected"] = result["candidate_id"].eq(selected_id)
    result.loc[result["selected"], "selection_reason"] = reason
    return selected_id, reason, result


def retrain_selected_model(
    selected_candidate_id: str,
    comparison: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
) -> FeatureExperimentPredictor:
    selected = comparison.loc[
        comparison["candidate_id"].eq(selected_candidate_id)
    ]
    if len(selected) != 1 or selected.iloc[0]["model_name"] == "Persistence":
        raise ValueError("A unique eligible ML candidate must be selected.")
    row = selected.iloc[0]
    configuration = str(row["feature_configuration"])
    model_name = str(row["model_name"])
    base_id = selected_candidate_id.split("__", maxsplit=1)[1]
    matching = [spec for spec in candidate_specs if spec.candidate_id == base_id]
    if len(matching) != 1 or matching[0].model_name != model_name:
        raise ValueError("Selected candidate does not match one model specification.")
    combined = pd.concat([training_data, validation_data], ignore_index=True)
    pipeline = fit_candidate(matching[0], combined, configuration)
    return FeatureExperimentPredictor(
        pipeline=pipeline,
        feature_configuration=configuration,
        model_name=model_name,
        training_rows=len(combined),
    )


def _split_audit(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, data in splits.items():
        target_months = _parse_target_months(data)
        rows.append({
            "split": name,
            "target_month_start": SPLIT_BOUNDS[name][0],
            "target_month_end": SPLIT_BOUNDS[name][1],
            "actual_rows": len(data),
            "game_count": int(data["AppID"].nunique()) if "AppID" in data else np.nan,
            "minimum_target_month": (
                str(target_months.min()) if len(data) else ""
            ),
            "maximum_target_month": (
                str(target_months.max()) if len(data) else ""
            ),
        })
    return pd.DataFrame(rows)


def _configuration_comparison(
    selected_comparison: pd.DataFrame,
) -> pd.DataFrame:
    machine_learning = selected_comparison.loc[
        selected_comparison["model_name"].ne("Persistence")
    ]
    eligible = machine_learning.loc[machine_learning["selection_eligible"]]
    if eligible.empty:
        return pd.DataFrame(columns=[
            "feature_configuration",
            "candidate_id",
            "model_name",
            "validation_mae",
            "validation_rmse",
            "selected",
        ])
    result = eligible.sort_values(
        ["feature_configuration", "validation_mae"],
        kind="mergesort",
    ).groupby("feature_configuration", as_index=False).first()
    result["selected"] = result["candidate_id"].eq(
        selected_comparison.loc[selected_comparison["selected"], "candidate_id"].iloc[0]
    )
    return result.loc[:, [
        "feature_configuration",
        "candidate_id",
        "model_name",
        "validation_mae",
        "validation_rmse",
        "selected",
    ]]


def _feature_importance_table(
    model: FeatureExperimentPredictor,
) -> pd.DataFrame:
    estimator = model.pipeline.named_steps["regressor"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=[
            "feature",
            "importance",
            "model_name",
            "feature_configuration",
        ])
    importances = np.asarray(estimator.feature_importances_, dtype=float)
    if len(importances) != len(model.feature_columns):
        raise ValueError(
            "Feature importance count differs from selected feature columns."
        )
    return pd.DataFrame({
        "feature": model.feature_columns,
        "importance": importances,
        "model_name": model.model_name,
        "feature_configuration": model.feature_configuration,
    }).sort_values("importance", ascending=False, kind="mergesort")


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    return shared._markdown_table(frame)


def _write_report(
    path: Path,
    split_audit: pd.DataFrame,
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    detailed_metrics: pd.DataFrame,
    group_metrics: pd.DataFrame,
    selected_id: str,
    selection_reason: str,
    xgboost_status: str,
) -> None:
    selected = comparison.loc[comparison["candidate_id"].eq(selected_id)].iloc[0]
    selected_test = detailed_metrics.loc[
        detailed_metrics["candidate_id"].eq(selected_id)
        & detailed_metrics["split"].eq("Test")
    ]
    selected_groups = group_metrics.loc[
        group_metrics["candidate_id"].isin(
            [selected_id, f"{PERSISTENCE_ID}__{selected['feature_configuration']}"]
        )
        & group_metrics["split"].isin(("Validation", "Test"))
    ]
    test_table = selected_test.loc[:, [
        "candidate_id",
        "model_name",
        "split",
        "mae",
        "rmse",
        "r2",
        "median_absolute_error",
    ]]
    report = f"""# Monthly next-month CCU feature experiments

## Task and method

This is a supervised regression experiment predicting `target_avg_players`
directly. Each row predicts the exact next calendar month's average CCU.
Predictions are clipped at zero. The six configurations differ only in
whether they include input-month or prediction-month seasonality and whether
they include consecutive available-CCU history.

The evaluated ML families are Extra Trees, Random Forest, HistGradientBoosting,
and XGBoost when installed and compatible. Persistence repeats the input-month
average and is included only as a benchmark.

Numeric preprocessing uses the existing median imputer and is fitted inside
each fold/model pipeline. Candidate selection requires all three expected
expanding-window CV folds to succeed and have finite required metrics.
Selection uses validation MAE first, with validation RMSE, absolute
training/validation MAE gap, and CV MAE standard deviation as tie-breakers.
Persistence cannot be selected as the ML winner. Test data is used only after
the winner is fixed and refit on training plus validation.

## Data splits

{_markdown_table(split_audit)}

## Feature-configuration comparison

{_markdown_table(_configuration_comparison(comparison))}

## Selected candidate

- Candidate: `{selected_id}`
- Model: {selected['model_name']}
- Feature configuration: `{selected['feature_configuration']}`
- Selection reason: {selection_reason}
- Validation MAE: {selected['validation_mae']:.6g}
- Validation RMSE: {selected['validation_rmse']:.6g}
- XGBoost status: {xgboost_status}

## Test performance

{_markdown_table(test_table)}

## Selected model and Persistence CCU-group metrics

{_markdown_table(selected_groups)}

## Cross-validation eligibility

{_markdown_table(cv_summary.loc[
    cv_summary["candidate_id"].eq(selected_id),
    [
        "candidate_id",
        "cv_total_folds",
        "cv_expected_folds",
        "cv_successful_folds",
        "cv_failed_folds",
        "cv_mae_mean",
        "cv_mae_std",
    ],
])}

## Limitations

The dataset consists of games with historical Dataset 2 observations, so
results may not generalize to all client games. The client prediction
interface uses the shared feature builder and needs no AppID or metadata
lookup, but that interface is outside this experiment stage. Repeated monthly
rows for the same game are not independent. Group metrics are descriptive;
correlation or predictive performance does not establish causation.
"""
    path.write_text(report, encoding="utf-8")


def _save_figures(
    comparison: pd.DataFrame,
    selected_id: str,
    report_dir: Path,
) -> None:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir()
    rows = comparison.loc[
        comparison["model_name"].ne("Persistence")
        & comparison["selection_eligible"]
    ].sort_values("validation_mae", kind="mergesort")
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.barh(rows["candidate_id"], rows["validation_mae"])
    axis.set_title("Validation MAE by feature configuration and model")
    axis.set_xlabel("Validation MAE (CCU)")
    axis.set_ylabel("Candidate")
    axis.invert_yaxis()
    for label in axis.get_yticklabels():
        if label.get_text() == selected_id:
            label.set_fontweight("bold")
    figure.tight_layout()
    figure.savefig(figure_dir / "validation_mae_comparison.png", dpi=150)
    plt.close(figure)


def run_monthly_forecasting_feature_experiments(
    dataset_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    n_cv_splits: int = N_CV_SPLITS,
) -> Dict[str, pd.DataFrame]:
    """Run six-configuration comparisons, select on validation, and test once."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    reports_path = Path(report_dir) if report_dir else REPORT_DIR
    models_path = Path(model_dir) if model_dir else MODEL_DIR
    shared._safe_output_directories(reports_path, models_path)

    data = pd.read_csv(source_path)
    splits = chronological_split(data)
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
        group_metrics,
        validation_predictions,
    ) = compare_candidates(training, validation, candidate_specs)
    selected_id, selection_reason, comparison = select_best_candidate(
        comparison,
        cv_summary,
        expected_folds=n_cv_splits,
    )
    final_model = retrain_selected_model(
        selected_id,
        comparison,
        candidate_specs,
        training,
        validation,
    )

    # Test targets are first read after the validation-only selection and refit.
    test_actual = shared._target_values(test)
    test_prediction = final_model.predict(
        test.loc[:, list(final_model.feature_columns)]
    )
    selected = comparison.loc[comparison["candidate_id"].eq(selected_id)].iloc[0]
    test_metrics, test_error = _metrics_or_invalid(test_actual, test_prediction)
    test_detail = {
        "candidate_id": selected_id,
        "feature_configuration": final_model.feature_configuration,
        "model_name": final_model.model_name,
        "split": "Test",
        **test_metrics,
        "candidate_error": test_error or "",
    }
    persistence_id = f"{PERSISTENCE_ID}__{final_model.feature_configuration}"
    persistence_prediction = residual.persistence_predictions(test)
    persistence_metrics, persistence_error = _metrics_or_invalid(
        test_actual,
        persistence_prediction,
    )
    persistence_detail = {
        "candidate_id": persistence_id,
        "feature_configuration": final_model.feature_configuration,
        "model_name": "Persistence",
        "split": "Test",
        **persistence_metrics,
        "candidate_error": persistence_error or "",
    }
    detailed_metrics = pd.concat(
        [
            detailed_metrics,
            pd.DataFrame([test_detail, persistence_detail]),
        ],
        ignore_index=True,
    )
    test_predictions = pd.concat(
        [
            _prediction_rows(
                test,
                test_prediction,
                selected_id,
                final_model.feature_configuration,
                final_model.model_name,
                "Test",
            ),
            _prediction_rows(
                test,
                persistence_prediction,
                persistence_id,
                final_model.feature_configuration,
                "Persistence",
                "Test",
            ),
        ],
        ignore_index=True,
    )
    group_metrics = pd.concat(
        [
            group_metrics,
            pd.DataFrame(_group_metrics(
                test_actual,
                test_prediction,
                selected_id,
                final_model.feature_configuration,
                final_model.model_name,
                "Test",
            )),
            pd.DataFrame(_group_metrics(
                test_actual,
                persistence_prediction,
                persistence_id,
                final_model.feature_configuration,
                "Persistence",
                "Test",
            )),
        ],
        ignore_index=True,
    )
    split_audit = _split_audit(splits)
    configuration_comparison = _configuration_comparison(comparison)
    feature_importance = _feature_importance_table(final_model)
    selection = comparison.loc[:, [
        "candidate_id",
        "feature_configuration",
        "model_name",
        "selection_eligible",
        "selection_reason",
        "selected",
    ]]
    tables = {
        "configuration_comparison": configuration_comparison,
        "candidate_comparison": comparison,
        "cross_validation_results": cv_results,
        "cross_validation_summary": cv_summary,
        "detailed_metrics": detailed_metrics,
        "ccu_group_metrics": group_metrics,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
        "feature_importance": feature_importance,
        "selection": selection,
        "xgboost_status": pd.DataFrame([{
            "package": "xgboost",
            "status": xgboost_status,
        }]),
    }

    reports_path.mkdir(parents=True)
    models_path.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(reports_path / f"{name}.csv", index=False)
    _save_figures(comparison, selected_id, reports_path)
    _write_report(
        reports_path / REPORT_FILENAME,
        split_audit,
        comparison,
        cv_summary,
        detailed_metrics,
        group_metrics,
        selected_id,
        selection_reason,
        xgboost_status,
    )
    joblib.dump(final_model, models_path / MODEL_FILENAME)
    return tables


if __name__ == "__main__":
    run_monthly_forecasting_feature_experiments()
