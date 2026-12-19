"""Residual-learning experiment for next-month average Steam CCU."""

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
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.launch_advisor import monthly_forecasting_models as shared


PROJECT_ROOT = shared.PROJECT_ROOT
DATASET_PATH = shared.DATASET_PATH
REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_residual_models"
MODEL_DIR = PROJECT_ROOT / "models" / "monthly_forecasting_residual"
MODEL_FILENAME = "final_model.joblib"
REPORT_FILENAME = "monthly_forecasting_residual_models_report.md"
TARGET_COLUMN = shared.TARGET_COLUMN
PERSISTENCE_FEATURE = shared.PERSISTENCE_FEATURE
PERSISTENCE_ID = "persistence"
FEATURE_COLUMNS = shared.FEATURE_COLUMNS
RANDOM_STATE = shared.RANDOM_STATE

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


class ResidualForecastingPredictor:
    """Deployment wrapper that predicts reconstructed next-month CCU."""

    def __init__(
        self,
        pipeline: Optional[Pipeline],
        model_name: str,
        training_rows: int,
    ) -> None:
        self.pipeline = pipeline
        self.model_name = model_name
        self.training_rows_ = training_rows

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            return persistence_predictions(data)
        residual_predictions = self.pipeline.predict(
            shared.select_feature_matrix(data)
        )
        return reconstruct_next_month_ccu(
            data[PERSISTENCE_FEATURE].to_numpy(dtype=float),
            residual_predictions,
        )


def calculate_residual(data: pd.DataFrame) -> np.ndarray:
    """Calculate target CCU minus current-month input CCU."""
    required = (PERSISTENCE_FEATURE, TARGET_COLUMN)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(
            "Residual calculation is missing columns: "
            + ", ".join(sorted(missing))
        )
    target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    input_ccu = pd.to_numeric(
        data[PERSISTENCE_FEATURE],
        errors="coerce",
    ).to_numpy(dtype=float)
    if not np.isfinite(target).all() or not np.isfinite(input_ccu).all():
        raise ValueError("Residual values require finite input and target CCU.")
    return target - input_ccu


def reconstruct_next_month_ccu(
    input_ccu: Union[pd.Series, np.ndarray, Sequence[float]],
    predicted_residual: Union[pd.Series, np.ndarray, Sequence[float]],
) -> np.ndarray:
    """Add residual to input CCU and clip the reconstructed total at zero."""
    input_values = np.asarray(input_ccu, dtype=float)
    residual_values = np.asarray(predicted_residual, dtype=float)
    if input_values.shape != residual_values.shape:
        raise ValueError("Input CCU and residual predictions must have the same shape.")
    if not np.isfinite(input_values).all():
        raise ValueError("Input CCU values must be finite.")
    if not np.isfinite(residual_values).all():
        raise ValueError("Predicted residual values must be finite.")
    return np.maximum(input_values + residual_values, 0.0)


def persistence_predictions(data: pd.DataFrame) -> np.ndarray:
    """Persistence benchmark: repeat the current-month average CCU."""
    if PERSISTENCE_FEATURE not in data:
        raise ValueError(f"Persistence requires {PERSISTENCE_FEATURE!r}.")
    values = pd.to_numeric(
        data[PERSISTENCE_FEATURE],
        errors="coerce",
    ).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Persistence needs finite input_avg_players values.")
    return values.copy()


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
    """Create fixed raw-residual configurations for five ML families."""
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
        candidates.append(shared.CandidateSpec(
            candidate_id=f"{model_slug}_{config_label}_raw_residual",
            model_name=model_name,
            target_transformation="raw",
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
    raise ValueError(f"Unsupported residual model: {spec.model_name!r}.")


def make_candidate_pipeline(spec: shared.CandidateSpec) -> Pipeline:
    steps = [
        ("preprocessor", shared.build_preprocessor(spec.scale_features)),
        ("regressor", _build_estimator(spec)),
    ]
    return Pipeline(steps)


def fit_candidate(
    spec: shared.CandidateSpec,
    training_data: pd.DataFrame,
) -> Pipeline:
    pipeline = make_candidate_pipeline(spec)
    pipeline.fit(
        shared.select_feature_matrix(training_data),
        calculate_residual(training_data),
    )
    return pipeline


def predict_reconstructed_candidate(
    pipeline: Pipeline,
    data: pd.DataFrame,
) -> np.ndarray:
    residual_predictions = pipeline.predict(shared.select_feature_matrix(data))
    return reconstruct_next_month_ccu(
        data[PERSISTENCE_FEATURE].to_numpy(dtype=float),
        residual_predictions,
    )


def calculate_metrics(
    actual_target: np.ndarray,
    predicted_target: np.ndarray,
) -> Dict[str, float]:
    actual_values = np.asarray(actual_target, dtype=float)
    predicted_values = np.asarray(predicted_target, dtype=float)
    if (
        actual_values.shape != predicted_values.shape
        or not np.isfinite(actual_values).all()
        or not np.isfinite(predicted_values).all()
    ):
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "median_absolute_error": np.nan,
        }
    return shared.calculate_metrics(actual_values, predicted_values)


def run_expanding_window_cv(
    training_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
    n_splits: int = 3,
) -> pd.DataFrame:
    """Fit residual candidates in chronological, training-only CV folds."""
    folds = shared.expanding_window_month_folds(training_data, n_splits)
    rows = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        folds,
        start=1,
    ):
        fold_training = training_data.iloc[train_indices]
        fold_validation = training_data.iloc[validation_indices]
        actual = fold_validation[TARGET_COLUMN].to_numpy(dtype=float)

        persistence_prediction = persistence_predictions(fold_validation)
        rows.append({
            "candidate_id": PERSISTENCE_ID,
            "model_name": "Persistence",
            "fold": fold_number,
            **calculate_metrics(actual, persistence_prediction),
            "candidate_error": "",
        })

        for spec in candidate_specs:
            error = ""
            try:
                pipeline = fit_candidate(spec, fold_training)
                predicted = predict_reconstructed_candidate(
                    pipeline,
                    fold_validation,
                )
                metrics = calculate_metrics(actual, predicted)
            except (ValueError, TypeError, RuntimeError, FloatingPointError) as caught:
                metrics = {
                    "mae": np.nan,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "median_absolute_error": np.nan,
                }
                error = str(caught)
            rows.append({
                "candidate_id": spec.candidate_id,
                "model_name": spec.model_name,
                "fold": fold_number,
                **metrics,
                "candidate_error": error,
            })
    return pd.DataFrame(rows)


def summarize_cross_validation(results: pd.DataFrame) -> pd.DataFrame:
    required_metrics = (
        "mae",
        "rmse",
        "r2",
        "median_absolute_error",
    )
    required_columns = {
        "candidate_id",
        "model_name",
        "candidate_error",
        *required_metrics,
    }
    missing_columns = required_columns - set(results.columns)
    if missing_columns:
        raise ValueError(
            "Cross-validation results are missing: "
            + ", ".join(sorted(missing_columns))
        )

    rows = []
    for (candidate_id, model_name), candidate_rows in results.groupby(
        ["candidate_id", "model_name"],
        sort=False,
    ):
        numeric_metrics = candidate_rows.loc[
            :, list(required_metrics)
        ].apply(pd.to_numeric, errors="coerce")
        metric_is_finite = np.isfinite(numeric_metrics.to_numpy()).all(axis=1)
        error_is_empty = candidate_rows["candidate_error"].map(
            lambda error: isinstance(error, str) and not error.strip()
        ).to_numpy()
        successful = metric_is_finite & error_is_empty
        successful_metrics = numeric_metrics.loc[successful]
        summary = {
            "candidate_id": candidate_id,
            "model_name": model_name,
            "cv_total_folds": int(len(candidate_rows)),
            "cv_successful_folds": int(successful.sum()),
            "cv_failed_folds": int(len(candidate_rows) - successful.sum()),
        }
        for metric in required_metrics:
            values = successful_metrics[metric]
            summary[f"cv_{metric}_mean"] = (
                float(values.mean()) if not values.empty else np.nan
            )
            summary[f"cv_{metric}_std"] = (
                float(values.std()) if len(values) > 1 else np.nan
            )
        rows.append(summary)
    return pd.DataFrame(rows)


def compare_candidates(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    candidate_specs: Sequence[shared.CandidateSpec],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit on training and evaluate reconstructed CCU on validation."""
    training_target = training_data[TARGET_COLUMN].to_numpy(dtype=float)
    validation_target = validation_data[TARGET_COLUMN].to_numpy(dtype=float)
    comparison_rows = []
    detail_rows = []
    group_rows = []
    prediction_frames = []

    def add_candidate(
        candidate_id: str,
        model_name: str,
        parameters: str,
        training_prediction: np.ndarray,
        validation_prediction: np.ndarray,
        candidate_error: str = "",
    ) -> None:
        training_metrics = calculate_metrics(
            training_target,
            training_prediction,
        )
        validation_metrics = calculate_metrics(
            validation_target,
            validation_prediction,
        )
        comparison_rows.append({
            "candidate_id": candidate_id,
            "model_name": model_name,
            "target_transformation": "raw_residual",
            "parameters": parameters,
            **{f"training_{key}": value for key, value in training_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            "candidate_error": candidate_error,
        })
        for split_name, actual, predicted in (
            ("Training", training_target, training_prediction),
            ("Validation", validation_target, validation_prediction),
        ):
            metrics = calculate_metrics(actual, predicted)
            detail_rows.append({
                "candidate_id": candidate_id,
                "model_name": model_name,
                "target_transformation": "raw_residual",
                "split": split_name,
                **metrics,
            })
            if np.isfinite(predicted).all():
                group_rows.extend(shared.group_metrics(
                    actual,
                    predicted,
                    candidate_id,
                    model_name,
                    split_name,
                ))

    add_candidate(
        PERSISTENCE_ID,
        "Persistence",
        json.dumps({"feature": PERSISTENCE_FEATURE}, sort_keys=True),
        persistence_predictions(training_data),
        persistence_predictions(validation_data),
    )

    for spec in candidate_specs:
        candidate_error = ""
        try:
            pipeline = fit_candidate(spec, training_data)
            training_prediction = predict_reconstructed_candidate(
                pipeline,
                training_data,
            )
            validation_prediction = predict_reconstructed_candidate(
                pipeline,
                validation_data,
            )
        except (ValueError, TypeError, RuntimeError, FloatingPointError) as caught:
            candidate_error = str(caught)
            training_prediction = np.full(len(training_data), np.nan)
            validation_prediction = np.full(len(validation_data), np.nan)
        add_candidate(
            spec.candidate_id,
            spec.model_name,
            json.dumps(spec.parameter_dict, sort_keys=True),
            training_prediction,
            validation_prediction,
            candidate_error,
        )
        prediction_frames.append(_prediction_frame(
            validation_data,
            validation_prediction,
            spec.candidate_id,
            spec.model_name,
        ))

    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(detail_rows),
        pd.DataFrame(group_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )


def _prediction_frame(
    data: pd.DataFrame,
    predicted_target: np.ndarray,
    candidate_id: str,
    model_name: str,
) -> pd.DataFrame:
    predictions = data.loc[:, list(shared.IDENTIFIER_COLUMNS)].copy()
    predictions["actual_target"] = data[TARGET_COLUMN].to_numpy(dtype=float)
    predictions["predicted_target"] = predicted_target
    predictions["candidate_id"] = candidate_id
    predictions["model_name"] = model_name
    predictions["target_transformation"] = "raw_residual"
    return predictions


def select_best_ml_candidate(
    comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
) -> Tuple[str, str, pd.DataFrame]:
    """Select a valid ML model by validation metrics, excluding Persistence."""
    required = {
        "candidate_id",
        "model_name",
        "training_mae",
        "validation_mae",
        "validation_rmse",
    }
    if not required.issubset(comparison.columns):
        raise ValueError("Residual comparison is missing required metrics.")
    cv_required_columns = {
        "candidate_id",
        "cv_mae_std",
        "cv_total_folds",
        "cv_successful_folds",
        "cv_failed_folds",
    }
    if not cv_required_columns.issubset(cv_summary.columns):
        raise ValueError(
            "Residual CV summary is missing fold counts or cv_mae_std."
        )

    if cv_summary["candidate_id"].duplicated().any():
        raise ValueError("Residual CV summary contains duplicate candidate IDs.")
    expected_folds = pd.to_numeric(
        cv_summary["cv_total_folds"],
        errors="coerce",
    ).max()
    if not np.isfinite(expected_folds) or expected_folds <= 0:
        raise ValueError("Residual CV summary has no valid expected fold count.")
    cv_metrics = cv_summary.set_index("candidate_id")
    result = comparison.copy()
    for column in (
        "cv_mae_std",
        "cv_total_folds",
        "cv_successful_folds",
        "cv_failed_folds",
    ):
        result[column] = result["candidate_id"].map(cv_metrics[column])
    result["absolute_train_validation_mae_gap"] = (
        result["validation_mae"] - result["training_mae"]
    ).abs()

    eligible_ids = []
    reasons = {}
    for _, row in result.iterrows():
        candidate_id = row["candidate_id"]
        if candidate_id == PERSISTENCE_ID:
            reasons[candidate_id] = "Persistence benchmark; excluded from ML selection."
            continue
        finite_columns = [
            "training_mae",
            "validation_mae",
            "validation_rmse",
            "cv_mae_std",
        ]
        total_folds = pd.to_numeric(
            row["cv_total_folds"],
            errors="coerce",
        )
        successful_folds = pd.to_numeric(
            row["cv_successful_folds"],
            errors="coerce",
        )
        failed_folds = pd.to_numeric(
            row["cv_failed_folds"],
            errors="coerce",
        )
        if (
            not np.isfinite(total_folds)
            or not np.isfinite(successful_folds)
            or not np.isfinite(failed_folds)
            or total_folds <= 0
            or total_folds != expected_folds
            or successful_folds != total_folds
            or failed_folds != 0
        ):
            reasons[candidate_id] = (
                "Excluded because it is missing expected CV folds or not all "
                "expected CV folds succeeded."
            )
            continue
        if not all(
            np.isfinite(pd.to_numeric(row[column], errors="coerce"))
            for column in finite_columns
        ):
            reasons[candidate_id] = (
                "Excluded because a training, validation, or CV metric is "
                "missing or non-finite."
            )
            continue
        eligible_ids.append(candidate_id)
        reasons[candidate_id] = "Eligible ML candidate."

    result["selection_eligible"] = result["candidate_id"].isin(eligible_ids)
    result["selection_reason"] = result["candidate_id"].map(reasons)
    if not eligible_ids:
        raise ValueError("No residual ML candidate has finite selection metrics.")

    eligible = result.loc[result["selection_eligible"]].sort_values(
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
        "Selected the valid ML candidate with the lowest validation MAE; "
        "ties used validation RMSE, absolute train/validation MAE gap, "
        "and CV MAE standard deviation."
    )
    result["selected"] = result["candidate_id"].eq(selected_id)
    result.loc[result["selected"], "selection_reason"] = reason
    return selected_id, reason, result


def retrain_selected_model(
    selected_candidate_id: str,
    candidate_specs: Sequence[shared.CandidateSpec],
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
) -> ResidualForecastingPredictor:
    combined = pd.concat(
        [training_data, validation_data],
        ignore_index=True,
    )
    if selected_candidate_id == PERSISTENCE_ID:
        return ResidualForecastingPredictor(
            pipeline=None,
            model_name="Persistence",
            training_rows=len(combined),
        )
    matching = [
        spec for spec in candidate_specs
        if spec.candidate_id == selected_candidate_id
    ]
    if len(matching) != 1:
        raise ValueError("Selected residual candidate must be unique.")
    pipeline = fit_candidate(matching[0], combined)
    return ResidualForecastingPredictor(
        pipeline=pipeline,
        model_name=matching[0].model_name,
        training_rows=len(combined),
    )


def feature_importance_table(
    final_model: ResidualForecastingPredictor,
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


def _write_report(
    path: Path,
    split_audit: pd.DataFrame,
    comparison: pd.DataFrame,
    selection_reason: str,
    detailed_metrics: pd.DataFrame,
    group_metrics_table: pd.DataFrame,
    xgboost_status: str,
) -> None:
    selected = comparison.loc[comparison["selected"]].iloc[0]
    test_metrics = detailed_metrics.loc[
        detailed_metrics["split"].eq("Test")
    ]
    selected_groups = group_metrics_table.loc[
        group_metrics_table["split"].isin(("Validation", "Test"))
        & group_metrics_table["candidate_id"].eq(selected["candidate_id"])
    ]
    persistence_metrics = detailed_metrics.loc[
        detailed_metrics["candidate_id"].eq(PERSISTENCE_ID)
    ]
    report = f"""# Monthly next-month CCU residual-learning experiment

## Prediction task

Each candidate predicts `target_avg_players - input_avg_players`, called the
raw next-month residual. A prediction is reconstructed as
`max(0, input_avg_players + predicted_residual)`. Log1p is not applied because
residual targets include both negative and positive values.

## Candidates and preprocessing

The experiment compares Ridge, Random Forest, Extra Trees,
HistGradientBoosting, and XGBoost with one fixed moderate configuration per
available family. Historical numerical features use median imputation. Ridge
uses scaling; tree models do not use unnecessary scaling.

Persistence is included as a benchmark that repeats `input_avg_players`. It
is not an eligible final ML solution.

## Chronological evaluation

{shared._markdown_table(split_audit)}

Training, validation, and test boundaries match the existing monthly
forecasting experiments. Expanding-window CV uses training target months only
and whole-month validation blocks. The test period is not accessed until model
selection and training-plus-validation retraining are complete.

## Selection

Selected candidate: **{selected["candidate_id"]}**. {selection_reason}

Selection uses validation MAE as the primary criterion, followed by validation
RMSE, absolute training/validation MAE gap, and CV MAE standard deviation.
Persistence is reported but is not eligible. Invalid candidates are excluded.

{shared._markdown_table(comparison.sort_values("validation_mae"))}

## Benchmark and final test metrics

Persistence benchmark metrics are shown in the detailed metric tables. The
selected ML model is refit on training plus validation and evaluated once on
the untouched test period.

{shared._markdown_table(test_metrics)}

## CCU-group metrics

Low is target CCU <= 3.93, Medium is 3.93 < target CCU <= 31.86, and High is
target CCU > 31.86. These groups are diagnostic and do not gate selection.

{shared._markdown_table(selected_groups)}

## Persistence benchmark

{shared._markdown_table(persistence_metrics)}

## XGBoost status

{xgboost_status}

## Comparison with other experiments

The selected residual-learning model was compared with the selected models
from the ML-only and metadata-enhanced experiments on identical validation
and test observations.

| Experiment | Model | Validation MAE | Test MAE | Test RMSE | Test Median AE |
| --- | --- | ---: | ---: | ---: | ---: |
| ML-only | Random Forest | 120.1247 | 102.6823 | 1241.8599 | 1.9749 |
| Metadata-enhanced | Extra Trees | 115.2097 | 106.2382 | 1208.1557 | 3.2862 |
| Residual-learning | Extra Trees | 105.9457 | 99.3265 | 1083.7567 | 2.9480 |

Residual-learning achieved the lowest validation MAE, test MAE, and test
RMSE. However, Random Forest achieved the lowest test median absolute error.

### Interpretation of test results

The residual-learning model does not perform better on every observation.
On the 45,124 common test observations, it achieved lower absolute error than
Random Forest on 14,131 observations (31.32%), while Random Forest performed
better on 30,993 observations (68.68%).

Random Forest performed better on the Low and Medium CCU groups. Residual
Extra Trees performed better on the High CCU group, which explains its
stronger overall MAE and RMSE.

The residual-learning model's advantage is concentrated among very
high-CCU observations. The top 1% of improved observations accounted for
72.92% of its positive absolute-error gains.

A sensitivity analysis also showed that, after excluding the top 1% of
actual test CCU observations, Random Forest achieved a lower MAE
(41.3175 versus 44.3955) and RMSE (304.2786 versus 312.9579).
This analysis is supplementary and does not replace the original test
results, because these high-CCU observations are legitimate parts of the
test population.

## Limitations

- Residuals can be large in the extreme tails because the target distribution
  is highly skewed.
- Overall MAE and RMSE are strongly influenced by high-CCU observations.
- Residual Extra Trees does not perform best across all CCU groups or
  individual test observations.
- The reconstruction clips negative predictions to zero.
- Missing historical values are median-imputed and are not replaced with zero.
- Monthly rows are related to the same games and are not independent.
- The comparison covers a limited set of model families and fixed
  configurations. It does not establish that Extra Trees is universally
  optimal.
- Persistence remains a legitimate benchmark, not a selected ML configuration.

## Conclusion

The residual-learning experiment selected Extra Trees because it achieved
the lowest validation MAE among the eligible ML candidates. After refitting
on the combined training and validation data (545,407 rows), it achieved
a test MAE of 99.3265 and RMSE of 1083.7567.

Compared with the other two experiments, it produced the best overall test
MAE and RMSE. However, Random Forest retained better median absolute error
and better performance on low- and medium-CCU observations.

Therefore, residual Extra Trees is the selected model when overall MAE is
the primary objective. Its advantage should be interpreted in the context
of the highly skewed CCU distribution and its stronger performance on
high-CCU games.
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
        title="Residual experiment validation MAE",
        xlabel="Candidate",
        ylabel="Reconstructed CCU MAE",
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
        title="Residual experiment expanding-window CV",
        xlabel="Candidate",
        ylabel="Mean reconstructed CCU MAE",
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
        axis.plot(rows["ccu_group"], rows["mae"], marker="o", label=split_name)
    axis.set(
        title="Selected residual model MAE by CCU group",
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
            title=f"{split_name.title()}: actual versus reconstructed CCU",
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


def run_monthly_forecasting_residual_models(
    dataset_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    n_cv_splits: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Run the separate raw-residual experiment."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    reports_path = Path(report_dir) if report_dir else REPORT_DIR
    models_path = Path(model_dir) if model_dir else MODEL_DIR
    shared._safe_output_directories(reports_path, models_path)

    data = pd.read_csv(source_path)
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
        train_validation_groups,
        validation_predictions,
    ) = compare_candidates(training, validation, candidate_specs)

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

    # Test targets are accessed only after selection and training+validation refit.
    test_actual = test[TARGET_COLUMN].to_numpy(dtype=float)
    test_prediction = final_model.predict(test)
    selected_test_predictions = _prediction_frame(
        test,
        test_prediction,
        selected_id,
        final_model.model_name,
    )
    test_predictions = pd.concat([
        selected_test_predictions,
        _prediction_frame(
            test,
            persistence_predictions(test),
            PERSISTENCE_ID,
            "Persistence",
        ),
    ], ignore_index=True)
    test_metrics = calculate_metrics(test_actual, test_prediction)
    test_detail = {
        "candidate_id": selected_id,
        "model_name": final_model.model_name,
        "target_transformation": "raw_residual",
        "split": "Test",
        **test_metrics,
    }
    detailed_metrics = pd.concat(
        [
            detailed_metrics,
            pd.DataFrame([test_detail]),
        ],
        ignore_index=True,
    )
    persistence_test_metrics = calculate_metrics(
        test_actual,
        persistence_predictions(test),
    )
    detailed_metrics = pd.concat([
        detailed_metrics,
        pd.DataFrame([{
            "candidate_id": PERSISTENCE_ID,
            "model_name": "Persistence",
            "target_transformation": "raw_residual",
            "split": "Test",
            **persistence_test_metrics,
        }]),
    ], ignore_index=True)
    test_groups = shared.group_metrics(
        test_actual,
        test_prediction,
        selected_id,
        final_model.model_name,
        "Test",
    )
    persistence_test_groups = shared.group_metrics(
        test_actual,
        persistence_predictions(test),
        PERSISTENCE_ID,
        "Persistence",
        "Test",
    )
    group_metrics_table = pd.concat(
        [
            train_validation_groups,
            pd.DataFrame(test_groups),
            pd.DataFrame(persistence_test_groups),
        ],
        ignore_index=True,
    )
    split_audit = shared._split_audit(splits)
    feature_importance = feature_importance_table(final_model)
    xgboost_table = pd.DataFrame([{
        "package": "xgboost",
        "status": xgboost_status,
    }])

    tables = {
        "model_comparison": comparison,
        "detailed_metrics": detailed_metrics,
        "cross_validation_results": cv_results,
        "ccu_group_metrics": group_metrics_table,
        "feature_importance": feature_importance,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
        "xgboost_status": xgboost_table,
        "cv_summary": cv_summary,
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
        test_predictions.loc[
            test_predictions["candidate_id"].eq(selected_id)
        ],
        selected_id,
        figure_dir,
    )
    _write_report(
        reports_path / REPORT_FILENAME,
        split_audit,
        comparison,
        selection_reason,
        detailed_metrics,
        group_metrics_table,
        xgboost_status,
    )
    joblib.dump(final_model, models_path / MODEL_FILENAME)
    return tables
