# Monthly next-month average CCU: metadata-enhanced experiment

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

| split | target_month_start | target_month_end | expected_rows | actual_rows | row_count_matches_reference | minimum_target_month | maximum_target_month |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training |  | 2023-09 | 497664 | 497664 | True | 2012-08 | 2023-09 |
| validation | 2023-10 | 2024-09 | 47743 | 47743 | True | 2023-10 | 2024-09 |
| test | 2024-10 | 2025-09 | 45124 | 45124 | True | 2024-10 | 2025-09 |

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

This experiment compares 10 fixed machine-learning
configurations across 5 available model families, each with raw
and log1p target transformations. There are five families when XGBoost is
available. The target is transformed only during fit;
predictions are returned to the original CCU scale and clipped at zero.
Candidates with missing or non-finite metrics are excluded, with reasons in
the comparison table.

## Validation-based model selection

Selected candidate: **extra_trees_moderate_raw** (Extra Trees,
raw). Validation MAE:
115.21 CCU; validation RMSE:
1991.9 CCU. Selected the valid ML candidate with the lowest validation MAE; ties were broken by validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation.

CCU-group metrics are diagnostic only and are not a selection gate. The
tie-breakers are validation RMSE, absolute training/validation MAE gap, then
cross-validation MAE standard deviation. Test results are not used to select
models or tune configurations.

| candidate_id | model_name | target_transformation | parameters | training_mae | training_rmse | training_r2 | training_median_absolute_error | validation_mae | validation_rmse | validation_r2 | validation_median_absolute_error | candidate_error | cv_mae_mean | cv_mae_std | cv_rmse_mean | cv_rmse_std | cv_r2_mean | cv_r2_std | cv_median_absolute_error_mean | cv_median_absolute_error_std | selection_eligible | selection_reason | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw | Extra Trees | raw | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 60, "n_jobs": -1, "random_state": 42} | 76.342 | 1929.7 | 0.96539 | 3.4719 | 115.21 | 1991.9 | 0.98181 | 3.096 |  | 110.65 | 12.259 | 2549 | 1032.4 | 0.92893 | 0.070347 | 3.7803 | 0.2333 | True | Selected the valid ML candidate with the lowest validation MAE; ties were broken by validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation. | True |
| random_forest_moderate_log1p | Random Forest | log1p | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 67.801 | 1782.9 | 0.97046 | 1.3369 | 120 | 2332.5 | 0.97506 | 1.7067 |  | 92.8 | 9.0732 | 2193 | 1115 | 0.94319 | 0.064739 | 1.5746 | 0.50036 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| random_forest_moderate_raw | Random Forest | raw | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 71.265 | 1691.8 | 0.9734 | 2.0073 | 123.83 | 2391.5 | 0.97379 | 2.1253 |  | 104.71 | 13.432 | 2361 | 1261 | 0.93273 | 0.077807 | 2.2526 | 0.40123 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| extra_trees_moderate_log1p | Extra Trees | log1p | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 60, "n_jobs": -1, "random_state": 42} | 77.075 | 2324.5 | 0.94978 | 1.6191 | 127.56 | 2179.1 | 0.97823 | 1.8783 |  | 132.12 | 37.948 | 3726.7 | 640.33 | 0.86834 | 0.069183 | 1.714 | 0.53706 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| ridge_alpha_1_0_raw | Ridge | raw | {"alpha": 1.0} | 104.68 | 1317.5 | 0.98387 | 11.75 | 142.9 | 1801.2 | 0.98513 | 13.951 |  | 128.53 | 6.5481 | 1359.4 | 204.55 | 0.98423 | 0.0018205 | 13.339 | 0.81813 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| xgboost_moderate_raw | XGBoost | raw | {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5, "n_estimators": 100, "n_jobs": -1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8, "verbosity": 0} | 83.22 | 985.89 | 0.99097 | 7.5607 | 163.31 | 2292.5 | 0.97591 | 5.9239 |  | 221.77 | 67.527 | 5674.7 | 1503.9 | 0.67928 | 0.20576 | 7.9915 | 2.5152 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| histgradientboosting_moderate_raw | HistGradientBoosting | raw | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 106.11 | 2128.7 | 0.95789 | 14.499 | 251.79 | 2765.3 | 0.96495 | 12.361 |  | 246.92 | 47.572 | 5096.9 | 1221.7 | 0.75159 | 0.13573 | 13.288 | 2.2521 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| histgradientboosting_moderate_log1p | HistGradientBoosting | log1p | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 158.53 | 6019.1 | 0.66329 | 1.4922 | 297.18 | 8992.4 | 0.62936 | 1.7408 |  | 210.65 | 46.031 | 6855.9 | 646.55 | 0.59585 | 0.029187 | 1.5543 | 0.51902 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| xgboost_moderate_log1p | XGBoost | log1p | {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5, "n_estimators": 100, "n_jobs": -1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8, "verbosity": 0} | 157.67 | 6132 | 0.65054 | 1.5202 | 299.5 | 8982.1 | 0.6302 | 1.7046 |  | 205.73 | 60.738 | 6669.8 | 1336.3 | 0.62181 | 0.071718 | 1.57 | 0.5081 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| ridge_alpha_1_0_log1p | Ridge | log1p | {"alpha": 1.0} | 1.1814e+06 | 4.3579e+08 | -1.765e+09 | 11.881 | 2.1567e+06 | 2.645e+08 | -3.2067e+08 | 19.198 |  | 4.3299e+40 | 7.4996e+40 | 1.2324e+43 | 2.1346e+43 | -4.9688e+78 | 8.6063e+78 | 13.762 | 3.3739 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |

## Comparison with numerical-only ML experiment

The comparison uses the already generated numerical-only ML report artifacts
and checks that its split boundaries and row counts match this experiment.
Positive MAE change percentages mean the metadata-enhanced model reduced MAE;
negative values mean MAE increased.

Metadata did not improve MAE on both validation and test: validation MAE changed by 4.09% and test MAE changed by -3.46% versus the numerical-only experiment. Metadata did not reduce MAE in every CCU group on both periods; the group table shows where performance improved or deteriorated.

| scope | group | metric | numerical_only | metadata_enhanced | mae_improvement_percent |
| --- | --- | --- | --- | --- | --- |
| Selection | Selected configuration | Model family | Random Forest | Extra Trees |  |
| Selection | Selected configuration | Target transformation | log1p | raw |  |
| Validation | Overall | MAE | 120.12 | 115.21 | 4.0916 |
| Validation | Overall | RMSE | 2288.6 | 1991.9 |  |
| Test | Overall | MAE | 102.68 | 106.24 | -3.463 |
| Test | Overall | RMSE | 1241.9 | 1208.2 |  |
| Test | Overall | R2 | 0.99459 | 0.99488 |  |
| Validation | Low | MAE | 0.61087 | 3.5081 | -474.28 |
| Validation | Medium | MAE | 2.0367 | 3.8661 | -89.82 |
| Validation | High | MAE | 318.61 | 301.86 | 5.2577 |
| Test | Low | MAE | 0.67017 | 3.7145 | -454.27 |
| Test | Medium | MAE | 2.3118 | 3.9023 | -68.803 |
| Test | High | MAE | 260.97 | 267.03 | -2.3201 |

## Selected model final test metrics

The selected pipeline was refit on training plus validation before its single
final evaluation on the untouched test period.

| candidate_id | model_name | target_transformation | split | mae | rmse | r2 | median_absolute_error | candidate_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw | Extra Trees | raw | Test | 106.24 | 1208.2 | 0.99488 | 3.2862 |  |

## Selected model validation/test CCU-group metrics

The fixed training-derived groups are Low (target CCU <= 3.93), Medium
(3.93 < target CCU <= 31.86), and High (target CCU > 31.86). Group metrics
remain diagnostic and do not determine eligibility.

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw | Extra Trees | Validation | Low | target <= 3.93 | 9056 | 3.5081 | 5.8921 | -59.523 | 2.512 |
| extra_trees_moderate_raw | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 3.8661 | 19.02 | -5.586 | 1.9608 |
| extra_trees_moderate_raw | Extra Trees | Validation | High | target > 31.86 | 17850 | 301.86 | 3257.5 | 0.98171 | 16.724 |
| extra_trees_moderate_raw | Extra Trees | Test | Low | target <= 3.93 | 7094 | 3.7145 | 7.766 | -106.79 | 2.4497 |
| extra_trees_moderate_raw | Extra Trees | Test | Medium | 3.93 < target <= 31.86 | 20475 | 3.9023 | 12.593 | -1.7783 | 1.8292 |
| extra_trees_moderate_raw | Extra Trees | Test | High | target > 31.86 | 17555 | 267.03 | 1936.9 | 0.99486 | 17.275 |

## XGBoost availability

available (3.4.1)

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
