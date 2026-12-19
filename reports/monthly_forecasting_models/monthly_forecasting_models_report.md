# Monthly next-month average CCU model comparison

## Prediction task

The model predicts `target_avg_players` for the calendar month immediately
after the input month. This is a supervised regression problem because the
target is a nonnegative numerical CCU value.

## Features and preprocessing

Candidates use only these historical numerical features:

input_avg_players, lag_1_avg_players, change_1m, pct_change_1m, mean_avg_players_2m, mean_avg_players_3m, trend_avg_players_3m, historical_max_peak_players, months_since_first_observed_ccu, input_month_sin, input_month_cos.

AppID and Name are retained for identification only. Target month, raw input
month, Dataset 1 metadata, listed-release game age, and the target itself are
not model features. Numerical missing values are median-imputed inside a
scikit-learn pipeline. Linear Regression and Ridge also scale after imputation.
Each cross-validation fold fits its own preprocessing pipeline on that fold's
training rows.

## Chronological data splits

| split | target_month_start | target_month_end | expected_rows | actual_rows | row_count_matches_reference | minimum_target_month | maximum_target_month |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training |  | 2023-09 | 497664 | 497664 | True | 2012-08 | 2023-09 |
| validation | 2023-10 | 2024-09 | 47743 | 47743 | True | 2023-10 | 2024-09 |
| test | 2024-10 | 2025-09 | 45124 | 45124 | True | 2024-10 | 2025-09 |

Rows are split by target month, never randomly. Expanding-window folds are made
from unique training target months, keeping each month wholly within one fold.
The persistence baseline predicts the next month using `input_avg_players`.

## Candidate comparison and selection

Both raw-target and log1p-target versions are compared for eligible machine
learning candidates. All metrics are evaluated after inverse transformation
on the original CCU scale. The fixed validation period selects the final
configuration; training scores are diagnostic only.

The selected configuration is **persistence**. Persistence selected: no machine-learning candidate improved overall validation MAE while remaining non-inferior in all represented CCU groups.

| candidate_id | model_name | target_transformation | parameters | training_mae | training_rmse | training_r2 | training_median_absolute_error | validation_mae | validation_rmse | validation_r2 | validation_median_absolute_error | selection_eligible | selection_reason | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | Persistence | raw | {"feature": "input_avg_players"} | 87.269 | 1530.5 | 0.97823 | 1.63 | 112.34 | 1701.4 | 0.98673 | 1.81 | False | Persistence selected: no machine-learning candidate improved overall validation MAE while remaining non-inferior in all represented CCU groups. | True |
| random_forest_moderate_log1p | Random Forest | log1p | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 69.666 | 1814.1 | 0.96942 | 1.3655 | 120.12 | 2288.6 | 0.97599 | 1.707 | False | Did not improve overall validation MAE over persistence. | False |
| random_forest_moderate_raw | Random Forest | raw | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 73.584 | 1736.7 | 0.97197 | 2.3918 | 124.66 | 2394.4 | 0.97372 | 2.1883 | False | Did not improve overall validation MAE over persistence. | False |
| ridge_alpha_1_0_raw | Ridge | raw | {"alpha": 1.0} | 94.993 | 1321 | 0.98378 | 11.557 | 128.59 | 1802.7 | 0.98511 | 10.807 | False | Did not improve overall validation MAE over persistence. | False |
| linear_regression_default_raw | Linear Regression | raw | {} | 95.424 | 1321 | 0.98378 | 10.899 | 129.38 | 1802.9 | 0.9851 | 11.19 | False | Did not improve overall validation MAE over persistence. | False |
| histgradientboosting_moderate_log1p | HistGradientBoosting | log1p | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 228.51 | 8667.1 | 0.30188 | 1.4945 | 402.94 | 12494 | 0.28451 | 1.7447 | False | Did not improve overall validation MAE over persistence. | False |
| histgradientboosting_moderate_raw | HistGradientBoosting | raw | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 238.19 | 5924 | 0.67386 | 19.788 | 701.47 | 11297 | 0.41504 | 19.4 | False | Did not improve overall validation MAE over persistence. | False |
| linear_regression_default_log1p | Linear Regression | log1p | {} | 1.1546e+15 | 7.7718e+17 | -5.6134e+27 | 14.123 | 8.7323e+16 | 1.9079e+19 | -1.6684e+30 | 19.295 | False | Did not improve overall validation MAE over persistence. | False |
| ridge_alpha_1_0_log1p | Ridge | log1p | {"alpha": 1.0} | 1.1918e+15 | 8.0175e+17 | -5.9741e+27 | 13.928 | 1.1555e+17 | 2.5248e+19 | -2.9218e+30 | 19.803 | False | Did not improve overall validation MAE over persistence. | False |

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

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | Persistence | Training | Low | target <= 3.93 | 166452 | 0.61005 | 5.531 | -22.519 | 0.23 |
| persistence | Persistence | Training | Medium | 3.93 < target <= 31.86 | 165985 | 3.7165 | 12.289 | -1.6652 | 1.71 |
| persistence | Persistence | Training | High | target > 31.86 | 165227 | 258.51 | 2656.2 | 0.97811 | 22.21 |
| persistence | Persistence | Validation | Low | target <= 3.93 | 9056 | 0.62464 | 1.9035 | -5.3166 | 0.37 |
| persistence | Persistence | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 2.4699 | 9.5574 | -0.66294 | 1.23 |
| persistence | Persistence | Validation | High | target > 31.86 | 17850 | 297.27 | 2782.5 | 0.98666 | 15.87 |
| linear_regression_default_raw | Linear Regression | Training | Low | target <= 3.93 | 166452 | 10.19 | 15.618 | -186.53 | 7.0883 |
| linear_regression_default_raw | Linear Regression | Training | Medium | 3.93 < target <= 31.86 | 165985 | 10.644 | 21.1 | -6.8568 | 8.6032 |
| linear_regression_default_raw | Linear Regression | Training | High | target > 31.86 | 165227 | 266.46 | 2292.5 | 0.98369 | 25.835 |
| linear_regression_default_raw | Linear Regression | Validation | Low | target <= 3.93 | 9056 | 12.546 | 19.508 | -662.4 | 8.1591 |
| linear_regression_default_raw | Linear Regression | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 10.015 | 18.825 | -5.4515 | 8.0868 |
| linear_regression_default_raw | Linear Regression | Validation | High | target > 31.86 | 17850 | 327.98 | 2948.4 | 0.98502 | 21.016 |
| linear_regression_default_log1p | Linear Regression | Training | Low | target <= 3.93 | 166452 | 13.57 | 14.133 | -152.54 | 13.188 |
| linear_regression_default_log1p | Linear Regression | Training | Medium | 3.93 < target <= 31.86 | 165985 | 8.5943 | 20.171 | -6.1806 | 7.758 |
| linear_regression_default_log1p | Linear Regression | Training | High | target > 31.86 | 165227 | 3.4775e+15 | 1.3488e+18 | -5.6447e+27 | 118.12 |
| linear_regression_default_log1p | Linear Regression | Validation | Low | target <= 3.93 | 9056 | 19.597 | 22.073 | -848.36 | 19.462 |
| linear_regression_default_log1p | Linear Regression | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 13.68 | 33.836 | -19.842 | 13.029 |
| linear_regression_default_log1p | Linear Regression | Validation | High | target > 31.86 | 17850 | 2.3356e+17 | 3.1202e+19 | -1.6779e+30 | 121.31 |
| ridge_alpha_1_0_raw | Ridge | Training | Low | target <= 3.93 | 166452 | 8.8619 | 11.701 | -104.25 | 7.6773 |
| ridge_alpha_1_0_raw | Ridge | Training | Medium | 3.93 < target <= 31.86 | 165985 | 10.582 | 20.716 | -6.5737 | 8.9825 |
| ridge_alpha_1_0_raw | Ridge | Training | High | target > 31.86 | 165227 | 266.56 | 2292.6 | 0.98369 | 25.869 |
| ridge_alpha_1_0_raw | Ridge | Validation | Low | target <= 3.93 | 9056 | 8.8856 | 12.034 | -251.45 | 7.106 |
| ridge_alpha_1_0_raw | Ridge | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 9.8451 | 18.536 | -5.2546 | 7.93 |
| ridge_alpha_1_0_raw | Ridge | Validation | High | target > 31.86 | 17850 | 327.94 | 2948.1 | 0.98502 | 20.958 |
| ridge_alpha_1_0_log1p | Ridge | Training | Low | target <= 3.93 | 166452 | 13.64 | 14.098 | -151.8 | 12.844 |
| ridge_alpha_1_0_log1p | Ridge | Training | Medium | 3.93 < target <= 31.86 | 165985 | 8.5019 | 20.539 | -6.4448 | 7.5072 |
| ridge_alpha_1_0_log1p | Ridge | Training | High | target > 31.86 | 165227 | 3.5896e+15 | 1.3915e+18 | -6.0074e+27 | 118.44 |
| ridge_alpha_1_0_log1p | Ridge | Validation | Low | target <= 3.93 | 9056 | 21.177 | 23.228 | -939.55 | 20.215 |
| ridge_alpha_1_0_log1p | Ridge | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 13.931 | 35.071 | -21.392 | 13.102 |
| ridge_alpha_1_0_log1p | Ridge | Validation | High | target > 31.86 | 17850 | 3.0906e+17 | 4.1291e+19 | -2.9384e+30 | 121.2 |
| random_forest_moderate_raw | Random Forest | Training | Low | target <= 3.93 | 166452 | 2.9487 | 21.562 | -356.43 | 0.69299 |
| random_forest_moderate_raw | Random Forest | Training | Medium | 3.93 < target <= 31.86 | 165985 | 4.6477 | 18.479 | -5.0264 | 2.0464 |
| random_forest_moderate_raw | Random Forest | Training | High | target > 31.86 | 165227 | 213.99 | 3013.9 | 0.97182 | 21.438 |
| random_forest_moderate_raw | Random Forest | Validation | Low | target <= 3.93 | 9056 | 1.3919 | 4.394 | -32.659 | 0.63773 |
| random_forest_moderate_raw | Random Forest | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 2.9019 | 9.9193 | -0.79124 | 1.3939 |
| random_forest_moderate_raw | Random Forest | Validation | High | target > 31.86 | 17850 | 329.34 | 3915.9 | 0.97357 | 17.103 |
| random_forest_moderate_log1p | Random Forest | Training | Low | target <= 3.93 | 166452 | 0.46676 | 1.9067 | -1.795 | 0.23884 |
| random_forest_moderate_log1p | Random Forest | Training | Medium | 3.93 < target <= 31.86 | 165985 | 2.5925 | 5.1459 | 0.53267 | 1.4341 |
| random_forest_moderate_log1p | Random Forest | Training | High | target > 31.86 | 165227 | 206.76 | 3148.4 | 0.96925 | 17.318 |
| random_forest_moderate_log1p | Random Forest | Validation | Low | target <= 3.93 | 9056 | 0.61087 | 1.4593 | -2.7123 | 0.37306 |
| random_forest_moderate_log1p | Random Forest | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 2.0367 | 5.1763 | 0.51221 | 1.1305 |
| random_forest_moderate_log1p | Random Forest | Validation | High | target > 31.86 | 17850 | 318.61 | 3742.9 | 0.97586 | 15.052 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Training | Low | target <= 3.93 | 166452 | 21.831 | 27.414 | -576.77 | 21.901 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Training | Medium | 3.93 < target <= 31.86 | 165985 | 14.592 | 113.41 | -226 | 13.121 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Training | High | target > 31.86 | 165227 | 680.78 | 10280 | 0.67208 | 24.419 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Validation | Low | target <= 3.93 | 9056 | 26.736 | 125.36 | -27396 | 20.871 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 40.197 | 357.42 | -2324.7 | 15.841 |
| histgradientboosting_moderate_raw | HistGradientBoosting | Validation | High | target > 31.86 | 17850 | 1815.7 | 18471 | 0.41199 | 26.386 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Training | Low | target <= 3.93 | 166452 | 0.53388 | 2.7377 | -4.7618 | 0.26044 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Training | Medium | 3.93 < target <= 31.86 | 165985 | 2.8852 | 5.8292 | 0.40033 | 1.559 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Training | High | target > 31.86 | 165227 | 684.85 | 15042 | 0.29798 | 19.576 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Validation | Low | target <= 3.93 | 9056 | 0.60523 | 1.4417 | -2.6234 | 0.37638 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 2.0499 | 5.2701 | 0.49437 | 1.1535 |
| histgradientboosting_moderate_log1p | HistGradientBoosting | Validation | High | target > 31.86 | 17850 | 1075 | 20433 | 0.28044 | 15.697 |
| persistence | Persistence | Test | Low | target <= 3.93 | 7094 | 0.76475 | 4.9147 | -42.171 | 0.39 |
| persistence | Persistence | Test | Medium | 3.93 < target <= 31.86 | 20475 | 2.7956 | 10.072 | -0.7774 | 1.23 |
| persistence | Persistence | Test | High | target > 31.86 | 17555 | 258.87 | 1832.2 | 0.9954 | 15.76 |

## Final test evaluation

After selection, the selected configuration is refit on training plus
validation data, then evaluated on the untouched test period once.

| candidate_id | model_name | target_transformation | split | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | Persistence | raw | Test | 102.1 | 1142.8 | 0.99542 | 2.03 |

## Optional XGBoost status

not tested: XGBoost unavailable or incompatible (No module named 'xgboost')

## Feature importance

The selected final estimator does not expose feature importance.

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
