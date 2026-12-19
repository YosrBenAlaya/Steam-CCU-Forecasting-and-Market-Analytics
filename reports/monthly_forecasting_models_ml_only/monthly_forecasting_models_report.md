# Monthly next-month average CCU: ML-only comparison

## Prediction task

This is a supervised monthly regression task. Each prediction estimates
`target_avg_players`, the average concurrent users in exactly the calendar
month after the input month.

## Candidates and preprocessing

This experiment compares 10 machine-learning candidate
configurations, using both raw and log1p target transformations. Persistence
is intentionally excluded because this experiment compares machine-learning
models only. No other non-ML baseline is used.

Candidates use only these historical numerical features:

input_avg_players, lag_1_avg_players, change_1m, pct_change_1m, mean_avg_players_2m, mean_avg_players_3m, trend_avg_players_3m, historical_max_peak_players, months_since_first_observed_ccu, input_month_sin, input_month_cos.

Missing feature values are median-imputed inside each model pipeline. Linear
Regression and Ridge also scale features after imputation. Preprocessing is
fitted separately within each expanding-window CV fold.

## Chronological evaluation

| split | target_month_start | target_month_end | expected_rows | actual_rows | row_count_matches_reference | minimum_target_month | maximum_target_month |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training |  | 2023-09 | 497664 | 497664 | True | 2012-08 | 2023-09 |
| validation | 2023-10 | 2024-09 | 47743 | 47743 | True | 2023-10 | 2024-09 |
| test | 2024-10 | 2025-09 | 45124 | 45124 | True | 2024-10 | 2025-09 |

Rows are split by target month, never randomly. Expanding-window folds use
whole target months from the training period. Validation metrics are used for
model selection. The test period is accessed only after the selected
configuration is fixed and is used once for final evaluation.

## Validation-based selection

The selected candidate is **random_forest_moderate_log1p**. Its validation MAE is
120.12 CCU and its validation RMSE is
2288.6 CCU. Selected the valid ML candidate with the lowest validation MAE; ties were broken by validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation.

Candidates with missing or non-finite training, validation, or CV metrics are
excluded, with the reason recorded in the comparison table. CCU-group
performance is reported for interpretation, but is not a selection gate.

| candidate_id | model_name | target_transformation | parameters | training_mae | training_rmse | training_r2 | training_median_absolute_error | validation_mae | validation_rmse | validation_r2 | validation_median_absolute_error | cv_mae_mean | cv_mae_std | cv_rmse_mean | cv_rmse_std | cv_r2_mean | cv_r2_std | cv_median_absolute_error_mean | cv_median_absolute_error_std | selection_eligible | selection_reason | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest_moderate_log1p | Random Forest | log1p | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 69.666 | 1814.1 | 0.96942 | 1.3655 | 120.12 | 2288.6 | 0.97599 | 1.707 | 93.41 | 9.1671 | 2234.8 | 1141.5 | 0.94085 | 0.067166 | 1.5897 | 0.49355 | True | Selected the valid ML candidate with the lowest validation MAE; ties were broken by validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation. | True |
| random_forest_moderate_raw | Random Forest | raw | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 73.584 | 1736.7 | 0.97197 | 2.3918 | 124.66 | 2394.4 | 0.97372 | 2.1883 | 106.91 | 15.379 | 2405.4 | 1245.4 | 0.93099 | 0.07592 | 2.4739 | 0.33696 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| ridge_alpha_1_0_raw | Ridge | raw | {"alpha": 1.0} | 94.993 | 1321 | 0.98378 | 11.557 | 128.59 | 1802.7 | 0.98511 | 10.807 | 113.73 | 5.4515 | 1359.1 | 208.03 | 0.98424 | 0.0018887 | 13.281 | 5.6275 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| linear_regression_default_raw | Linear Regression | raw | {} | 95.424 | 1321 | 0.98378 | 10.899 | 129.38 | 1802.9 | 0.9851 | 11.19 | 114.04 | 5.6301 | 1359.2 | 207.86 | 0.98423 | 0.0018854 | 13.102 | 5.5422 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| histgradientboosting_moderate_log1p | HistGradientBoosting | log1p | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 228.51 | 8667.1 | 0.30188 | 1.4945 | 402.94 | 12494 | 0.28451 | 1.7447 | 275.28 | 48.767 | 9200.5 | 1101.1 | 0.27567 | 0.024773 | 1.562 | 0.51651 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| xgboost_moderate_log1p | XGBoost | log1p | {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5, "n_estimators": 100, "n_jobs": -1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8, "verbosity": 0} | 230.7 | 8752.8 | 0.288 | 1.5299 | 408.07 | 12673 | 0.2639 | 1.7188 | 271.17 | 53.037 | 9273.5 | 1103.7 | 0.26362 | 0.038265 | 1.5895 | 0.4974 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| xgboost_moderate_raw | XGBoost | raw | {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5, "n_estimators": 100, "n_jobs": -1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8, "verbosity": 0} | 219.07 | 5882.6 | 0.6784 | 8.866 | 678.48 | 11558 | 0.38764 | 7.3436 | 391.3 | 111.72 | 8937.8 | 1315.1 | 0.31402 | 0.10734 | 8.6091 | 1.9051 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| histgradientboosting_moderate_raw | HistGradientBoosting | raw | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 238.19 | 5924 | 0.67386 | 19.788 | 701.47 | 11297 | 0.41504 | 19.4 | 422.43 | 102.18 | 9100.3 | 1207 | 0.28523 | 0.13026 | 16.406 | 0.51376 | True | Valid; ranked by validation MAE, validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. | False |
| linear_regression_default_log1p | Linear Regression | log1p | {} | 1.1546e+15 | 7.7718e+17 | -5.6134e+27 | 14.123 | 8.7323e+16 | 1.9079e+19 | -1.6684e+30 | 19.295 | 4.9247e+80 | 8.5298e+80 | 1.7229e+83 | 2.9842e+83 | -9.7119e+158 | inf | 15.049 | 1.7338 | False | Excluded because metrics are missing or non-finite: cv_r2_std. | False |
| ridge_alpha_1_0_log1p | Ridge | log1p | {"alpha": 1.0} | 1.1918e+15 | 8.0175e+17 | -5.9741e+27 | 13.928 | 1.1555e+17 | 2.5248e+19 | -2.9218e+30 | 19.803 | 7.3219e+80 | 1.2682e+81 | 2.5618e+83 | 4.4372e+83 | -2.1472e+159 | inf | 15.421 | 1.8627 | False | Excluded because metrics are missing or non-finite: cv_r2_std. | False |

## Selected model: final test metrics

After selection, this configuration was refit on training plus validation
data, then evaluated on the untouched test period.

| candidate_id | model_name | target_transformation | split | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest_moderate_log1p | Random Forest | log1p | Test | 102.68 | 1241.9 | 0.99459 | 1.9749 |

## Selected model: CCU-group performance

The fixed groups are Low (target CCU <= 3.93), Medium (3.93 < target CCU <=
31.86), and High (target CCU > 31.86). Group metrics are descriptive and do
not affect selection.

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_forest_moderate_log1p | Random Forest | Validation | Low | target <= 3.93 | 9056 | 0.61087 | 1.4593 | -2.7123 | 0.37306 |
| random_forest_moderate_log1p | Random Forest | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 2.0367 | 5.1763 | 0.51221 | 1.1305 |
| random_forest_moderate_log1p | Random Forest | Validation | High | target > 31.86 | 17850 | 318.61 | 3742.9 | 0.97586 | 15.052 |
| random_forest_moderate_log1p | Random Forest | Test | Low | target <= 3.93 | 7094 | 0.67017 | 2.733 | -12.35 | 0.39242 |
| random_forest_moderate_log1p | Random Forest | Test | Medium | 3.93 < target <= 31.86 | 20475 | 2.3118 | 6.5106 | 0.25735 | 1.1988 |
| random_forest_moderate_log1p | Random Forest | Test | High | target > 31.86 | 17555 | 260.97 | 1991 | 0.99457 | 15.231 |

## XGBoost availability

available

## Feature importance

| feature | importance | model_name |
| --- | --- | --- |
| input_avg_players | 0.64706 | Random Forest |
| mean_avg_players_2m | 0.25218 | Random Forest |
| mean_avg_players_3m | 0.074392 | Random Forest |
| lag_1_avg_players | 0.019849 | Random Forest |
| months_since_first_observed_ccu | 0.0013789 | Random Forest |
| historical_max_peak_players | 0.0013405 | Random Forest |
| trend_avg_players_3m | 0.0010545 | Random Forest |
| pct_change_1m | 0.00084463 | Random Forest |
| input_month_cos | 0.00072835 | Random Forest |
| change_1m | 0.0005978 | Random Forest |
| input_month_sin | 0.00057565 | Random Forest |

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
