# Monthly next-month CCU feature experiments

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

| split | target_month_start | target_month_end | actual_rows | game_count | minimum_target_month | maximum_target_month |
| --- | --- | --- | --- | --- | --- | --- |
| training |  | 2023-09 | 451062 | 6281 | 2013-01 | 2023-09 |
| validation | 2023-10 | 2024-09 | 45298 | 3996 | 2023-10 | 2024-09 |
| test | 2024-10 | 2025-09 | 42375 | 3817 | 2024-10 | 2025-09 |

## Feature-configuration comparison

| feature_configuration | candidate_id | model_name | validation_mae | validation_rmse | selected |
| --- | --- | --- | --- | --- | --- |
| core_input_seasonality | core_input_seasonality__extra_trees_moderate_direct | Extra Trees | 117.75 | 2131.1 | False |
| core_no_seasonality | core_no_seasonality__random_forest_moderate_direct | Random Forest | 127.23 | 2306.6 | False |
| core_plus_history_input_seasonality | core_plus_history_input_seasonality__extra_trees_moderate_direct | Extra Trees | 113.53 | 1880.2 | False |
| core_plus_history_no_seasonality | core_plus_history_no_seasonality__extra_trees_moderate_direct | Extra Trees | 111.37 | 1656.8 | False |
| core_plus_history_prediction_seasonality | core_plus_history_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | 111.68 | 1821.5 | False |
| core_prediction_seasonality | core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | 108.66 | 1649.1 | True |

## Selected candidate

- Candidate: `core_prediction_seasonality__extra_trees_moderate_direct`
- Model: Extra Trees
- Feature configuration: `core_prediction_seasonality`
- Selection reason: Selected the eligible ML candidate with the lowest validation MAE; ties use validation RMSE, absolute training/validation MAE gap, then CV MAE standard deviation. Test metrics are not used.
- Validation MAE: 108.656
- Validation RMSE: 1649.14
- XGBoost status: available (3.4.1)

## Test performance

| candidate_id | model_name | split | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Test | 112.26 | 1197.9 | 0.99528 | 2.816 |

## Selected model and Persistence CCU-group metrics

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error | feature_configuration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistence__core_prediction_seasonality | Persistence | Validation | Low | target <= 3.93 | 6979 | 0.59151 | 1.2768 | -2.2457 | 0.39 | core_prediction_seasonality |
| persistence__core_prediction_seasonality | Persistence | Validation | Medium | 3.93 < target <= 31.86 | 20568 | 2.3812 | 9.1279 | -0.51355 | 1.21 | core_prediction_seasonality |
| persistence__core_prediction_seasonality | Persistence | Validation | High | target > 31.86 | 17751 | 283.71 | 2626.8 | 0.98809 | 15.76 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Validation | Low | target <= 3.93 | 6979 | 1.3842 | 2.4949 | -11.392 | 1.0296 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 20568 | 2.724 | 8.324 | -0.25867 | 1.5907 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Validation | High | target > 31.86 | 17751 | 273.57 | 2634.4 | 0.98802 | 16.506 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Test | Low | target <= 3.93 | 5006 | 1.2953 | 2.39 | -11.265 | 0.99831 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Test | Medium | 3.93 < target <= 31.86 | 19976 | 2.9516 | 7.4358 | 0.029861 | 1.635 | core_prediction_seasonality |
| core_prediction_seasonality__extra_trees_moderate_direct | Extra Trees | Test | High | target > 31.86 | 17393 | 269.73 | 1869.7 | 0.99525 | 16.705 | core_prediction_seasonality |
| persistence__core_prediction_seasonality | Persistence | Test | Low | target <= 3.93 | 5006 | 0.62521 | 1.6148 | -4.5992 | 0.4 | core_prediction_seasonality |
| persistence__core_prediction_seasonality | Persistence | Test | Medium | 3.93 < target <= 31.86 | 19976 | 2.5523 | 7.0739 | 0.12199 | 1.21 | core_prediction_seasonality |
| persistence__core_prediction_seasonality | Persistence | Test | High | target > 31.86 | 17393 | 259.89 | 1840.1 | 0.9954 | 15.51 | core_prediction_seasonality |

## Cross-validation eligibility

| candidate_id | cv_total_folds | cv_expected_folds | cv_successful_folds | cv_failed_folds | cv_mae_mean | cv_mae_std |
| --- | --- | --- | --- | --- | --- | --- |
| core_prediction_seasonality__extra_trees_moderate_direct | 3 | 3 | 3 | 0 | 109.3 | 14.928 |

## Limitations

The dataset consists of games with historical Dataset 2 observations, so
results may not generalize to all client games. The client prediction
interface uses the shared feature builder and needs no AppID or metadata
lookup, but that interface is outside this experiment stage. Repeated monthly
rows for the same game are not independent. Group metrics are descriptive;
correlation or predictive performance does not establish causation.
