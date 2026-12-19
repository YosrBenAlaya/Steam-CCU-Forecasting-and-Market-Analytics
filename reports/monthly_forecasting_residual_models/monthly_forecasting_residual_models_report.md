# Monthly next-month CCU residual-learning experiment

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

| split | target_month_start | target_month_end | expected_rows | actual_rows | row_count_matches_reference | minimum_target_month | maximum_target_month |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training |  | 2023-09 | 497664 | 497664 | True | 2012-08 | 2023-09 |
| validation | 2023-10 | 2024-09 | 47743 | 47743 | True | 2023-10 | 2024-09 |
| test | 2024-10 | 2025-09 | 45124 | 45124 | True | 2024-10 | 2025-09 |

Training, validation, and test boundaries match the existing monthly
forecasting experiments. Expanding-window CV uses training target months only
and whole-month validation blocks. The test period is not accessed until model
selection and training-plus-validation retraining are complete.

## Selection

Selected candidate: **extra_trees_moderate_raw_residual**. Selected the valid ML candidate with the lowest validation MAE; ties used validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation.

Selection uses validation MAE as the primary criterion, followed by validation
RMSE, absolute training/validation MAE gap, and CV MAE standard deviation.
Persistence is reported but is not eligible. Invalid candidates are excluded.

| candidate_id | model_name | target_transformation | parameters | training_mae | training_rmse | training_r2 | training_median_absolute_error | validation_mae | validation_rmse | validation_r2 | validation_median_absolute_error | candidate_error | cv_mae_std | cv_total_folds | cv_successful_folds | cv_failed_folds | absolute_train_validation_mae_gap | selection_eligible | selection_reason | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw_residual | Extra Trees | raw_residual | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 60, "n_jobs": -1, "random_state": 42} | 74.916 | 1247.8 | 0.98553 | 2.9571 | 105.95 | 1621.8 | 0.98794 | 2.8443 |  | 9.5636 | 3 | 3 | 0 | 31.029 | True | Selected the valid ML candidate with the lowest validation MAE; ties used validation RMSE, absolute train/validation MAE gap, and CV MAE standard deviation. | True |
| random_forest_moderate_raw_residual | Random Forest | raw_residual | {"max_depth": 18, "max_features": 0.8, "min_samples_leaf": 10, "min_samples_split": 20, "n_estimators": 40, "n_jobs": -1, "random_state": 42} | 76.103 | 1232.3 | 0.98589 | 2.7902 | 106.96 | 1691.6 | 0.98688 | 2.9502 |  | 9.3674 | 3 | 3 | 0 | 30.862 | True | Eligible ML candidate. | False |
| persistence | Persistence | raw_residual | {"feature": "input_avg_players"} | 87.269 | 1530.5 | 0.97823 | 1.63 | 112.34 | 1701.4 | 0.98673 | 1.81 |  | 12.075 | 3 | 3 | 0 | 25.071 | False | Persistence benchmark; excluded from ML selection. | False |
| ridge_alpha_1_0_raw_residual | Ridge | raw_residual | {"alpha": 1.0} | 94.562 | 1320.2 | 0.9838 | 11.537 | 128.4 | 1802.5 | 0.98511 | 10.794 |  | 9.3807 | 3 | 3 | 0 | 33.841 | True | Eligible ML candidate. | False |
| xgboost_moderate_raw_residual | XGBoost | raw_residual | {"colsample_bytree": 0.8, "gamma": 0.0, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5, "n_estimators": 100, "n_jobs": -1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8, "verbosity": 0} | 75.498 | 1000.6 | 0.9907 | 2.8186 | 141 | 1876.5 | 0.98386 | 2.9704 |  | 9.723 | 3 | 3 | 0 | 65.502 | True | Eligible ML candidate. | False |
| histgradientboosting_moderate_raw_residual | HistGradientBoosting | raw_residual | {"early_stopping": false, "l2_regularization": 1.0, "learning_rate": 0.08, "max_depth": 10, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 30, "random_state": 42} | 78.838 | 1116.4 | 0.98842 | 2.6634 | 144.52 | 1704.2 | 0.98669 | 2.837 |  | 10.625 | 3 | 3 | 0 | 65.68 | True | Eligible ML candidate. | False |

## Benchmark and final test metrics

Persistence benchmark metrics are shown in the detailed metric tables. The
selected ML model is refit on training plus validation and evaluated once on
the untouched test period.

| candidate_id | model_name | target_transformation | split | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw_residual | Extra Trees | raw_residual | Test | 99.327 | 1083.8 | 0.99588 | 2.948 |
| persistence | Persistence | raw_residual | Test | 102.1 | 1142.8 | 0.99542 | 2.03 |

## CCU-group metrics

Low is target CCU <= 3.93, Medium is 3.93 < target CCU <= 31.86, and High is
target CCU > 31.86. These groups are diagnostic and do not gate selection.

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| extra_trees_moderate_raw_residual | Extra Trees | Validation | Low | target <= 3.93 | 9056 | 2.1539 | 3.1131 | -15.895 | 1.9787 |
| extra_trees_moderate_raw_residual | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 20837 | 3.2176 | 9.2442 | -0.55572 | 2.1613 |
| extra_trees_moderate_raw_residual | Extra Trees | Validation | High | target > 31.86 | 17850 | 278.52 | 2652.4 | 0.98788 | 16.034 |
| extra_trees_moderate_raw_residual | Extra Trees | Test | Low | target <= 3.93 | 7094 | 2.202 | 5.28 | -48.827 | 1.9073 |
| extra_trees_moderate_raw_residual | Extra Trees | Test | Medium | 3.93 < target <= 31.86 | 20475 | 3.5854 | 10.385 | -0.88958 | 2.1809 |
| extra_trees_moderate_raw_residual | Extra Trees | Test | High | target > 31.86 | 17555 | 250.24 | 1737.5 | 0.99586 | 16.128 |

## Persistence benchmark

| candidate_id | model_name | target_transformation | split | mae | rmse | r2 | median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| persistence | Persistence | raw_residual | Training | 87.269 | 1530.5 | 0.97823 | 1.63 |
| persistence | Persistence | raw_residual | Validation | 112.34 | 1701.4 | 0.98673 | 1.81 |
| persistence | Persistence | raw_residual | Test | 102.1 | 1142.8 | 0.99542 | 2.03 |

## XGBoost status

available (3.4.1)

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
