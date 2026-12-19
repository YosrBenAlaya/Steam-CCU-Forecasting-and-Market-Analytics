# Monthly Next-Month Average CCU Forecasting: EDA

## Objective and method

Each row uses information through input month *t* to describe the average
concurrent players in exactly month *t+1*. Dataset 2 provides monthly CCU
observations; Dataset 1 provides supplementary, present-day metadata. This
analysis does not use patch notes, train a model, select features, interpolate
missing months, or remove valid extreme values.

## Measured observations

### Dataset structure and integrity

| metric | value |
| --- | --- |
| row_count | 590531 |
| column_count | 35 |
| unique_appids | 6649 |
| duplicate_appid_input_month_groups | 0 |
| duplicate_appid_input_month_rows | 0 |
| input_month_minimum | 2012-07 |
| input_month_maximum | 2025-08 |
| target_month_minimum | 2012-08 |
| target_month_maximum | 2025-09 |
| input_month_unparseable_rows | 0 |
| target_month_unparseable_rows | 0 |
| month_alignment_checked_rows | 590531 |
| month_alignment_error_rows | 0 |
| metadata_matched_rows | 557675 |
| metadata_unmatched_rows | 32856 |
| metadata_match_unknown_rows | 0 |
| genuine_zero_target_rows | 686 |
| negative_target_rows | 0 |
| missing_or_non_finite_target_rows | 0 |
| negative_game_age_rows | 24200 |
| missing_or_non_finite_game_age_rows | 32856 |
| non_finite_numeric_cells | 313765 |

Every input/target month pair is checked for exact next-calendar-month
alignment. Duplicate keys are counted, not silently removed. Missing historical
values indicate unavailable observations, not zero CCU.

### Target distribution

The target statistics below describe all rows. Zero values and valid extremes
are retained. The log1p statistic is a diagnostic only; the stored target is
unchanged.

| metric | value |
| --- | --- |
| count | 5.9053e+05 |
| missing_or_non_finite_count | 0 |
| zero_count | 686 |
| zero_percent | 0.11617 |
| mean | 606.77 |
| median | 11.4 |
| standard_deviation | 11408 |
| minimum | 0 |
| maximum | 1.5849e+06 |
| skewness | 66.675 |
| log1p_skewness_nonnegative_values | 0.9281 |
| log1p_count | 5.9053e+05 |
| percentile_25 | 2.81 |
| percentile_50 | 11.4 |
| percentile_75 | 63.65 |
| percentile_90 | 343.19 |
| percentile_95 | 964.62 |
| percentile_99 | 9815.4 |

The raw histogram, raw boxplot, and log1p histogram are saved in `figures/`.

### Historical features and missing data

| feature | count | missing_or_non_finite_count | missing_percent | mean | standard_deviation | minimum | median | maximum | skewness | percentile_25 | percentile_75 | percentile_90 | percentile_95 | percentile_99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input_avg_players | 590531 | 0 | 0 | 609.44 | 11357 | 0 | 11.49 | 1.5849e+06 | 66.693 | 2.82 | 64.29 | 347.5 | 977.95 | 9911.5 |
| lag_1_avg_players | 576489 | 14042 | 2.3779 | 618.18 | 11417 | 0 | 11.99 | 1.5849e+06 | 66.273 | 2.99 | 66.46 | 356.68 | 999.75 | 10097 |
| change_1m | 576489 | 14042 | 2.3779 | -2.435 | 1534.6 | -2.31e+05 | -0.08 | 4.2645e+05 | 43.701 | -2.39 | 1.2 | 13.34 | 51.41 | 561.64 |
| pct_change_1m | 575843 | 14688 | 2.4873 | 2.6838 | 361.79 | -1 | -0.023428 | 1.933e+05 | 373.51 | -0.17422 | 0.15105 | 0.49002 | 0.94648 | 4.3333 |
| mean_avg_players_2m | 576489 | 14042 | 2.3779 | 616.97 | 11418 | 0 | 12.195 | 1.5105e+06 | 65.985 | 3.085 | 67.035 | 357.74 | 998.34 | 10102 |
| mean_avg_players_3m | 565319 | 25212 | 4.2694 | 622.81 | 11457 | 0 | 12.68 | 1.4707e+06 | 65.229 | 3.2567 | 69.05 | 365.3 | 1012.3 | 10234 |
| trend_avg_players_3m | 565319 | 25212 | 4.2694 | -0.69655 | 1275.9 | -2.0961e+05 | -0.05 | 3.4856e+05 | 68.26 | -1.545 | 0.835 | 9.32 | 35.235 | 400.42 |
| historical_max_peak_players | 590531 | 0 | 0 | 5271.7 | 49431 | 0 | 353 | 3.236e+06 | 49.376 | 70 | 1754 | 6726 | 16097 | 90952 |
| game_age_months | 557675 | 32856 | 5.5638 | 58.504 | 48.322 | -134 | 51 | 338 | 0.71395 | 22 | 87 | 123 | 149 | 194 |
| months_since_first_observed_ccu | 590531 | 0 | 0 | 56.567 | 38.627 | 0 | 51 | 157 | 0.49462 | 24 | 84 | 112 | 128 | 149 |
| input_month_sin | 590531 | 0 | 0 | 0.0079435 | 0.70406 | -1 | 1.2246e-16 | 1 | -0.013022 | -0.5 | 0.86603 | 0.86603 | 1 | 1 |
| input_month_cos | 590531 | 0 | 0 | -0.009806 | 0.71003 | -1 | -1.837e-16 | 1 | 0.017047 | -0.86603 | 0.5 | 0.86603 | 1 | 1 |

The following availability table describes how many rows have each candidate
feature. Retention scenarios are hypothetical complete-case counts only; this
EDA does not drop rows.

| scenario | rows_available | percent_of_dataset | rows_not_available |
| --- | --- | --- | --- |
| All dataset rows retained | 590531 | 100 | 0 |
| Complete across historical feature candidates | 533455 | 90.335 | 57076 |
| Complete across present historical and metadata candidates | 519104 | 87.905 | 71427 |

Most-missing columns:

| feature | missing_count | missing_percent | dtype |
| --- | --- | --- | --- |
| Publisher count | 39926 | 6.761 | float64 |
| Publishers | 39926 | 6.761 | str |
| Categories | 37725 | 6.3883 | str |
| Developer count | 35177 | 5.9568 | float64 |
| Developers | 35177 | 5.9568 | str |
| Genres | 34121 | 5.778 | str |
| game_age_months | 32856 | 5.5638 | float64 |
| Supported languages | 32856 | 5.5638 | str |
| Release date | 32856 | 5.5638 | str |
| release_year | 32856 | 5.5638 | float64 |
| input_before_release_month | 32856 | 5.5638 | object |
| Price | 32856 | 5.5638 | float64 |

Missingness by chronological split is available in
`tables/missingness_by_chronological_split.csv`.

### Temporal coverage and chronological splits

| split | target_month_start | target_month_end | row_count | unique_games | minimum_input_month | maximum_input_month | minimum_target_month | maximum_target_month | alignment_error_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training |  | 2023-09 | 497664 | 6615 | 2012-07 | 2023-08 | 2012-08 | 2023-09 | 0 |
| Validation | 2023-10 | 2024-09 | 47743 | 4434 | 2023-09 | 2024-08 | 2023-10 | 2024-09 | 0 |
| Test | 2024-10 | 2025-09 | 45124 | 4245 | 2024-09 | 2025-08 | 2024-10 | 2025-09 | 0 |
| Unassigned |  |  | 0 | 0 |  |  |  |  | 0 |

Target-month and input-month summaries report pair/game counts and target/input
CCU averages and medians. Monthly target summaries are descriptive, including
for validation and test periods; they are not used to rank features or make
modeling decisions.

### CCU behavior and correlations

Input-CCU group boundaries are the one-third and two-thirds quantiles of
training-period `input_avg_players`: Low is at or below the lower cut, Medium
is above the lower cut and at or below the upper cut, and High is above the
upper cut. Group comparisons and feature-target correlations use training rows
only.

| input_ccu_group | boundary | lower_tertile_cut | upper_tertile_cut | row_count | target_count | input_ccu_minimum | input_ccu_maximum | target_mean | target_median | target_25th_percentile | target_75th_percentile | analysis_split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Low | input_avg_players <= 3.93 | 3.93 | 31.86 | 166053 | 166053 | 0 | 3.93 | 3.7627 | 1.29 | 0.41 | 2.42 | Training only |
| Medium | 3.93 < input_avg_players <= 31.86 | 3.93 | 31.86 | 165728 | 165728 | 3.94 | 31.86 | 15.423 | 10.31 | 6.16 | 17.59 | Training only |
| High | input_avg_players > 31.86 | 3.93 | 31.86 | 165883 | 165883 | 31.87 | 1.5849e+06 | 1635.6 | 132.36 | 58.49 | 433.94 | Training only |

| feature | pair_count | pearson_with_target | spearman_with_target | analysis_split |
| --- | --- | --- | --- | --- |
| mean_avg_players_3m | 475608 | 0.97447 | 0.97747 | Training only |
| mean_avg_players_2m | 485542 | 0.98228 | 0.97738 | Training only |
| input_avg_players | 497664 | 0.98906 | 0.97568 | Training only |
| lag_1_avg_players | 485542 | 0.96916 | 0.96447 | Training only |
| historical_max_peak_players | 497664 | 0.68204 | 0.78609 | Training only |
| months_since_first_observed_ccu | 497664 | 0.019117 | 0.14608 | Training only |
| game_age_months | 468955 | 0.0088252 | 0.088547 | Training only |
| change_1m | 485542 | 0.18386 | -0.067306 | Training only |
| pct_change_1m | 484896 | 0.0014594 | 0.050023 | Training only |
| trend_avg_players_3m | 475608 | 0.23603 | -0.044777 | Training only |
| input_month_cos | 497664 | 0.0018177 | 0.013538 | Training only |
| input_month_sin | 497664 | 0.00075326 | -0.00082257 | Training only |

Pearson and Spearman correlations are descriptive associations, not evidence of
causation. The current-input and historical-peak relationships are reported
separately; neither correlation is a feature-selection decision.

### Metadata and age diagnostics

| metadata_status | row_count | unique_games | row_percent |
| --- | --- | --- | --- |
| Matched | 557675 | 6297 | 94.436 |
| Unmatched | 32856 | 352 | 5.5638 |
| Unknown | 0 | 0 | 0 |

| measure | description | missing_rows | negative_rows | minimum | median | maximum |
| --- | --- | --- | --- | --- | --- | --- |
| game_age_months | Listed-release-based game age | 32856 | 24200 | -134 | 51 | 338 |
| months_since_first_observed_ccu | Dataset coverage age, not actual game age | 0 | 0 | 0 | 51 | 157 |
| first_observed_month | First valid Dataset 2 month; coverage start, not verified launch | 0 |  | 2012-07 |  | 2025-05 |
| listed_release_month | Calendar month parsed from the original Dataset 1 Release date | 32856 |  | 1997-06 |  | 2025-12 |
| input_month | Forecast input month | 0 |  | 2012-07 |  | 2025-08 |

`game_age_months` is calculated from the original listed Dataset 1 release
month and the input month. Negative values are retained and flagged by
`input_before_release_month`; missing listed dates leave game age missing.
`first_observed_month` is a Dataset 2 coverage start, not a verified launch
date. `months_since_first_observed_ccu` measures time since that coverage
start and must not be interpreted as actual game age.

## Interpretation and limitations

- A right-skewed target can make the raw histogram and mean sensitive to a
  small number of very large games. The log1p view helps visualize the body of
  the distribution but does not replace or alter the target.
- Missing lags and rolling features reflect unavailable consecutive
  observations; they are not zeroes. No row removal or imputation is performed.
- Current Dataset 1 metadata is not a historical snapshot, so its availability
  at each input month is uncertain.
- Repeated monthly rows from the same game are dependent observations. The
  proposed time split is verified without randomly splitting rows.
- Test-period targets are used only in descriptive target/time coverage tables.
  Feature correlations and input-CCU group comparisons use the training
  period only. No feature selection or modeling decision is made here.

## Figures

- [Raw target histogram](figures/target_raw_histogram.png)
- [Raw target boxplot](figures/target_raw_boxplot.png)
- [log1p target histogram](figures/target_log1p_histogram.png)
- [Historical feature distributions](figures/historical_feature_distributions.png)
- [Feature missingness](figures/feature_missingness.png)
- [Monthly temporal trends](figures/monthly_temporal_trends.png)
- [Training-only target by input-CCU group](figures/target_by_input_ccu_group_train_only.png)
- [Game age and observation coverage](figures/age_and_observation_coverage.png)
- [Metadata match coverage](figures/metadata_match_coverage.png)
