# Steam Game Launch Advisor — EDA and Data Understanding

## Scope and reproducibility

This stage examines the approved first-following-calendar-month `avg_players` target (average concurrent users/players online, not unique players). It does not train a model, select features, transform or overwrite the target, or use Dataset 2 history as a predictor. Dataset 3 patch-note files were not loaded.

Run from the project root:

```powershell
python -m src.launch_advisor.eda
```

The workflow uses pandas, NumPy, Matplotlib, and SciPy. It loads Dataset 1 with the existing corrected-header loader and reads the saved eligible target table.

## Population integration

The left join retained **5,482 rows** and **5,482 unique AppIDs** from the eligible-target table. Dataset 1 had 125,855 metadata rows. There were **0 eligible records without a metadata match**. The join uses one-to-one validation, and no eligible rows are discarded. Dataset 1 records outside the target population are not added. The joined file is an EDA table, not a prediction feature matrix.

| check | value | details |
| --- | --- | --- |
| join_type | left | Eligible targets are the left table. |
| eligible_target_rows_before_join | 5482 |  |
| eligible_target_columns_before_join | 5 |  |
| metadata_rows_before_join | 125855 |  |
| metadata_columns_before_join | 40 |  |
| metadata_duplicate_appid_rows | 0 |  |
| target_duplicate_appid_rows | 0 |  |
| joined_rows | 5482 |  |
| joined_columns | 42 |  |
| unique_joined_appids | 5482 |  |
| unmatched_eligible_records | 0 |  |
| metadata_rows_not_in_target_population | 120373 |  |
| metadata_missing_cells_after_join | 27765 |  |
| target_name_or_release_date_mismatches | 0 | Compares copied identity fields with Dataset 1. |

## Target distribution

The raw target has **5,482** finite values. There are **13 exact zeros (0.2371%)**; zero is retained as a real observation. The mean is **935.274 CCU** and the median is **11.325 CCU** (mean/median = 82.58). The mean is therefore pulled far above the typical game by the long upper tail. The skewness coefficient is **69.36**, which indicates extreme right skew. Steam popularity is uneven: most eligible games have low first-month CCU, while a small number have very large audiences.

| metric | value |
| --- | --- |
| count | 5,482 |
| mean | 935.3 |
| median | 11.32 |
| standard_deviation | 2.189e+04 |
| minimum | 0 |
| 25th_percentile | 1.13 |
| median_quantile | 11.32 |
| 75th_percentile | 105.6 |
| 90th_percentile | 669.6 |
| 95th_percentile | 2,043 |
| 99th_percentile | 1.306e+04 |
| maximum | 1.585e+06 |
| skewness | 69.36 |
| zero_target_count | 13 |
| zero_target_percent | 0.2371 |
| positive_target_count | 5,469 |
| positive_target_percent | 99.76 |
| mean_to_median_ratio | 82.58 |
| non_finite_or_missing_values | 0 |

The largest observed target values include:

| AppID | Name | target_month | extreme_value |
| --- | --- | --- | --- |
| 578080 | PUBG: BATTLEGROUNDS | 2018-01 | 1.585e+06 |
| 553850 | HELLDIVERS™ 2 | 2024-03 | 2.17e+05 |
| 377160 | Fallout 4 | 2015-12 | 9.414e+04 |
| 271590 | Grand Theft Auto V Legacy | 2015-05 | 9.336e+04 |
| 582010 | Monster Hunter: World | 2018-09 | 8.858e+04 |

The raw histogram uses the original CCU values. The boxplot also uses raw values but uses a symmetric-log display axis and hides individual outlier markers for readability; all records remain in the data. The `log1p` histogram is diagnostic only. Given the skew, `log1p` is worth comparing in a later modeling stage, but this EDA does not assume it will perform better or replace the raw target.

![Raw target histogram](figures/target_histogram_raw.png)

![Raw target boxplot](figures/target_boxplot_raw.png)

![Diagnostic log1p target histogram](figures/target_histogram_log1p.png)

## Metadata quality, types, and structure

The joined EDA table has 5,482 rows and 42 columns. The saved `metadata_field_quality.csv` reports each field's storage type, analysis type, missing count and percentage, unique-value count, and prediction-time classification. `missing_values.csv` distinguishes missing values from numeric zero and explicit empty lists. Nothing is imputed or removed.

List-valued fields were inspected before counting. Genre, category, developer, publisher, tag, and screenshot cells use comma-separated text; language cells include Python-style bracketed lists such as `['English', 'French']` and `[]`. `[]` is treated as an explicit empty list, not as a missing value. Frequencies for multi-valued fields overlap because one game may list several items. High-cardinality developer, publisher, and tag distributions are limited to the top 25 items in saved frequency tables. Tag frequencies are descriptive only; Tags are forbidden in target associations and prediction inputs.

Release dates parse using the source format `%b %d, %Y`. There are 0 missing release dates in this eligible population. Release year and month are temporary descriptive groupings only; they are not added to the saved EDA table. The eligible release-date range is 2012-06-06 through 2025-08-14; no future-release cutoff was applied.

### Fields with the most missing values

| field | missing_count | missing_percent | dtype |
| --- | --- | --- | --- |
| Movies | 5482 | 100 | float64 |
| Score rank | 5480 | 99.96 | float64 |
| Notes | 4963 | 90.53 | str |
| Metacritic url | 4105 | 74.88 | str |
| Reviews | 3563 | 64.99 | str |
| Support url | 1568 | 28.6 | str |
| Support email | 1229 | 22.42 | str |
| Website | 1218 | 22.22 | str |

Missingness may reflect how much store information is available or how an attribute was collected. Its mechanism is not established by this analysis; missing values are not automatically treated as random.

### Numeric and categorical distributions

The numeric summary table includes descriptive statistics for numeric source columns. Post-launch fields in that table are descriptive-only and are not included in target associations. Price is reported in the source's documented US-dollar units and is a current snapshot value; zero denotes a current zero-price listing, not necessarily the launch price. Price has a median of $2.99 and a maximum of $269.99 in this population.

Required age is zero for 5,173 games (94.36%). Zero is the recorded source value, not a missing rating; this concentration also creates many tied ranks. Windows is unsupported for only 1 eligible game(s), so a two-group platform test would be uninformative. Mac and Linux support vary more. The category and genre frequency tables show the most common listed labels; their target summaries are descriptive and overlapping, not mutually exclusive group comparisons.

![Metadata missingness](figures/metadata_missingness_top15.png)

![Current price distribution](figures/price_histogram_raw.png)

![Required age values](figures/required_age_frequency.png)

![Release years](figures/release_year_frequency.png)

![Top genres](figures/top_genres.png)

![Top categories](figures/top_categories.png)

## Outliers and suspicious values

Tukey's IQR fences (`Q1 - 1.5 × IQR`, `Q3 + 1.5 × IQR`) are used as inspection flags, not deletion rules. For a strongly skewed or zero-concentrated variable, the upper fence can flag many legitimate observations. A zero IQR makes the rule especially uninformative for Required age or count-like fields. The target's largest observations can represent genuinely popular games; the earlier Phase 1 review also found high listed prices to be legitimate software listings. No valid target or price is removed.

| field | count | q1 | q3 | iqr | lower_fence | upper_fence | lower_flag_count | upper_flag_count | total_flag_count | flag_percent | zero_iqr | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target_avg_ccu | 5482 | 1.13 | 105.6 | 104.5 | -155.6 | 262.4 | 0 | 915 | 915 | 16.69 | False | Flag for inspection only; keep valid observations. |
| Price | 5482 | 0.99 | 6.99 | 6 | -8.01 | 15.99 | 0 | 330 | 330 | 6.02 | False | Flag for inspection only; keep valid observations. |
| Required age | 5482 | 0 | 0 | 0 | 0 | 0 | 0 | 309 | 309 | 5.637 | True | Flag for inspection only; keep valid observations. |
| Developer count | 5464 | 1 | 1 | 0 | 1 | 1 | 0 | 723 | 723 | 13.23 | True | Flag for inspection only; keep valid observations. |
| Publisher count | 5440 | 1 | 1 | 0 | 1 | 1 | 0 | 544 | 544 | 10 | True | Flag for inspection only; keep valid observations. |

The explicit validity checks found no suspicious metadata records.
Recoverable list-parser fallbacks are counted separately in `list_field_summary.csv` (42 cells).
No record is excluded by an IQR flag. The largest target and price observations are in `extreme_observations.csv` for transparent inspection.

## Exploratory relationships with the target

Only potential metadata candidates are compared with `target_avg_ccu`: Price, Required age, descriptive developer/publisher counts, and listed release year. Spearman's rank correlation is used because the target is heavily skewed and the questions concern monotonic association. Holm-adjusted p-values account for the small family of five exploratory comparisons. Large samples can make tiny associations statistically significant, so effect sizes and missingness matter.

| field | n_complete_pairs | spearman_rho | p_value_two_sided | p_value_holm_adjusted |
| --- | --- | --- | --- | --- |
| Required age | 5482 | 0.2381 | 1.705e-71 | 8.524e-71 |
| Price | 5482 | 0.1471 | 6.648e-28 | 2.659e-27 |
| Developer count | 5464 | 0.1056 | 4.898e-15 | 1.469e-14 |
| Publisher count | 5440 | 0.1006 | 1.007e-13 | 2.014e-13 |
| Release year | 5482 | -0.0008703 | 0.9486 | 0.9486 |

The rank associations range from weak to modest. Required age has the largest positive association (rho=0.238), followed by Price and the descriptive team-size counts; listed release year is close to zero. Several p-values are small, but that does not make these fields useful predictors. Required age's many zeros and the current-snapshot status of the other fields limit interpretation.

For the planned current-price group test, the median target is 34.545 CCU for Price = 0 and 9.590 CCU for Price > 0. The two-sided p-value is 3.21e-16 and the rank-biserial effect is 0.181. The test indicates a difference in the two target distributions at the 5% level, but not a causal or launch-time price effect.

The single planned group test follows the midterm's free-versus-paid example, but uses current `Price = 0` versus current `Price > 0` and the approved target. Mann–Whitney U is a rank-based test for two independent groups. Its null is equal target distributions; without similar distribution shapes it is not simply a test of medians. The independent game is the unit, but skew, ties, group-size imbalance, confounding, and the current-price snapshot limit interpretation. This test is exploratory and does not establish a causal or launch-time price effect.

| test | group_1 | group_2 | n_group_1 | n_group_2 | median_target_group_1 | median_target_group_2 | u_statistic | p_value_two_sided | probability_group_1_target_higher | rank_biserial_effect | test_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mann-Whitney U, two-sided | Current listed Price = 0 | Current listed Price > 0 | 794 | 4688 | 34.55 | 9.59 | 2.198e+06 | 3.208e-16 | 0.5905 | 0.1809 | Completed; asymptotic p-value with tie correction. |

Genre, category, age, platform, release-year, and release-month group summaries are descriptive. Multi-label genre/category groups overlap; no unadjusted significance claims are made for those comparisons.

The group medians vary across common genre/category labels, but games can appear in several groups. These are descriptive summaries, not independent experiments.

Top genre labels by frequency:

| group_value | game_count | target_median | target_q1 | target_q3 |
| --- | --- | --- | --- | --- |
| Indie | 3326 | 6.995 | 0.67 | 59.89 |
| Action | 2377 | 15.29 | 1.03 | 165.1 |
| Adventure | 2096 | 9.515 | 0.96 | 83.87 |
| Casual | 1518 | 2.52 | 0.37 | 21.18 |
| Strategy | 1391 | 28.35 | 3.11 | 192.9 |
| Simulation | 1265 | 30.56 | 2.93 | 175 |
| RPG | 1160 | 50.8 | 5.337 | 329 |
| Free To Play | 516 | 101.2 | 18.52 | 520.3 |

Top category labels by frequency:

| group_value | game_count | target_median | target_q1 | target_q3 |
| --- | --- | --- | --- | --- |
| Single-player | 5040 | 10.32 | 1.03 | 95.94 |
| Family Sharing | 4634 | 9.545 | 0.9825 | 84.26 |
| Steam Achievements | 3639 | 21.51 | 2.305 | 167.8 |
| Steam Trading Cards | 2892 | 21.51 | 2.643 | 174.9 |
| Steam Cloud | 2574 | 30.05 | 3.907 | 207.6 |
| Multi-player | 1845 | 56.34 | 5.79 | 375.4 |
| Full controller support | 1748 | 24.28 | 2.317 | 192.8 |
| PvP | 986 | 59.01 | 5.235 | 360.5 |

![Platform support group medians](figures/platform_support_target_medians.png)

![Genre target medians](figures/genre_target_medians.png)

![Category target medians](figures/category_target_medians.png)

![Current price-group target distributions](figures/price_group_target_boxplot.png)

![Exploratory Spearman correlation heatmap](figures/spearman_correlation_heatmap.png)

An association does not prove that a metadata field causes player activity. No forbidden field is included in the target-correlation or target-group analysis.

## Prediction-time availability and leakage

The classes below describe whether a field may be considered in a future, pre-launch prediction—not whether it is correlated with the target. No current Dataset 1 field is approved for the model by this EDA.

### A — forbidden

`Estimated owners`, `Peak CCU`, `Discount`, `Reviews`, `Metacritic score`, `Metacritic url`, `User score`, `Positive`, `Negative`, `Score rank`, `Recommendations`, `Average playtime forever`, `Average playtime two weeks`, `Median playtime forever`, `Median playtime two weeks`, `Tags`, `Post-launch player activity`, `Post-launch patch notes`

### B — potentially useful; verify historical availability

`Release date`, `Required age`, `Price`, `DLC count`, `About the game`, `Supported languages`, `Full audio languages`, `Header image`, `Website`, `Support url`, `Support email`, `Windows`, `Mac`, `Linux`, `Achievements`, `Notes`, `Developers`, `Publishers`, `Categories`, `Genres`, `Screenshots`, `Movies`

### C — descriptive/display-only

`Name`

### Join key / not a feature

`AppID`

### Outcome / not a feature

`target_avg_ccu`

### Target-construction metadata / not a feature

`target_month`

AppID is a join key only; `target_month` and `target_avg_ccu` are not predictors. Dataset 2's historical player observations and Dataset 3's post-launch patch notes are outside the prediction feature dataset. Dataset 3 was not loaded.

The earlier Phase 1 register labeled some fields such as Required age, Developers, and Publishers as preliminary SAFE candidates. This EDA follows the current instruction and classifies them as requiring historical availability verification. Price, genres, categories, platform support, release date, and other current store metadata likewise need a timestamped pre-launch record. A strong association is not evidence that a value existed at prediction time.

For each B-class field, the needed evidence is a reliable, timestamped store/API snapshot or archived launch-era record for the same AppID. In particular, verify launch price rather than current price, historical genre/category labels, team names, age rating, and platform support. Until then, these fields remain exploratory only.

## Limitations and outputs

The target population consists only of games with an observed following-calendar-month value. It is not every game in Dataset 1, and selection may depend on the coverage and availability of Dataset 2. Current metadata is a single snapshot, not a verified launch-day record. Group comparisons are unadjusted descriptive summaries; the Mann–Whitney test and Spearman tests are observational, not causal.

The EDA dataset and all tables are saved in `data/processed/` and `reports/eda/tables/`; 14 figures are in `reports/eda/figures/`. See the table CSVs for complete field-level counts and the availability register.

Method references: the local [midterm notebook](../../reference_material/academic_reference/midterm_notebook.ipynb), [midterm rubric](../../reference_material/academic_reference/midterm_rubric.md), [course study notes](../../reference_material/academic_reference/course_materials/course_content.txt), and [Phase 1 findings and availability register](../../reference_material/phase1/reports/final_project/phase1_findings.md). The midterm's Peak CCU analyses and proposed snapshot cutoffs were not reused.
