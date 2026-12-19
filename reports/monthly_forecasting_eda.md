# Monthly CCU Forecasting: EDA and Feature Audit

## Summary

The saved dataset contains 590,531 game-month rows and 33 columns. Every target is from the exact calendar month after its input month. The audit found no duplicate `(AppID, input_month)` keys, out-of-order keys, target-month alignment errors, or infinite numeric values. Dataset 1 metadata is a present-day snapshot, so its current values are not automatically valid inputs for historical rows.

The target is strongly right-skewed. Recent CCU-history features have strong descriptive associations with next-month CCU, but also overlap heavily. The approved effective-release-month rule would change the game-age feature for many rows and expose an existing bug for games without a listed release date. No dataset or model was changed in this audit.

## Data quality

| Check | Measured result |
|---|---:|
| Rows and columns | 590,531 × 33 |
| Unique games represented in paired rows | 6,649 |
| Duplicate AppID/input-month keys | 0 |
| Out-of-order keys | 0 |
| Input/target month alignment errors | 0 |
| Infinite numeric values | 0 |
| Genuine zero targets | 686 (0.1162%) |
| Pairs with a Dataset 1 metadata match | 557,675 |
| Inputs before the listed release month | 24,200 |

The selected checks agree with the saved validation summary. Dataset 2 observations without a Dataset 1 match remain in the paired dataset. The 24,200 pre-listed-release rows are preserved rather than removed.

Missing values in CCU-history features are consistent with unavailable preceding observations: the lag, one-month change, and two-month mean each miss 14,042 rows (2.38%); percentage change misses 14,688 (2.49%); the three-month mean and trend each miss 25,212 (4.27%). These are not zeroes. Dataset 1 fields are also missing for unmatched AppIDs: for example, price and release date each miss 32,856 rows (5.56%), genres miss 34,121 (5.78%), categories miss 37,725 (6.39%), and developer/publisher lists miss 35,177 (5.96%) and 39,926 (6.76%), respectively.

The platform and listed-date flags contain only `True`/`False` among non-missing values. Negative changes and trends are valid declines. Negative `game_age_months` values (24,200 rows) are a date-feature issue, not negative CCU. The current dataset also contains 4,999 zero game ages.

## Target distribution

| Statistic | `target_avg_players` |
|---|---:|
| Mean | 606.77 |
| Median | 11.40 |
| Standard deviation | 11,407.76 |
| Minimum | 0 |
| Q1 | 2.81 |
| Q3 | 63.65 |
| P90 | 343.19 |
| P95 | 964.62 |
| P99 | 9,815.41 |
| P99.9 | 60,788.24 |
| Maximum | 1,584,886.77 |

Raw skewness is 66.6745. `log1p(target)` has diagnostic skewness 0.9281 and retains genuine zero values. A log-scale modeling comparison may reduce the influence of very large games, but changes the error emphasis toward relative differences; predictions need a reverse transform and model evaluation must still include original CCU units. The 93,574 values above the Tukey upper fence of 154.91 are inspection flags, not grounds for deleting legitimate extremes.

The notebook includes a raw-scale histogram, a diagnostic log-scale histogram, and a symlog-axis boxplot. It also lists the ten largest target rows for inspection.

## Numerical feature findings

Spearman correlations with the target are strongest for the three-month mean (0.9781), two-month mean (0.9781), current input-month average (0.9765), previous-month average (0.9660), and historical maximum peak (0.7735). The two- and three-month means have a Spearman correlation of 0.9974; the current average also correlates 0.9951 with the two-month mean. These features may be redundant, but this audit does not select or remove features.

Changes and trends include valid decreases. Percentage change has large positive extremes when the prior-month denominator is small. Calendar seasonality and release year have near-zero row-level Spearman correlations in this dataset. Correlations are descriptive, are affected by the repeated monthly rows, and do not establish causation or prove that a feature will generalize.

The saved game-age feature is not reliable as currently constructed: it can be negative before the listed release month and is implausibly large for rows with missing release metadata. Interpret its distribution and target association only after the age logic is corrected.

## Dataset 1 metadata availability audit

Metadata coverage is summarized once per game (6,649 games), rather than counting a long-lived game repeatedly. Of these, 6,297 have a metadata match and 352 do not. For the matched games, current values still do not establish what was available at each historical input month.

| Metadata field | Coverage / measured detail | Historical assessment |
|---|---|---|
| Release date and release year | Release date missing for 352 games | Historically uncertain: this is the current listed value, not a versioned historical record. Preserve it as the listed date; do not treat it as verified launch-time information. |
| Genres | Missing for 362 games | Historically uncertain and potentially edited after launch. Current labels do not establish historical availability. |
| Categories | Missing for 408 games | Historically uncertain and potentially edited after launch. |
| Price | Missing for 352 games among paired games | Potentially affected by future information, sales, and market; the current value is not a historical price. |
| Windows / Mac / Linux | Each missing for 352 games. Windows: 6,296 true, 1 false; Mac: 2,269 true, 4,028 false; Linux: 1,628 true, 4,669 false | Historically uncertain and potentially changed. A present-day false value or missing value does not establish historical support status. |
| Required age | Missing for 352 games | Historically uncertain; the snapshot does not establish when the rating became available or how zero should be interpreted. |
| Supported languages | Missing for 352 games | Historically uncertain and potentially expanded over time. |
| Full audio languages | Missing for 352 games; 2,988 games have an explicit empty list (`[]`) | Historically uncertain and potentially changed. An explicit empty list is different from a missing cell. |
| Developers / developer count | Missing for 374 games | Historically uncertain; credits and company names can change. Names are also high-cardinality. |
| Publishers / publisher count | Missing for 425 games | Historically uncertain; credits can change and the fields have additional missingness. |
| Name | No missing values in the saved dataset | Display-only; not a model input. |
| AppID | No missing values | Join/group identifier only; not a model input. |

The per-game descriptive associations with each game's median monthly target were modest for price (Spearman 0.157), required age (0.237), developer count (0.102), and publisher count (0.110). These associations do not resolve historical availability and do not approve these fields for training.

## Effective release month and implementation implications

The approved operational rule is: use the first Dataset 2 observation month when it precedes the listed release month; otherwise use the listed month; if the listed date is missing, use the first observation. The original Dataset 1 release date must remain unchanged.

For the 6,649 games represented in paired rows:

- 4,245 use the listed release month.
- 2,052 use the first observed month because it precedes the listed month.
- 352 use the first observed month because the listed release date is missing.
- The resulting age differs on 212,760 paired rows, and none of the recalculated ages are negative.

The existing builder currently calculates age from the listed date and does not store an effective release month or its source. It also fails to guard missing listed dates: for example, AppID 2290 at input month 2012-07 has a saved age of 24,164 months. Before using age or rebuilding the dataset, implementation should derive the first observation per AppID from Dataset 2, preserve the original listed date and `release_year`, add effective-month and provenance fields, and calculate age only when an effective month exists. Keep listed-date diagnostics separate from effective-date provenance. This audit performed the calculation in memory only.

## Limitations and recommendations

- Dataset 1 is not a point-in-time metadata archive; current metadata cannot be assumed to have existed at each historical input month.
- The monthly observations repeatedly represent the same games, so row-level correlations and ordinary random splits can overstate independent evidence. Future evaluation should respect time and game grouping.
- Extreme CCU values and genuine zero targets were retained; this EDA does not determine the best model loss or target scale.
- The effective-month rule is an operational convention based on first observation, not proof of an official launch date.
- This stage did not select a final feature set, train a model, modify the target, or rebuild the saved dataset.

**Recommended next step:** approve implementation of the effective-release-month fields and the missing-release age fix. Rebuild and validate the dataset only after that approval; keep the target definition unchanged. Consider present-day metadata for training only after a separate availability policy is explicitly accepted.

The EDA notebook is [`monthly_forecasting_eda.ipynb`](./monthly_forecasting_eda.ipynb). Its generated figures are in [`monthly_forecasting_eda_figures/`](./monthly_forecasting_eda_figures/).
