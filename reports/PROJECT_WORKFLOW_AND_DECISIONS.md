# Steam Game CCU Forecaster: Project Workflow and Decisions

**Status as of 2026-12-05:** The monthly next-calendar-month dataset and its EDA are complete. No model has been trained. The current saved game-age feature needs correction before it is considered reliable.

## Project at a glance

The project began as a cold-start Steam launch advisor: estimate player activity using information that could be known before a game launches. The local metadata file is a present-day snapshot, however, and the project did not have point-in-time historical metadata values for the same pre-launch inputs. The feature-availability review therefore found no defensible cold-start training features.

The current objective is different: predict one game's average concurrent players (CCU) in the calendar month immediately after an observed input month. For an input month `t`, the target is Dataset 2 `avg_players` for exactly `t+1`. The prediction uses information available through `t`, including earlier monthly player history. This is a rolling one-month-ahead forecast for existing games, not a launch-time prediction.

| Dataset | Contents and role |
|---|---|
| Dataset 1: original Kaggle `games.csv` | One row per game, with store metadata such as name, listed release date, genres, categories, price, platforms, languages, developers, and publishers. It is supplementary metadata, not a historical snapshot. The original 125,855-row file is preserved. |
| Dataset 2: `steam_monthly_players.csv` | Monthly game-level observations, including `avg_players` and `peak_players`. It supplies the current model's input history and the next-month target. |
| Dataset 3: cleaned patch-note JSON files | Deferred. Patch-note and Wayback research records are not approved model inputs and are not part of the monthly forecasting dataset. |

## Chronological stages

### Stage 1 - Initial problem definition and source datasets

1. **Objective:** Start a Steam Game Launch Advisor that estimates player activity for games with no launch history.
2. **What we did:** Defined a cold-start problem and initially described six first-year outcomes: annual average and highest monthly peak; the same two measures for months 1-6; and the same two measures for months 7-12. Average outcomes were to use means of monthly `avg_players`; peak outcomes were to use maxima of monthly `peak_players`.
3. **Datasets and files:** Identified original Dataset 1 `data/raw/games.csv`, Dataset 2 `data/raw/steam_monthly_players.csv`, and Dataset 3 cleaned patch notes. The current corrected-header and monthly loaders are in [`data_preparation.py`](../src/launch_advisor/data_preparation.py).
4. **Methods:** Kept game metadata and monthly player observations as separate sources, with AppID as the link between them. The raw game file's malformed combined `DiscountDLC count` header is split in memory by the loader.
5. **Why:** The first dataset described games, while the monthly dataset provided outcomes and histories. Keeping their roles separate made it possible to define targets from monthly observations without treating post-launch activity as launch-time information.
6. **What we discovered:** Dataset 1 has 125,855 rows and 40 columns after the in-memory header correction. Dataset 2 has 612,265 monthly rows, seven columns, and 6,729 AppIDs.
7. **Decisions:** Preserve the original raw file; do not substitute the newer Kaggle version. Keep Dataset 3 separate from model inputs. The six first-year outcomes were the original project definition, not the current target.
8. **Outputs:** Source loaders and the original cold-start target builder are in `src/launch_advisor/`. The preserved raw files remain under `data/raw/`.
9. **Limitations:** A launch-time prediction requires historical examples containing information that was actually available before launch. The existence of a field in a current metadata export does not prove that it was available at launch.

### Stage 2 - Initial data inspection, cleaning rules, quality checks, and joining

1. **Objective:** Understand the source data and establish reliable identifiers, dates, numeric values, and joins before constructing targets.
2. **What we did:** Inspected the original games table and monthly observations. Corrected the combined header in memory, parsed listed release dates and month labels, checked identifiers and duplicate keys, and counted missing and zero values without filling them.
3. **Datasets and files:** [`phase1_findings.md`](../reference_material/phase1/reports/final_project/phase1_findings.md), [`data_preparation.py`](../src/launch_advisor/data_preparation.py), and [`target_construction.py`](../src/launch_advisor/target_construction.py), plus the two raw CSV files.
4. **Methods:** Checked row and column counts, duplicate AppIDs and AppID/month combinations, date parsing, non-finite and negative player values, and missingness. The old target workflow matches records using AppID. Later, the monthly panel uses a left join so a missing metadata match does not erase a valid monthly pair.
5. **Why:** Invalid or duplicate keys can make a target ambiguous; a missing month is not equivalent to a zero-player observation. Reporting missingness instead of imputing it avoids inventing evidence.
6. **What we discovered:** The original games table had one unnamed row, 8,139 names containing "Playtest", and no duplicate AppIDs. Its `Movies` column was entirely empty. A 2026-03-03 timestamp found in the `Header image` URL was treated in early notes only as a rough lower-bound proxy for collection timing, not as a verified snapshot date. Dataset 2 had 6,729 AppIDs; 6,372 matched Dataset 1 and 357 did not. The original monthly file contained 1,235 genuine zero `avg_players` observations and no invalid AppIDs, invalid month labels, duplicate keys, negative averages, or non-finite averages in the recorded validation summary.
7. **Decisions:** Keep legitimate prices and extreme values. Do not automatically fill missing fields. Preserve raw files. For the original cold-start released-game population, exclude the unnamed game and Playtest records. Do not apply a snapshot date or automatic future-release cutoff based on the Header image URL. The monthly forecasting builder does not apply those launch-population filters and retains Dataset 2 monthly histories.
8. **Outputs:** The cold-start workflow wrote `eligible_target_games.csv`, `target_validation_summary.csv`, and `target_validation_issues.csv` under `data/processed/`. The issue file is empty for that target build; the validation summary records 5,482 eligible launch-target rows.
9. **Limitations:** Some cleaning rules in the early Phase 1 findings were proposals rather than executed transformations. The project did not overwrite `games.csv` with a "cleaned" replacement. The image URL timestamp is not a capture timestamp and cannot establish historical availability. A left join can preserve observations but cannot provide missing metadata.

### Stage 3 - Cold-start target revisions and feature-availability decision

1. **Objective:** Refine the original launch problem and determine whether historical training inputs could match a future developer form.
2. **What we did:** The six first-year outcomes were followed by a narrower cold-start target: `target_avg_ccu`, Dataset 2 `avg_players` in the first complete calendar month after the official listed release month. The target uses `target_month = release month + 1 calendar month`. A separate feature-availability review compared possible pre-launch form fields with the historical data actually available.
3. **Datasets and files:** [`target_construction.py`](../src/launch_advisor/target_construction.py), the cold-start outputs listed above, [`feature_availability_audit.md`](./feature_availability_audit.md), and [`next_feature_strategy.md`](./next_feature_strategy.md).
4. **Methods:** The target constructor validates AppIDs, release dates, target-month uniqueness, and nonnegative finite target values. It looks up the exact target month; it does not interpolate a missing month or select one of several duplicate observations.
5. **Why:** The later project instructions explicitly changed the cold-start outcome to one next-month target. The available decision records do not document an additional reason for replacing the six first-year outcomes. The feature audit separately tested whether the metadata available for training represented information available at the developer's prediction time.
6. **What we discovered:** The cold-start target table contains 5,482 games, including 13 genuine zero targets and 5,469 positive targets, with no reported validation issues. Dataset 1 was one present-day snapshot with no per-game metadata capture time. Current price, genres, categories, platform support, languages, and credits therefore could not be verified as launch-time values.
7. **Decisions:** No cold-start feature set was approved. AppID is an identifier, game name is display-only, and outcomes such as Peak CCU, owners, reviews, recommendations, playtime, ratings, and tags are not prediction inputs. The recommended cold-start blocker is timestamped historical pre-launch values aligned to a defined prediction-time cutoff.
8. **Outputs:** The cold-start target and its validation files remain in `data/processed/`; the feature decision is recorded in `next_feature_strategy.md`.
9. **Limitations:** The cold-start target is not the current monthly target. The lack of launch-time features was not resolved by encoding, imputing, or substituting present-day metadata. No model was trained on the cold-start data.

#### Earlier first-year population audit (historical, not the current dataset)

The earlier first-year target work reported 4,279 complete cases. It separately flagged 172 games with one interior missing month, did not extrapolate 22 games missing month 12, and excluded 700 games with multiple missing months from the initial target population. The audit also reported 3,110 games using the listed release-month anchor, 2,063 using a first-observation proxy, and 1,199 with a first monthly record after the listed release. These are results from the earlier cold-start analysis, not counts in the current 590,531-row monthly panel. The subsequent cold-start output used the separate 5,482-game, first-complete-month target definition.

The feature records also contain a historical disagreement about tags: Phase 1 identified user-generated tags as a post-launch leakage risk, while a later planning note considered treating tags as launch-time information for simplicity. The subsequent feature-availability audit and current feature strategy mark tags as forbidden. For the current work, tags are not used; the earlier disagreement is recorded rather than hidden.

### Stage 4 - Change to rolling monthly forecasting

1. **Objective:** Use observed history to predict the next month for games that already have monthly observations.
2. **What we did:** Reframed the project from "predict a game's launch outcome before it has player history" to "predict the next calendar month's average CCU using information through the input month."
3. **Datasets and files:** Dataset 2 became the main source of both historical inputs and targets. Dataset 1 remains supplementary metadata. Dataset 3 remains deferred. The new implementation is [`monthly_forecasting_data.py`](../src/launch_advisor/monthly_forecasting_data.py).
4. **Methods:** Treat each game-month as a separate forecasting example. Use the current and earlier Dataset 2 observations for input features, and the exact following month's `avg_players` for the target.
5. **Why:** The cold-start audit found no defensible point-in-time launch metadata matrix. Dataset 2 does contain the historical player observations needed for a different, explicitly history-based forecasting task.
6. **What we discovered:** This problem can use past CCU history without pretending that current metadata was known before launch. It answers a different question from the original cold-start advisor.
7. **Decisions:** The current objective is monthly next-calendar-month average CCU forecasting. The older restriction that Dataset 2 must not be used as a predictor applied to the cold-start task and does not prohibit past-only Dataset 2 features in this new task. Likewise, the current Dataset 1 `Peak CCU` remains forbidden, while a maximum calculated from Dataset 2 peak observations only through month `t` is a historical feature.
8. **Outputs:** The monthly forecasting workflow is separate from the cold-start target workflow and writes its own dataset, validation summary, and issue list.
9. **Limitations:** A history-based monthly forecast does not predict a brand-new game's launch activity. Games without enough history have missing lag/rolling features, and observations from the same game are repeated rather than independent.

### Stage 5 - Monthly dataset construction and feature engineering

1. **Objective:** Construct one row for every valid input month with an observed immediately following month's average CCU.
2. **What we did:** Reused the corrected Dataset 1 loader and the Dataset 2 monthly loader. Parsed month labels as calendar periods, validated IDs and CCU values, sorted by AppID/month, built exact-next-month pairs, then left-joined Dataset 1 metadata.
3. **Datasets and files:** [`monthly_forecasting_data.py`](../src/launch_advisor/monthly_forecasting_data.py), [`monthly_forecasting_dataset.csv`](../data/processed/monthly_forecasting_dataset.csv), [`monthly_forecasting_validation_summary.csv`](../data/processed/monthly_forecasting_validation_summary.csv), [`monthly_forecasting_validation_issues.csv`](../data/processed/monthly_forecasting_validation_issues.csv), and [`test_monthly_forecasting_data.py`](../tests/test_monthly_forecasting_data.py).
4. **Methods:** For each valid game-month `t`, join only to the same AppID at `t+1`. Calculate the input-month average, one-month lag, absolute and percentage change, two- and three-month means, three-month trend, and historical maximum peak using observations no later than `t`. Rolling features require consecutive observations. Percentage change is missing when the previous average is zero. Release year, age from the listed release month, and month-of-year sine/cosine values are also recorded. Metadata columns are retained for later experiments, not made into a final feature matrix.
5. **Why:** Exact month alignment prevents accidentally forecasting across gaps. Past-only features preserve the information cutoff and prevent future observations from leaking into input values. The left join preserves valid Dataset 2 pairs even when Dataset 1 lacks the AppID.
6. **What we discovered:** The saved output has 590,531 rows and 33 columns. It represents 6,649 AppIDs with at least one valid pair. There are 557,675 pairs with metadata and 32,856 without. Source-level monthly counts show 6,729 AppIDs, of which 6,372 match Dataset 1 and 357 do not.
7. **Decisions:** Keep genuine zeros and valid extreme values. Do not interpolate, treat absent months as zero, or skip a missing next month. Ambiguous duplicate AppID/month rows are reported and excluded from pairing. Invalid IDs, month labels, and negative or non-finite average values are reported rather than silently used. Missing or invalid peak values are also reported, but do not discard an otherwise valid average-CCU pair. Unmatched metadata does not remove a valid pair.
8. **Outputs:** Three separate monthly-forecasting CSV files were produced. The builder's focused test file covers exact pairing, year boundaries, gaps, zero targets, invalid and duplicate records, historical feature cutoffs, release age, metadata joins, and unmatched metadata. The recorded Stage 1 run passed 17 focused tests and 46 tests overall.
9. **Limitations:** Metadata values are still current snapshots. The dataset intentionally includes incomplete histories and feature missingness. No encoding, imputation, feature selection, or model training has been performed.

#### Fields and feature meanings

The dataset has 33 columns. `AppID`, `Name`, `input_month`, and `target_month` identify the example or its time interval; `target_avg_players` is the outcome. The remaining fields are historical features, release/date diagnostics, or candidate metadata.

| Field | Meaning and rule |
|---|---|
| `input_avg_players` | Dataset 2 average CCU in input month `t`. |
| `lag_1_avg_players` | Average CCU in the immediately previous calendar month; missing if that month is absent. |
| `change_1m` | Input-month average minus the previous-month average. |
| `pct_change_1m` | Relative change from the previous month; missing if the prior average is zero or unavailable. |
| `mean_avg_players_2m` | Mean of `t` and `t-1`, only when they are consecutive. |
| `mean_avg_players_3m` | Mean of `t`, `t-1`, and `t-2`, only when all three months are consecutive. |
| `trend_avg_players_3m` | Three-month linear slope; with three equally spaced monthly values, `(value at t - value at t-2) / 2`. |
| `historical_max_peak_players` | Maximum Dataset 2 monthly peak observed through `t`. This is not Dataset 1's current `Peak CCU` snapshot. |
| `game_age_months` | Currently derived from the listed release month and known to be unreliable for some rows; the approved effective-month rule is not applied yet. |
| `release_year` | Year parsed from Dataset 1's listed release date. |
| `input_month_sin`, `input_month_cos` | Sine/cosine calendar encodings that place December and January near each other in the seasonal cycle. |
| Metadata fields | Listed release date, genres, categories, price, platform flags, required age, languages, developers/publishers and counts. Kept for analysis, but not approved automatically as historical model features. |
| `input_before_release_month` | Diagnostic flag comparing input month with Dataset 1's listed month; it does not remove a row. |
| `metadata_match` | Indicates whether Dataset 1 metadata matched the AppID. |

#### Missing months, invalid values, and zeroes

The source validation recorded 15,005 valid input observations whose immediate next calendar month is missing even though a later observation exists. It also recorded 6,729 final per-game observations with no later observation. These are coverage/right-censoring situations: they cannot supply a next-month target. The builder created no target by jumping over a missing month.

The final paired dataset has 686 genuine zero targets (0.1162%). In the source monthly data, 1,235 `avg_players` values are zero. Zero is a measured value and remains distinct from missing data. At dataset-build time, no duplicate monthly keys, invalid IDs/months, or missing/invalid average values were found in the complete source validation. The tests also exercise those error cases on small examples.

### Stage 6 - Effective release month policy

1. **Objective:** Define game age consistently when player observations precede or exist without Dataset 1's listed release date.
2. **What we did:** Audited the approved rule in memory without modifying the saved dataset: if the first Dataset 2 observation is earlier than the listed release month, use that first observed month; otherwise use the listed release month; if the listed date is missing, use the first observed month.
3. **Datasets and files:** The rule is documented in [`monthly_forecasting_eda.ipynb`](./monthly_forecasting_eda.ipynb) and [`monthly_forecasting_eda.md`](./monthly_forecasting_eda.md). The audit read Dataset 2 and the current paired metadata in memory only.
4. **Methods:** Compared the first observed month and listed release month at calendar-month precision, kept the original listed date, and recalculated age from the input month rather than the target month.
5. **Why:** The operational rule accommodates observed players before the current listed release month and games with no listed release date, without asserting an official launch date.
6. **What we discovered:** Among 6,649 paired games, 4,245 use the listed month, 2,052 use an earlier first-observed month, and 352 use the first observation because the listed date is missing. The proposed age differs on 212,760 paired rows; none of those recalculated ages is negative.
7. **Decisions:** The effective-month rule is confirmed. Preserve Dataset 1's original `Release date`; do not overwrite it. First observed month is an operational availability proxy, not a confirmed official launch date.
8. **Outputs:** The numbers and implementation implications are recorded in the EDA report and notebook. No processed CSV or builder code was changed by this audit.
9. **Limitations:** The current builder still calculates `game_age_months` from the listed date. Missing listed dates yield implausibly large non-missing ages (for example 24,164 months for AppID 2290 at input month 2012-07), and inputs before listed dates produce negative ages. Correcting this requires an approved implementation and dataset rebuild.

### Stage 7 - EDA and metadata availability review

1. **Objective:** Independently describe the saved monthly dataset, target, historical input features, and Dataset 1 metadata without training a model.
2. **What we did:** Audited data types, missingness, zeros, negative values, categories, duplicate keys, month alignment, distributions, target extremes, feature correlations, metadata coverage, and the conceptual effective-month rule.
3. **Datasets and files:** The notebook is [`monthly_forecasting_eda.ipynb`](./monthly_forecasting_eda.ipynb); the written results are in [`monthly_forecasting_eda.md`](./monthly_forecasting_eda.md). The saved validation summary was used for comparison.
4. **Methods:** Read the large CSV in chunks for row-level checks; reported target quantiles and skewness; examined `log1p` as a diagnostic only; used Pearson and Spearman correlations; summarized metadata once per AppID so games with more months did not receive extra weight. Plots are saved under `monthly_forecasting_eda_figures/`.
5. **Why:** Distribution summaries reveal scale and missingness; correlations identify descriptive relationships and redundancy; metadata coverage and timing checks prevent a current snapshot from being mistaken for historical input data.
6. **What we discovered:** The target mean is 606.77, median 11.4, standard deviation 11,407.76, maximum 1,584,886.77, and raw skewness 66.6745. `log1p` diagnostic skewness is 0.9281. The three-month mean, two-month mean, and current average have Spearman correlations with the target near 0.978, 0.978, and 0.977; the two- and three-month means correlate 0.997 with one another. The dataset audit found zero duplicate keys, ordering errors, target alignment errors, and infinite values.
7. **Decisions:** Keep genuine zeroes and valid extremes. Do not interpret descriptive correlation as causation or as proof of feature availability. Present-day metadata remains historically uncertain and is not automatically approved for training. No final feature matrix has been selected.
8. **Outputs:** The notebook contains the quality audit, target and feature analyses, metadata table, effective-month audit, explanations, and saved plots. The Markdown report records measured values, interpretations, and limitations.
9. **Limitations:** Monthly rows repeat the same games. Row-level correlations are not independent game-level evidence and do not establish future generalization. Metadata timing is unknown. This stage did not conduct feature selection or model evaluation.

### Stage 8 - Current status and remaining work

1. **Objective:** Keep the next step methodologically valid and understandable for presentation.
2. **What we did:** Consolidated the existing pipeline, decisions, validation results, EDA findings, and open issues into this workflow document and the chronological decision log.
3. **Datasets and files:** The monthly CSV outputs, builder, tests, EDA notebook, and EDA report named above.
4. **Methods:** Separate confirmed decisions and measured results from recommendations that still need approval.
5. **Why:** The presentation should explain not only what was done, but also what is not yet safe to claim.
6. **What we discovered:** A validated next-month target dataset exists, but age needs correction and the project has not yet trained or evaluated a model.
7. **Decisions:** Do not train a model as part of this documentation stage. Keep the approved target definition and raw datasets unchanged.
8. **Outputs:** This document and [`PROJECT_DECISION_LOG.md`](./PROJECT_DECISION_LOG.md).
9. **Limitations and remaining work:** Approve and implement effective-month age fields, rebuild and revalidate the monthly data, choose a leakage-safe time-aware evaluation design, determine missing-feature handling and an initial model feature set, compare an original-scale target with an explicitly justified `log1p` experiment if desired, then train and evaluate. These are recommendations, not completed or approved modeling decisions.

## How to Explain This Project to the Professor

### Short explanation

This project predicts a Steam game's average concurrent players for the next calendar month. It does not predict unique people, total sales, or a brand-new game's launch success. For each example, we know the game's monthly activity through an input month `t`, and the target is its average CCU in exactly month `t+1`.

We started with a cold-start launch advisor, but the available metadata was a current snapshot rather than historical information saved at launch. We could not prove that the historical training values matched information a developer would know before launch. Instead of pretending those fields were safe, the project changed to a monthly forecasting problem where past CCU observations can be used as inputs.

### What each dataset contributes

- **Dataset 1 (`games.csv`):** supplementary game metadata, such as listed release date, genres, platforms, price, languages, developers, and publishers. It is not a dated history of what the store page looked like at every past month.
- **Dataset 2 (`steam_monthly_players.csv`):** monthly average and peak concurrent-player observations. For this project it provides both the past-only history used for inputs and the `avg_players` target for the exact following month.
- **Dataset 3 (cleaned patch notes):** deferred and kept separate. It is not used as a prediction feature.

### How one example is made

For a game with observations in January and February, January can be an input month and February can be its target month. We do not pair January directly with March if February is absent. The January features use only the January observation and any earlier consecutive monthly observations. Dataset 1 is left-joined by AppID; if no metadata row exists, the monthly example remains.

The target is `target_avg_players`: the average CCU from exactly month `t+1`. A zero target means the data recorded zero average CCU; a missing month means there is no observation. They are not interchangeable.

### Why historical CCU features are used

In the current monthly task, recent observed averages, changes, rolling means, trends, and historical peak-through-`t` summarize recent activity. They are useful candidates because they describe the game's observed history before the target month. Features that require previous observations are left missing when there is a gap; future observations are not used to fill them.

This is different from the first launch-time task. Dataset 2 history is allowed in the monthly task because the game has already been observed. It would not be available for a true cold-start launch prediction.

### What EDA showed

The dataset has 590,531 exact consecutive-month pairs. It has no duplicate AppID/input-month keys or target-month alignment errors. There are 686 zero targets. Target CCU is highly right-skewed: the median is 11.4 but the maximum is about 1.585 million. A small number of extremely popular games therefore pull the mean far above the median. `log1p` makes the distribution look less skewed in a diagnostic comparison, but no target transformation has been approved or applied.

Recent average-CCU features have strong correlations with the next-month target, and several are almost duplicates of one another. That is a reason to compare them carefully later, not proof that any one feature causes player activity or will work on future games and months.

### Why metadata needs caution

Dataset 1 contains present-day values. A game's current price, language list, platform support, genres, or credits may differ from what was recorded at an earlier input month. Using current metadata for a historical row could give training information that would not have been available at prediction time. The audit therefore treats metadata as uncertain until a consistent availability policy or point-in-time records are established.

The effective release month is a confirmed operational rule for game age, but the saved dataset has not yet been rebuilt to apply it. The listed release date must remain preserved; first observed month is not proof of an official launch date.

### What remains before training and evaluation

First, implement and validate the approved effective-month age rule and fix the missing-listed-date age defect. Then decide which candidate features to include and how to handle their missing values without inventing information. Define a time-aware evaluation split that respects the repeated monthly history, choose metrics, and establish a simple baseline. Only after these steps should model training begin. No model has been trained yet.

## Glossary

| Term | Plain-English meaning |
|---|---|
| AppID | Steam's game identifier; used to join records, not as a prediction feature. |
| CCU | Concurrent users/players: the number of people playing at the same time. It is not the number of unique players over a month. |
| Input month `t` | The month through which information is available when making the forecast. |
| Target month `t+1` | The exact next calendar month whose average CCU is predicted. |
| Feature | An input value used to make a prediction. |
| Target / outcome | The value the model would learn to predict. Here it is next-month `avg_players`. |
| Cold-start prediction | Prediction for a game before useful game-specific activity history exists. |
| Monthly panel | Repeated monthly rows for the same games over time. |
| One-month-ahead forecast | A prediction for the immediately following calendar month, not an arbitrary later observation. |
| Consecutive observations | Records for adjacent calendar months. A gap breaks lag and rolling features that require adjacency. |
| Leakage | Using information from after the prediction cutoff or target period to create an input. |
| Left join | Keep every row from the main table and add matching information from another table when available. |
| Missing value | Information not present or not usable; it is not automatically zero. |
| Right-censored / terminal observation | A game's final observed month has no later month available to form a target. |
| Snapshot metadata | A set of values captured at one time, without a complete history of earlier values. |
| Effective release month | The project's operational age anchor: first observed month if earlier than the listed month, or if the listed date is missing; otherwise the listed month. |
| Provenance | A record of where a value came from and how it was derived. |
| Mean / median | The mean is the arithmetic average; the median is the middle value after sorting. |
| Standard deviation | A measure of how spread out values are around their mean. |
| Percentile / quartile | A cutoff below which a stated percentage of values falls; quartiles divide data into four parts. |
| Right-skewed | A distribution with many small values and a long tail of much larger values. |
| `log1p` / `expm1` | `log1p(x)` is `log(1+x)` and works when `x=0`; `expm1` reverses that transform. |
| IQR / Tukey fence | The interquartile range is Q3 minus Q1. A Tukey fence flags unusually distant values for review; it does not prove they are errors. |
| Pearson correlation | A measure of linear association between two numeric variables. |
| Spearman correlation | A measure of rank-based association; it can describe monotonic relationships that are not linear. |
| Correlation is not causation | Two values moving together does not prove one causes the other. |
| Cyclical encoding | Using sine and cosine so adjacent months, such as December and January, are represented as neighbors. |
| Imputation | Filling in a missing value. It requires a justified rule and must not use future information. |
| Time-aware evaluation | Testing on later time periods than the training period to better reflect forecasting use. |
