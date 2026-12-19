# Steam Game CCU Forecaster: Decision Log

This log separates confirmed project decisions from proposed next steps. "Options" lists only alternatives documented in the project records or instructions; an empty history is not filled in with invented debate.

## Confirmed decisions

### 1. Use the original Dataset 1 file and preserve raw sources

- **Issue:** Which game-metadata source should be used, and should it be cleaned in place?
- **Documented options:** The Phase 1 findings compared the original 125,855-row Kaggle `games.csv` with a newer 126,523-row file.
- **Decision/status:** **CONFIRMED.** Use the original `games.csv`; keep raw files unchanged. Correct the malformed `DiscountDLC count` header in memory.
- **Reason:** The original file matches the course data and was explicitly selected; changing raw input would reduce reproducibility.
- **Impact:** `load_games` splits the header while loading. Processed data and reports are written separately.

### 2. Keep the early release-population rules separate from the monthly panel

- **Issue:** How should the original cold-start population treat an unnamed game, Playtest records, and suspected future releases?
- **Documented options:** Phase 1 proposed excluding the unnamed game and Playtest records and proposed a 2026-03-03 snapshot cutoff based on a Header image URL timestamp. Later project instructions explicitly rejected a snapshot date or automatic future-release cutoff.
- **Decision/status:** **CONFIRMED.** Preserve the unnamed raw row but exclude it and Playtest records from the initial released-game modelling population. Do not apply a snapshot date or automatic future-release cutoff. These launch-population rules are not filters in the monthly forecasting builder.
- **Reason:** The image URL value is only a rough lower-bound proxy, not a capture timestamp; the monthly forecasting task uses all valid Dataset 2 histories.
- **Impact:** Raw Dataset 1 remains unchanged. The monthly panel does not drop rows based on the old launch population rules.

### 3. Keep the datasets' roles separate

- **Issue:** Which datasets contribute to the current monthly forecast?
- **Documented options:** Dataset 1 metadata, Dataset 2 monthly player observations, and Dataset 3 cleaned patch notes were identified.
- **Decision/status:** **CONFIRMED.** Dataset 2 is the main source of monthly observations and targets. Dataset 1 is supplementary metadata. Dataset 3 is deferred and is not a prediction input.
- **Reason:** Dataset 2 contains the time series required by the current target. Patch notes are post-launch information and outside the current prediction pipeline.
- **Impact:** The monthly builder joins Dataset 1 where possible but does not load patch-note files. Wayback-extracted records remain research documentation only and are not approved for training.

### 4. Preserve the first cold-start target definition as historical project context

- **Issue:** What was the original launch-time prediction outcome?
- **Documented options:** Six first-year outcomes were initially defined: average and highest monthly peak for months 1-12, 1-6, and 7-12.
- **Decision/status:** **CONFIRMED AS THE ORIGINAL DEFINITION, NOT THE CURRENT TARGET.** The current target supersedes it.
- **Reason:** The project began as a cold-start launch advisor with multiple first-year outcome summaries.
- **Impact:** The six outcomes must not be confused with the later cold-start target or the current monthly target.

### 5. Use the official listed release month for the cold-start target

- **Issue:** How should the original cold-start target be anchored?
- **Documented options:** The initial materials discussed multiple first-year windows; a later project definition used one target month after the official listed release month.
- **Decision/status:** **CONFIRMED FOR THE COLD-START TARGET.** The saved target is Dataset 2 `avg_players` for the first complete calendar month after Dataset 1's listed release month.
- **Reason:** This was the explicit target construction definition for the cold-start table.
- **Impact:** `eligible_target_games.csv` contains 5,482 unique games, including 13 zero targets. This target is not the current monthly forecasting target.

### 6. Do not approve current Dataset 1 fields as cold-start training features

- **Issue:** Can the present-day metadata snapshot stand in for information available before historical launches?
- **Documented options:** Use current metadata or require timestamped pre-launch historical counterparts aligned to the future developer form.
- **Decision/status:** **CONFIRMED.** No cold-start feature set is approved from the available local evidence.
- **Reason:** Dataset 1 is one present-day snapshot and does not provide per-game historical values at a defined pre-launch cutoff.
- **Impact:** The cold-start feature strategy reports an empty minimum viable feature set and identifies timestamped pre-launch historical values as its blocker.
- **Related documented disagreement:** Phase 1 identified tags as user-generated and potentially post-launch; later planning considered treating them as launch-time information for simplicity. The subsequent feature-availability audit and current feature strategy mark tags as forbidden. The current workflow does not use them, and the earlier disagreement is retained in the project narrative.

### 7. Change the project to monthly next-calendar-month forecasting

- **Issue:** What prediction problem should the project pursue after the cold-start feature audit?
- **Documented options:** Continue cold-start prediction without defensible historical input features, or predict using the observed monthly history.
- **Decision/status:** **CONFIRMED.** The current task is to predict average CCU for month `t+1` using information available through input month `t`.
- **Reason:** The project explicitly selected the monthly forecasting objective. Dataset 2 provides historical observations suitable for past-only inputs.
- **Impact:** The training-example grain changes from one game at launch to one game-month pair. This objective does not predict the launch performance of a game with no observed history.

### 8. Define the monthly target as exactly the next calendar month

- **Issue:** Should a target be taken from the next observed month or from the exact calendar month after input?
- **Documented options:** The builder explicitly handles missing next-month observations rather than skipping to a later observation.
- **Decision/status:** **CONFIRMED.** `target_avg_players` is Dataset 2 `avg_players` for exactly the next calendar month, `t+1`.
- **Reason:** Skipping an absent month would turn a one-month-ahead forecast into a variable-horizon forecast.
- **Impact:** Missing next-month observations do not produce training rows; target months are not interpolated.

### 9. Use only past and input-month information for features

- **Issue:** Can future observations be used to calculate historical inputs?
- **Documented options:** Use data through `t`, or use later observations in feature calculations.
- **Decision/status:** **CONFIRMED.** Input features use information available through month `t`; target-month and later outcomes are excluded from feature calculations.
- **Reason:** Using future values would leak information not available at forecast time.
- **Impact:** Lags, changes, rolling means, trends, and historical peak calculations are bounded to the input month or earlier. Dataset 2 is permitted as an input source in this monthly task; the older cold-start restriction on monthly activity was specific to the launch-time problem.

### 10. Keep zero outcomes and valid extreme values

- **Issue:** Should zero or unusually large CCU values be removed or changed?
- **Documented options:** Retain measured values or filter/cap them as outliers.
- **Decision/status:** **CONFIRMED.** Retain genuine zeros and legitimate extreme values.
- **Reason:** Zero is a valid observation, and large values can be real game activity rather than errors.
- **Impact:** The monthly target contains 686 zero values. EDA outlier fences are inspection aids only; they do not remove or cap rows.

### 11. Do not turn missing observations into zeros or bridge month gaps

- **Issue:** How should missing months and absent targets be handled?
- **Documented options:** Interpolate, treat as zero, skip to a later observation, or leave the target absent.
- **Decision/status:** **CONFIRMED.** Do not interpolate, treat an absent month as zero, or skip over a missing target month.
- **Reason:** Missing data and observed zero CCU have different meanings; a later month is not the exact next-month target.
- **Impact:** Lag and rolling features that require consecutive observations remain missing across gaps. The builder reports internal gaps and terminal observations.

### 12. Report invalid and duplicate records; do not silently select ambiguous data

- **Issue:** How should invalid IDs/months/values and duplicate game-month keys be treated?
- **Documented options:** Use one row arbitrarily or report and exclude ambiguous/invalid keys from pairing.
- **Decision/status:** **CONFIRMED.** Validate finite integer AppIDs, valid month labels, and finite nonnegative CCU values. Report invalid rows. Exclude ambiguous duplicate AppID/month observations from pairing.
- **Reason:** A duplicate key does not identify a unique monthly observation.
- **Impact:** Validation issues explain exclusions; the current full monthly source had no duplicate keys or invalid target values, while focused tests cover these cases.

### 13. Preserve valid monthly pairs when metadata is unmatched

- **Issue:** Should a missing Dataset 1 match remove a Dataset 2 game-month pair?
- **Documented options:** Require metadata to match or retain the monthly pair with metadata missing.
- **Decision/status:** **CONFIRMED.** Left-join Dataset 1 by AppID; do not drop a valid pair when metadata is unavailable.
- **Reason:** Dataset 2 is the main source for the monthly target and history.
- **Impact:** The output retains 32,856 pairs without metadata, marked by `metadata_match=False`.

### 14. Use the first-observation effective release-month rule

- **Issue:** How should game age be anchored when monthly observations predate or exist without a listed release date?
- **Documented options:** Use only the listed release month, or apply the operational first-observation rule.
- **Decision/status:** **CONFIRMED POLICY.** If the first Dataset 2 observation precedes the listed release month, use it; otherwise use the listed month. If the listed release date is missing, use the first observed month. Preserve the original listed release date.
- **Reason:** The rule reflects observed operational availability without claiming the first observation is a verified official launch date.
- **Impact:** An in-memory audit found that 212,760 paired rows would have a different age. The saved builder and CSV have not yet been updated to apply the policy.

### 15. Do not treat present-day metadata as historical ground truth

- **Issue:** Are current store fields automatically valid for each past input month?
- **Documented options:** Assume present-day fields were historically available, or require point-in-time evidence/explicit restrictions.
- **Decision/status:** **CONFIRMED.** Present-day metadata is not automatically approved as a historical model input.
- **Reason:** Prices, categories, language lists, platform support, genres, and credits may change over time; the snapshot has no per-row historical timestamp.
- **Impact:** Metadata is retained for study, but no final model feature matrix has been selected.

### 16. Defer Dataset 3 and keep Wayback research out of training

- **Issue:** Should patch notes or archived store-page records enter the current model inputs?
- **Documented options:** Add them as features or keep them as separate research.
- **Decision/status:** **CONFIRMED.** Dataset 3 is deferred. Wayback findings and extracted records are documentation/research only and are not approved model-training data.
- **Reason:** They contain post-launch or uncertain-time information and are outside the current monthly forecasting scope.
- **Impact:** The monthly builder and EDA do not access patch-note JSON or use Wayback-derived records.

### 17. Do not train a model yet

- **Issue:** Is the project ready for model training?
- **Documented options:** Train immediately or complete pending feature and evaluation work first.
- **Decision/status:** **CONFIRMED.** No model has been trained; this documentation task does not authorize training.
- **Reason:** The effective-month age rule is not applied, final model features and missing-value handling have not been selected, and evaluation design remains to be specified.
- **Impact:** Current results are dataset construction and EDA findings only, not predictive performance.

## Recommendations that are not yet approved implementation decisions

### A. Apply the effective-month rule and repair game age

- **Issue:** The saved age feature uses the listed release date even where the approved effective month differs, and missing listed dates currently yield implausibly large ages.
- **Options documented:** Rebuild after approval with an effective-month field and provenance, or continue to treat the current age feature as unreliable.
- **Recommendation/status:** **RECOMMENDED, IMPLEMENTATION NOT APPROVED.** Preserve listed date and release year, add first-observed/effective-month source fields, and compute age only from a valid effective month.
- **Reason:** The current EDA measured negative ages and very large values for missing release dates.
- **Impact if approved:** Requires a new dataset build and focused validation; no model inputs or target definition should otherwise change.

### B. Define a leakage-safe model evaluation plan

- **Issue:** The data contains repeated monthly observations for the same games.
- **Options documented:** No specific split design has been approved.
- **Recommendation/status:** **RECOMMENDED, NOT APPROVED.** Specify a chronological evaluation design that accounts for repeated games before training.
- **Reason:** A random row split could place different months from the same game in training and evaluation and would not reflect forecasting use.
- **Impact if approved:** Determines which observations are used to fit and evaluate a future model.

### C. Decide final features, missing-value handling, and target-scale comparison

- **Issue:** The monthly dataset contains candidate features and expected missingness, but no final feature matrix or model has been selected.
- **Options documented:** EDA identified possible redundancy among recent-average features and assessed `log1p` only as a diagnostic; no final choice is recorded.
- **Recommendation/status:** **RECOMMENDED, NOT APPROVED.** Make these decisions after age correction and before model training, using rules that do not use future information.
- **Reason:** EDA is descriptive; it does not prove a feature is useful or that a transformation improves future predictions.
- **Impact if approved:** Defines model inputs and how results will be compared, while preserving the original target values for interpretation and evaluation.
