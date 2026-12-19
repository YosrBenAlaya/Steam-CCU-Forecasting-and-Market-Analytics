# Next Feature Strategy

## Decision

**No defensible model-input feature set can currently be built from the approved local data. Do not train a model yet.** Dataset 1 is a single present-day metadata snapshot, not per-game information recorded at a consistent point before launch. The existing EDA and availability audit explicitly leave its potentially useful fields unapproved.

The target remains unchanged: `target_avg_ccu` is Dataset 2 `avg_players` for the first complete calendar month after the official Dataset 1 release month. The saved target validation summary records 5,482 eligible games, 13 genuine zero targets, 5,469 positive targets, and no duplicate eligible AppIDs or validation issues. `target_month` is target-construction metadata, not an input.

## Proposed developer inputs and historical alignment

These are plausible fields for a future pre-launch form, **not approved training features**. “Current coverage” describes Dataset 1 in the eligible population and says nothing about when its values became available.

| Possible pre-launch input | Existing Dataset 1 counterpart and current coverage | Reliability and alignment decision |
|---|---|---|
| Planned release date/month | `Release date`; no missing values. | **Postpone.** Dataset 1 has the currently listed date, not a timestamped plan from the prediction cutoff. Dates can change. A developer’s planned month cannot be aligned to historical training rows without dated plans and a rule for revisions relative to the fixed target anchor. |
| Planned launch price, currency, and market | `Price`; no missing values. The EDA describes it as current listed price, with median $2.99 and maximum $269.99. | **Postpone.** Current price is not verified launch price; prices vary by time and market. Historical launch offers with matching currency/market semantics are absent. |
| Intended genres | `Genres`; 5 missing of 5,482 (0.09%). | **Postpone.** High current coverage does not establish launch-time labels. Genres can change; no timestamped launch-era counterpart exists. |
| Intended store categories | `Categories`; 51 missing (0.93%). | **Postpone.** Categories and store features may be added later. Current labels are not a verified pre-launch list. |
| Planned Windows, Mac, and Linux support | `Windows`, `Mac`, `Linux`; no missing values in the current snapshot. | **Postpone.** Platform support can be added after launch. Current booleans do not establish what a developer planned at the prediction cutoff. |
| Planned developer and publisher credits | `Developers`: 18 missing (0.33%); `Publishers`: 42 missing (0.77%). | **Postpone.** Current credits may differ from launch credits. High coverage is not evidence of point-in-time availability or matching entity definitions. |
| Planned language support | `Supported languages`: no missing values. `Full audio languages`: 2,410 explicit empty lists. | **Postpone.** Language support may expand after launch. Keep interface/subtitle support distinct from full audio; an empty list is not a missing value, but current lists are not launch-time evidence. |
| Assigned age rating, if known | `Required age`; 5,173 of 5,482 values are zero (94.36%). | **Postpone.** The current data has no availability timestamp, and zero must not be reinterpreted as “not assigned” without evidence. A future form would need a separate “not assigned yet” state. |
| Planned achievements or DLC | `Achievements` and `DLC count` are current counts. | **Omit from the initial form.** Counts may change or accumulate after launch, and Dataset 1 does not preserve planned launch counts. |
| Description, notes, links, screenshots, and other store metadata | Current snapshot fields; for example, `Notes` is missing for 90.53% of eligible games and `Movies` for 100%. | **Omit from the initial form.** Values are mutable, some are sparse, and no aligned pre-launch historical values are available. |
| Game name | `Name`; one missing value in the eligible population. | **Display-only.** Use for identification or explanations, never as a model input. |

No current-snapshot field becomes acceptable merely because it has low missingness or a relationship with the target. In particular, the observed EDA associations do not demonstrate pre-launch availability.

## Fields excluded from inputs

Keep `AppID` as a join key only; `target_avg_ccu` as the outcome; and `target_month` as target-construction metadata. Do not use Dataset 2 monthly activity as predictors. Continue to forbid Peak CCU, estimated owners, reviews and review counts, recommendations, playtime, Metacritic or user scores, tags, discounts, post-launch player activity, and patch notes. No Wayback-derived records were used for this strategy; they are documented research only and are not approved for training.

## Minimum viable feature set

**None is justified from the existing local datasets.** The form concepts above could be collected from a developer before launch, but their historical training counterparts are not available at the same prediction time. Using today’s Dataset 1 values would create a training/prediction mismatch.

## Exact blocker before model training

The project lacks **per-game, timestamped pre-launch feature values for the historical training population, recorded at a defined prediction-time cutoff and aligned to the future developer form**. Until that evidence exists, there is no defensible training matrix. Do not train, encode, impute, or substitute current metadata to work around this blocker.

This decision uses the existing [data loader](../src/launch_advisor/data_preparation.py), [target constructor](../src/launch_advisor/target_construction.py), [target validation summary](../data/processed/target_validation_summary.csv), [EDA report](./eda/steam_game_launch_eda.md), [field-quality table](./eda/tables/metadata_field_quality.csv), [availability register](./eda/tables/feature_availability_register.csv), and [feature availability audit](./feature_availability_audit.md). No raw data, Wayback cache, external source, or patch-note directory was accessed.
