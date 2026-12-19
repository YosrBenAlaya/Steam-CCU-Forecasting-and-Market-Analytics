# Historical Feature Eligibility Decision

## Decision

**No feature is approved for model training** from this extraction. The reviewed archive sample contains 53 successfully retrieved pages from a small, non-random early portion of the collector run. Approved features: 0. Conditional fields below are candidates for further evidence review only, not permission to engineer features or train.

## Candidate decisions

| Candidate feature | Decision | Observed coverage | Evidence and restriction |
| --- | --- | --- | --- |
| Planned release date / release month | CONDITIONAL | 43/53 (81.1%) found in archived markup | Use only a value captured at the agreed pre-launch prediction time. Dataset 1's listed date and the archived displayed date sometimes differ; the approved target remains anchored to Dataset 1's listed release month. |
| Genres | CONDITIONAL | 44/53 (83.0%) found in archived markup | Consider only raw labels from records with verified pre-first-launch timing. Labels can change, and this non-random sample cannot establish population-wide availability. |
| Categories | CONDITIONAL | 48/53 (90.6%) found in archived markup | Consider only launch-time categories. Store features can be added later; current or post-launch categories must not be substituted. |
| Price | CONDITIONAL | 20/53 (37.7%) found in archived markup | Require a verified pre-launch base-game price and a defined market. Ambiguous purchase markup remains unknown and is not imputed. |
| Currency | REJECTED | 0/53 (0.0%) found in archived markup | No explicit currency code was found in the inspected pages. Currency cannot be inferred from `$`; price is not comparable across markets without an identified currency. |
| Developers | CONDITIONAL | 44/53 (83.0%) found in archived markup | Use only launch-era credits from clearly pre-first-launch records. Names are high-cardinality and may be edited. |
| Publishers | CONDITIONAL | 45/53 (84.9%) found in archived markup | Use only launch-era credits from clearly pre-first-launch records. Names may change and require consistent entity handling. |
| Windows support | CONDITIONAL | 19/53 (35.8%) found in archived markup | A present badge is evidence of support in that capture. A missing badge must stay unknown and must never be encoded as unsupported. |
| Mac support | CONDITIONAL | 7/53 (13.2%) found in archived markup | A present badge is evidence of support in that capture. A missing badge must stay unknown and must never be encoded as unsupported. |
| Linux support | CONDITIONAL | 6/53 (11.3%) found in archived markup | A present badge is evidence of support in that capture. A missing badge must stay unknown and must never be encoded as unsupported. |
| Supported languages | CONDITIONAL | 51/53 (96.2%) found in archived markup | Require a verified pre-launch list and stable interpretation of interface, subtitle, and audio support. |
| Full-audio languages | CONDITIONAL | 44/53 (83.0%) found in archived markup | Keep separate from general supported languages and use only a verified launch-time list. |
| Early Access status | REJECTED | 27/53 (50.9%) found in archived markup | The archived status may describe an already-launched Early Access game, not a pre-launch plan. The sample contains no extractable Early Access release dates with which to establish that boundary. |
| Early Access release date | REJECTED | 0/53 (0.0%) found in archived markup | No explicit Early Access release date was recovered from the inspected pages, so it cannot establish a first-launch date in this sample. |
| Game name | DISPLAY-ONLY | 52/53 (98.1%) found in archived markup | Useful for identifying a game or explaining similar-game examples, but never a model input. |

## Evidence required before approval

1. Define one prediction-time cutoff for the future developer form.
2. Use archived values only from records independently established as pre-first-launch at that cutoff.
3. Obtain adequate, representative launch-time coverage; do not generalize these extraction rates to the 5,482-game population.
4. Preserve unknown separately from explicitly absent. Missing OS badges remain unknown.
5. Require explicit currency and a consistent price market. Do not infer a currency from symbols.
6. Keep AppID as a join key, `target_avg_ccu` as the outcome, and `target_month` as target-construction metadata. None is a predictor.

## Forbidden information

Peak CCU, estimated owners, reviews and review counts, recommendations, playtime, Metacritic/user scores, tags, post-launch player activity, and post-launch patch notes remain forbidden. Dataset 2 is not a predictor source. This decision does not change the approved target definition.

No current Dataset 1 metadata was used to fill archive gaps. No feature engineering, encoding, imputation, model training, patch-note analysis, or network retrieval was performed.
