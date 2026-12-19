# Steam Game Launch Advisor — Feature Availability Audit

**Stage:** 3 — Feature Availability Audit and Feature Design  
**Audit date:** 2026-12-05  
**Status:** Decision record only. No feature engineering or model training was done.

## Executive decision

The project has **no approved model input features yet**. Dataset 1 is one present-day metadata snapshot, not a collection of launch-time records. The project contains no reliable, timestamped historical metadata snapshots for the eligible games. Using its current metadata as if it were known before launch would create a training/prediction mismatch and could introduce post-launch information.

Some of the concepts in Dataset 1 could be useful if their historical values are recovered. A developer could also provide planned pre-launch values for several of those concepts. Neither fact establishes that the historical training data contains the same values at the same prediction time.

The smallest defensible feature set from the evidence currently available is therefore **empty**. Do not train a pre-launch model from current Dataset 1 metadata.

## Evidence reviewed

- The [Stage 2 EDA report](./eda/steam_game_launch_eda.md) and its [feature-availability register](./eda/tables/feature_availability_register.csv). The report identifies Dataset 1 as a current snapshot and says its pre-launch availability is unverified.
- The [eligible target table](../data/processed/eligible_target_games.csv). It has 5,482 rows and five columns: `AppID`, `Name`, `Release date`, `target_month`, and `target_avg_ccu`. It contains no launch-time feature snapshots.
- The existing [metadata loader](../src/launch_advisor/data_preparation.py) and [target constructor](../src/launch_advisor/target_construction.py). The loader reads the existing `games.csv`; the target constructor uses its official listed release date to select the following-month outcome. Neither module accepts or records a metadata snapshot timestamp.
- The [Phase 1 findings](../reference_material/phase1/reports/final_project/phase1_findings.md), [decision log](../reference_material/phase1/reports/final_project/decision_log.md), and the current [course study notes](../reference_material/academic_reference/course_materials/course_content.txt) and [midterm rubric](../reference_material/academic_reference/midterm_rubric.md).

The eligible sample's listed release dates run through 2025-08-14, according to the EDA report. Phase 1 used the newest `Header image` URL timestamp, 2026-03-03, as a **lower-bound proxy** for when the data was collected. That URL timestamp is not a capture timestamp and cannot establish historical values for any field. If the proxy is valid, the metadata snapshot postdates the releases in the eligible sample.

The Phase 1 register labeled some fields `SAFE` based on what a developer might know. The same document also warns that the file is a single snapshot and labels several fields `SNAPSHOT-RISK`. This audit treats the `SAFE` labels as hypotheses about the concepts, not evidence that the file contains pre-launch values. The earlier proposed snapshot cutoff and old target definitions are not adopted here.

The scoped project file review found no files named as historical, archived, or snapshot metadata in the processed-data, reports, or reference-material areas. No external search or dataset download was performed. No Dataset 3 patch-note JSON was opened or used.

**Scope note:** One recursive filename-listing operation inadvertently included filenames from `cleaned_patches`. No patch-note JSON contents were opened, parsed, or analyzed, and no further listing or access to that directory was performed.

## Decision classes

| Class | Meaning in this audit |
|---|---|
| **A — Approved for further implementation** | The same feature concept has defensible, pre-launch historical training values and can be provided at the same prediction time. |
| **B — Potentially useful, blocked** | The concept may help, but the available Dataset 1 values are current-snapshot values or historical availability is otherwise unverified. |
| **C — User-input or display-only** | A developer can supply a planned value for a future form, or the field is display-only. This does not approve it for training until historical counterparts are aligned. |
| **D — Forbidden or unavailable** | The field is post-launch information, leaks an outcome, or has no usable historical training values in this project. |

### A — Approved for further implementation

**None.** No potentially useful Dataset 1 metadata field has verified pre-launch training values.

### B — Potentially useful, but blocked by missing historical evidence

These are current Dataset 1 fields that may represent useful pre-launch concepts. Their present values are not approved as model inputs.

| Dataset 1 field(s) | What the field represents | Pre-launch supplyability and current evidence | Alignment risk / evidence needed |
|---|---|---|---|
| `Release date` | Listed release date; its calendar month can be derived. | A developer can provide a planned date. Dataset 1 contains a listed date but no timestamped earlier planned-date value. | Planned dates can change and may differ from the date now listed. Obtain a dated value from the agreed prediction time for each training game, and define how revisions relate to the target's official listed release month. |
| `Price` | Current listed price. | A developer may know a planned launch price. Dataset 1's price is a current snapshot, not a verified launch price. | Price can change by time, region, currency, and sale. Obtain the intended launch price and market/currency as known at prediction time. |
| `Genres` | Current genre labels. | Developers can describe intended launch genres. Current labels may have changed; the Phase 1 findings specifically warn that some labels describe current status. | Obtain the launch-era genre list with a timestamp and stable label definitions. |
| `Categories` | Current Steam store categories and features. | A developer may know intended launch categories, but some categories can be added later. | Obtain the exact launch-time categories. Do not treat later store features as pre-launch facts. |
| `Developers`, `Publishers` | Current credited entities. | These entities can usually be named before launch, but Dataset 1 is not an archived launch credit list. | Obtain launch-era credits. Names are high-cardinality and may change; derive counts only from the same verified launch-era list. |
| `Windows`, `Mac`, `Linux` | Current platform support. | Developers can report planned launch support. Mac or Linux support may be added after launch. | Obtain platform support as it was planned at the prediction time, not the current support flags. |
| `Required age` | Current age-rating / age-requirement value. | A developer may know a rating once assigned. The current file does not establish when the rating was known; 5,173 of 5,482 eligible games have value zero. | Obtain a dated pre-launch rating and clarify what zero means for the source. |
| `Achievements` | Current achievement count. | A developer may plan achievements, but counts can be added or changed. Dataset 1 contains only the current count. | Obtain the count planned at the agreed prediction time; do not substitute today's count. |
| `Supported languages`, `Full audio languages` | Current language-support lists. | Developers can state launch language plans. Language support may expand after release. | Obtain the launch-time list, distinguish interface/subtitle support from full audio, and preserve the same list semantics in the form. |
| `About the game` | Current store description. | A developer can write a pre-launch description. The current description may have been edited after launch. | A dated pre-launch text capture is required. Do not use the present description as a historical launch description. |
| `Notes` | Current content-descriptor text. | Some descriptors may be known before launch, but the file does not show when they were assigned or edited. | Obtain a dated launch-era value and confirm the field's semantics. |
| `Website`, `Support url`, `Support email` | Current external links/contact details. | A developer may provide them before launch; they can also be added or changed later. | Not a minimal prediction candidate. If considered later, obtain a dated launch-era value and use identical definitions for training and input. |
| `Screenshots`, `Header image` | Current media references. | Developers can prepare launch media, but the current references do not preserve which assets existed before launch. | Not recommended for the initial feature set. Historical asset snapshots and a separately justified representation would be needed. The Header image URL timestamp is only a rough collection-date clue. |

### C — Proposed developer inputs or display-only fields

These are reasonable things to collect or show, but they are **not approved model features** until training data records the same concepts at the same pre-launch prediction time.

| Future form field | Why a developer can supply it | Safe derivation or display use | Historical counterpart required before model use |
|---|---|---|---|
| Planned release date | The developer can enter the current planned date and indicate whether it is confirmed. | Derive the planned calendar release month from the entered date. Record when the form value was supplied; the timestamp is provenance, not a predictive feature. | A timestamped planned date from the same prediction time for each historical game. The target remains constructed from the approved official listed release month; date revisions need an explicit alignment rule. |
| Planned launch price, currency, and market | The developer can report the intended launch offer. | Keep price distinct from discounts and region-specific prices. | A timestamped launch-price plan for historical games with matching currency/market semantics. |
| Intended launch genres and categories | The developer can select intended launch labels from a controlled vocabulary. | Counts may be derived from the submitted lists, but only if the historical list is captured at the same time. | Timestamped launch-era labels; current Dataset 1 labels are not a substitute. |
| Planned launch platform support | The developer can answer planned Windows, Mac, and Linux support separately. | Represent each as an explicit planned support value; don't infer from current store support. | Timestamped planned launch platform values for historical games. |
| Planned developer and publisher credits | The developer can provide the intended launch credits. | Entity counts can be derived from the submitted lists if parsing rules are fixed. | Launch-era credits for historical games; current names and counts are not proven to match. |
| Planned age rating, if already assigned | A developer can provide the rating and its status. | Preserve “not assigned yet” separately from a zero rating. | A dated rating and consistent treatment of unassigned values for historical games. |
| Planned launch languages and full-audio languages | The developer can state the expected launch support. | Keep the two concepts separate and derive counts only from validated lists. | Timestamped launch language lists for historical games. |
| Game name | Optional for the person using the form. | Display-only identification. | None; **never use as a prediction feature**. |

Description text, websites, contact links, screenshots, trailers, and planned achievement counts are intentionally omitted from the smallest proposed form. They may change, are difficult to align to the historical snapshot, or require additional modeling and evidence decisions. AppID is an internal join key, not a form input or model feature.

### D — Forbidden or unavailable before launch

| Field(s) | Decision and reason |
|---|---|
| `Peak CCU`, `Estimated owners` | Post-launch activity/sales outcomes. Forbidden as inputs and target-guidance features. |
| `Reviews`, `Positive`, `Negative`, `Recommendations`, `Average playtime forever`, `Average playtime two weeks`, `Median playtime forever`, `Median playtime two weeks` | Accumulate from post-launch players. Forbidden. |
| `Metacritic score`, `Metacritic url`, `User score`, `Score rank` | Post-release scores or indicators derived from post-release reviews. Forbidden. |
| `Tags` | User-generated and changeable after launch; explicitly forbidden. |
| `Discount` | Current sale discount is not a verified launch-time offer. Forbidden as a current-snapshot feature. |
| Current `DLC count` | Can include content added after launch and grows with time. Do not use the current count or replace it with an unverified plan. |
| Dataset 2 monthly player activity, including `avg_players` and `peak_players` outside the target-construction role | Post-launch observations. `target_avg_ccu` is the outcome; other monthly activity is not a predictor. |
| Dataset 3 patch notes | Post-launch update information. Keep separate from the prediction feature dataset. |
| `Movies` | 100% missing in the eligible EDA population, so no training values exist in this project. Do not add a model feature from a developer-supplied asset that has no aligned historical counterpart. |

The following are also never model inputs, but are kept outside the A–D predictor classes because they serve different dataset roles:

| Field | Role |
|---|---|
| `AppID` | Join key and record-tracking identifier only. |
| `target_avg_ccu` | Approved outcome being predicted. |
| `target_month` | Target-construction metadata. It must not be used as an input. |

## Training and future-form alignment

Training currently combines a target built from Dataset 2 with metadata from one Dataset 1 snapshot. The target table itself contains no metadata features. The current metadata values are not paired with a per-game “known before launch” timestamp. A strong EDA association cannot repair this mismatch or prove that a value was available at prediction time.

| Candidate concept | Historical training value currently available | Future prediction-form value | Alignment decision |
|---|---|---|---|
| Release month | Month derived from Dataset 1's listed release date, used as the target anchor. It is not an archived planned date. | Month derived from the developer's planned release date. | **Blocked.** Same calendar concept only if the historical planned date is captured at the same agreed prediction time. Date revisions also need a rule consistent with the fixed target definition. |
| Launch price | Current Dataset 1 price. | Planned launch price with currency/market. | **Blocked.** Current price is not the historical launch plan. |
| Genres and categories | Current Dataset 1 labels. | Intended launch labels. | **Blocked.** Labels may have changed; collect dated historical values. |
| Developers and publishers | Current credits. | Intended launch credits. | **Blocked.** Need launch-era credits and consistent identity handling. |
| Platform support | Current support booleans. | Planned launch support. | **Blocked.** Later-added support would make current values different. |
| Age rating | Current `Required age`; overwhelmingly zero in this sample. | Planned/assigned pre-launch rating, with “not assigned” represented explicitly. | **Blocked.** Need dated historical rating and clear zero/missing semantics. |
| Supported and full-audio languages | Current lists. | Planned launch lists. | **Blocked.** Language lists can expand after launch. |
| Description, notes, achievements, links, and media | Current snapshot values; some are sparse, mutable, or absent. | Possible planned launch values or assets. | **Blocked and not part of the minimal form.** No point-in-time match exists. |

Before any feature implementation, the project must define one operational prediction time (the information cutoff at which a developer would use the advisor). Historical values must be captured as of that same point for each training game. This audit does not invent an arbitrary lead-time cutoff. The snapshot time, source, value, and any revision must be recorded so that future and historical features mean the same thing.

## Smallest defensible feature set and data needed

### Current decision

The smallest defensible feature set from local evidence is **no features**. Proceeding with current Dataset 1 values would train on information collected after historical launches and would not reproduce the future developer form. The approved target population of 5,482 games does not by itself make a valid training matrix.

### Candidate set only after evidence is obtained

If launch-time values are recovered and aligned, a small first candidate set to review—not yet approved—would be:

1. Planned release month, derived from the planned release date.
2. Planned launch price, with market/currency fixed.
3. Intended launch genres and a carefully limited set of launch categories.
4. Planned Windows, Mac, and Linux support.

Additional variables such as age rating, developer/publisher identity, and language lists should be considered only if the historical records show reliable pre-launch values and the feature is practical to collect in the same form. This shortlist is a data-acquisition priority, not permission to implement features or train a model.

To unblock the work, obtain or create a permitted, timestamped pre-launch metadata source for the historical AppIDs in the target population. It must contain values as of the agreed prediction time and cover the same concepts the developer form will ask for. Preserve per-record provenance and measure missing coverage before deciding whether the population remains adequate. If suitable launch-era records cannot be obtained, the project cannot honestly claim a pre-launch model from the current historical data; the alternatives are to acquire a suitable source or collect prospective pre-launch inputs and wait for matching outcomes.

An external search or download was not performed. The reason an additional source is necessary is now documented: the local project contains no point-in-time historical feature values, while current metadata cannot align with the proposed pre-launch inputs. Seek approval for any external source investigation before doing it.

## References and scope

The [course study notes](../reference_material/academic_reference/course_materials/course_content.txt) describe date/text feature derivation and cautions that encodings must suit the data; the [midterm rubric](../reference_material/academic_reference/midterm_rubric.md) explicitly requires preventing leakage in preprocessing. These support careful, justified transformation after the time-of-availability problem is solved; they do not supply missing historical values.

No raw datasets, target-construction code, EDA outputs, dashboard, or Dataset 3 files were modified or used to create features. No encoders, scalers, feature pipeline, or model were implemented. This audit stops before feature engineering and modeling.
