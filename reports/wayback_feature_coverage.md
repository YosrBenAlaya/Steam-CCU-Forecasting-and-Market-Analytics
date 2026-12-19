# Wayback Historical Feature Coverage

## Scope and provenance

The read-only collector database identified **53 successfully retrieved archived HTML pages**. The extractor parsed **53 of 53 pages (100.0%)**. A page was included only when its database row had `html_status='retrieved'`, the cache file existed, the stored byte count and SHA-256 matched, the selected capture timestamp matched the Wayback URL, and the original Steam URL matched the AppID.

The extracted values come only from the already-cached archived HTML. The module made no HTTP requests and did not update the SQLite database or HTML cache. Dataset 1 release dates and names are included only as provenance fields copied into the existing collector database from the eligible target table. Current Dataset 1 metadata was not used to fill historical gaps.

There is one output row per successfully retrieved AppID. The database uses AppID as the primary key, and the extractor verified that no AppID was duplicated. Multiple captures per game are not represented in this extraction.

All percentages below use **the number of retrieved pages inspected (53)** as the denominator, including parser or field-level failures.

## Page and timing results

Retrieved and inspected: **53**. Successfully parsed: **53**. Page-level parsing/cache/provenance errors: **0**. Other selected-page retrieval failures recorded in the database: **2** (not included as retrieved pages).

| Historical timing classification | Records | Percent of inspected pages |
| --- | --- | --- |
| CLEARLY PRE-FIRST-LAUNCH | 0 | 0.0% |
| POSSIBLY PRE-LAUNCH, UNCERTAIN | 10 | 18.9% |
| POST-LAUNCH | 0 | 0.0% |
| UNCERTAIN: CONFLICTING OR MISSING DATES | 43 | 81.1% |

Reliable pre-first-launch records: **0 (0.0%)**. Records classified uncertain or post-launch: **53 (100.0%)**. The classification is deliberately conservative: matching future release dates alone support only “possibly pre-launch” because they do not prove that a game had no earlier first launch. An explicit Early Access release date can establish a usable first-launch boundary when the capture predates it.

### Dataset 1 versus archived displayed release date

| Comparison | Records | Percent of inspected pages |
| --- | --- | --- |
| ARCHIVED_DATE_MISSING | 10 | 18.9% |
| ARCHIVED_DATE_UNPARSEABLE | 3 | 5.7% |
| MATCH | 14 | 26.4% |
| MISMATCH | 23 | 43.4% |
| OVERLAPPING_OR_DIFFERENT_PRECISION | 3 | 5.7% |

Notably, **14 of 53** captures occurred after the archived page's displayed release date but before Dataset 1's listed date. These are classified as uncertain because the two sources conflict; the later Dataset 1 date is not treated as proof of pre-launch timing.

Dates are compared at their recorded precision. Full dates, month-year values, and year-only values are kept as intervals; `TBA`, `Soon`, and other unparseable text are not converted into dates. Same-day archive captures are not assumed to be before a release.

## Candidate-field extraction coverage

| Feature | FOUND | MISSING FROM CAPTURE | EXPLICITLY ABSENT | AMBIGUOUS/UNRELIABLE | PARSING ERROR |
| --- | --- | --- | --- | --- | --- |
| game name | 52 (98.1%) | 1 (1.9%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| archived release date | 43 (81.1%) | 10 (18.9%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| early access status | 27 (50.9%) | 26 (49.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| early access release date | 0 (0.0%) | 53 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| genres | 44 (83.0%) | 9 (17.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| categories | 48 (90.6%) | 5 (9.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| developers | 44 (83.0%) | 9 (17.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| publishers | 45 (84.9%) | 8 (15.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| windows support | 19 (35.8%) | 34 (64.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| mac support | 7 (13.2%) | 46 (86.8%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| linux support | 6 (11.3%) | 47 (88.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| supported languages | 51 (96.2%) | 2 (3.8%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| full audio languages | 44 (83.0%) | 2 (3.8%) | 0 (0.0%) | 7 (13.2%) | 0 (0.0%) |
| price | 20 (37.7%) | 3 (5.7%) | 0 (0.0%) | 30 (56.6%) | 0 (0.0%) |
| currency | 0 (0.0%) | 3 (5.7%) | 0 (0.0%) | 50 (94.3%) | 0 (0.0%) |

`MISSING_FROM_CAPTURE` means the extractor did not find the field in the cached markup; it does not mean the feature was absent from the game. `EXPLICITLY_ABSENT` is reserved for a page that clearly states a negative value. No such negative values were confidently identified in this sample (0 field results). In particular, an absent OS badge remains unknown, never `unsupported`.

### Price and currency

Base-game price was reliably extracted from **20 of 53** pages (37.7%). An explicit currency code was identified on **0 of 53** pages (0.0%). A `$` symbol was never used to infer USD or any other currency.

### Platforms, genres, and categories

| Field | FOUND | Missing from capture | Found % |
| --- | --- | --- | --- |
| Windows badge | 19 | 34 | 35.8% |
| Mac badge | 7 | 46 | 13.2% |
| Linux badge | 6 | 47 | 11.3% |
| Genres | 44 | 9 | 83.0% |
| Categories | 48 | 5 | 90.6% |

Missing platform badges are not evidence of unsupported systems. Genre and category values are the raw labels visible in the cached capture; they may have changed before or after that snapshot.

## Examples of extraction limitations

| AppID | Field | Observed value | Limitation |
| --- | --- | --- | --- |
| 715560 | Displayed release date | TBA | The text was captured but could not be interpreted as a date. |
| 347800 | Game name | not present | No archived title or recognized name field was found. |
| 715560 | Price |  | Purchase markup was present but a reliable base-game price was not extracted. |
| 715560 | Windows badge | not present | Recorded as missing from this capture, not as unsupported. |

Page-level parsing errors:

| AppID | Status | Error |
| --- | --- | --- |
| — | None | No page-level parsing exceptions were recorded. |

Selected-page retrieval errors outside the inspected-page denominator:

| AppID | Game | Selected timestamp | Recorded error |
| --- | --- | --- | --- |
| 373930 | Sudden Strike 4 | 20170808211339 | Wayback redirected to a different capture timestamp: 20170811061406 |
| 341020 | Chronicles of Teddy | 20150401223718 | Wayback redirected to a different capture timestamp: 20150602033727 |

## Limitations

This is a small, non-random subset from the beginning of the collector's eligible-game processing order, not a representative sample of all 5,482 games. Extraction rates must not be extrapolated to the population. Store pages may be localized, incomplete, dynamically rendered, or revised over time. The archived release date can disagree with Dataset 1, and Early Access status without a release date cannot establish first-launch timing.

Historical extraction success does not prove that a value was known at the project's future prediction cutoff. No feature is approved for model training, and no model or feature pipeline was built.

Reproduce from the project root with `python -m src.launch_advisor.historical_feature_extraction`.
