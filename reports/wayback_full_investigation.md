# Wayback Historical Steam Metadata — Full Population Investigation

**Run status:** Partial/in progress. **Generated:** 2026-12-05 13:53:08 UTC.

## Scope and method

The target population contains **5,482 unique eligible AppIDs** from `eligible_target_games.csv`. At report time, **108 records had been classified**; pending records have not yet been queried. CDX requests were made serially with a minimum 0.50-second interval between requests. For each processed AppID, the query requested successful `200` `text/html` captures for its Steam store app page. Matching capture timestamps were cached. The selected page is the latest timestamp whose UTC calendar date is strictly before Dataset 1's release date. Release-day captures are excluded.

The exact selected timestamp and CDX original URL were used for archived HTML retrieval. A response is counted as retrieved only if it remains on the Wayback host, retains the requested timestamp, and returns HTML. CDX/API failures, page retrieval failures, and parse failures remain distinct from true no-capture results.

The process is serial, resumable, and caches compressed CDX responses and archived HTML under `data/processed/wayback_cache/`. SQLite progress is committed per AppID. Rerun `python -m src.launch_advisor.wayback_investigation` to resume.

Full copyrighted store-description text is not copied into the metadata CSV. The audit records whether an About section was present and its character count.

## Archive coverage

Processed records: **108**; pending records: **5,374**. Persistent CDX/API errors: **1**. The output coverage CSV has 5,482 rows, including pending and failed AppIDs.

| Archive status | Games | Percent of target population |
| --- | --- | --- |
| api_error | 1 | 0.02% |
| no_pre_release_capture | 52 | 0.95% |
| pending | 5374 | 98.03% |
| pre_release_capture | 55 | 1.00% |

Successful archived HTML retrievals: **53** (0.97% of all targets; 53 parsed successfully). HTTP retrieval errors: **2**. Parsing errors: **0**. Games with no qualifying pre-release capture do not have an HTML request.

Among games with at least one successful HTML capture, the average number of successful HTML capture records was 338.44; for processed AppIDs, the coverage CSV contains the capture timestamp list plus total and pre-release capture counts.

### Selected capture timing

| Calendar days before release | Games | Percent of selected captures |
| --- | --- | --- |
| 0-7 days | 36 | 65.45% |
| 8-30 days | 9 | 16.36% |
| 31-90 days | 3 | 5.45% |
| 91-180 days | 3 | 5.45% |
| 181-365 days | 4 | 7.27% |
| More than 365 days | 0 | 0.00% |

## Historical field extraction

Field coverage uses **53 successfully parsed archived pages** as its denominator. `FOUND` means the value was extracted from archived HTML. `NOT FOUND` means it was not present in the inspected markup; this does not prove the feature was absent. `UNCERTAIN/DYNAMIC` means the markup did not support a reliable value. `PARSING ERROR` pages are excluded from this table's denominator.

| Field | FOUND | FOUND % | NOT FOUND | UNCERTAIN/DYNAMIC | PARSING ERROR |
| --- | --- | --- | --- | --- | --- |
| game name | 52 | 98.11% | 1 | 0 | 0 |
| displayed release date | 43 | 81.13% | 10 | 0 | 0 |
| early access | 27 | 50.94% | 26 | 0 | 0 |
| early access release date | 0 | 0.00% | 53 | 0 | 0 |
| genres | 44 | 83.02% | 9 | 0 | 0 |
| categories | 48 | 90.57% | 5 | 0 | 0 |
| developers | 44 | 83.02% | 9 | 0 | 0 |
| publishers | 45 | 84.91% | 8 | 0 | 0 |
| windows | 19 | 35.85% | 34 | 0 | 0 |
| mac | 7 | 13.21% | 46 | 0 | 0 |
| linux | 6 | 11.32% | 47 | 0 | 0 |
| supported languages | 51 | 96.23% | 2 | 0 | 0 |
| full audio languages | 44 | 83.02% | 2 | 7 | 0 |
| base game price | 20 | 37.74% | 3 | 30 | 0 |
| currency | 0 | 0.00% | 3 | 50 | 0 |
| description | 52 | 98.11% | 1 | 0 | 0 |

For platform support, Windows, Mac, and Linux are counted separately. Missing badges are recorded as `NOT FOUND`, never converted to an unsupported value. Currency codes are recorded only when explicitly present; a `$` symbol alone does not identify a currency.

## Release-date and Early Access review

Archived displayed release-date comparisons: **13 match**, **17 mismatch**, **10 not found**, **13 uncertain/dynamic**, and **0 parsing error**. Early Access status was explicitly detected on **27** retrieved pages. **44** pages have a date-definition review reason.

Dataset 1 release dates were not overwritten. The separate `data/processed/wayback_date_review.csv` lists pages with release-date discrepancies, unresolved displayed dates, or Early Access date-definition signals. The first 25 such records are shown below; the CSV is the complete list.

| AppID | Game | Dataset 1 date | Archived date | Early Access date | Review reason |
| --- | --- | --- | --- | --- | --- |
| 715560 | Eastshade | Feb 13, 2019 | TBA |  | archived_release_date_needs_review |
| 607020 | Last Heroes 4 | Apr 14, 2017 | Apr 7, 2017 |  | archived_release_date_needs_review |
| 514970 | Drive Megapolis | Aug 24, 2016 | Aug 22, 2016 |  | archived_release_date_needs_review |
| 698790 | PAPER FIRE ROOKIE (Formerly Paperville Panic) | Sep 19, 2018 | Dec 13, 2017 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 733990 | I Can't Believe It's Not Gambling | Dec 11, 2017 |  |  | archived_release_date_needs_review |
| 628570 | Trivia Night | May 9, 2022 | Jun 24, 2017 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 277470 | The Book of Legends | Mar 14, 2014 |  |  | archived_release_date_needs_review |
| 316660 | Toast Time | Aug 27, 2014 |  |  | archived_release_date_needs_review |
| 286040 | Dead Effect | Dec 17, 2014 | 15 Apr, 2014 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 345180 | Victor Vran ARPG | Jul 24, 2015 |  |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 451800 | End Of The Mine | Oct 28, 2016 | Oct 28, 2016 |  | early_access_date_definition_needs_review |
| 200010 | Quantum Conundrum | Jun 21, 2012 |  |  | archived_release_date_needs_review |
| 717640 | Reigns: Her Majesty | Dec 6, 2017 | Dec 7, 2017 |  | archived_release_date_needs_review |
| 801400 | Hoser Hockey | Nov 30, 2020 | Soon |  | archived_release_date_needs_review |
| 293780 | Crawl | Apr 11, 2017 | Aug 6, 2014 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 410340 | Liftoff®: FPV Drone Racing | Sep 13, 2018 | Nov 9, 2015 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 311010 | The Way | May 20, 2016 | May 19, 2016 |  | archived_release_date_needs_review |
| 643270 | OLDTV | Jul 15, 2017 | Jul 14, 2017 |  | archived_release_date_needs_review |
| 712210 | RUNRUNRUN | Oct 5, 2017 | Oct 6, 2017 |  | archived_release_date_needs_review |
| 557830 | My Pet Rock | Jan 23, 2017 | Jan 20, 2017 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 285110 | GearCity | Jan 14, 2022 | 30 May, 2014 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 490280 | Realms of Magic | Jul 20, 2022 | Dec 6, 2017 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 323850 | Move or Die | Jan 21, 2016 | Jan 2015 |  | archived_release_date_needs_review;early_access_date_definition_needs_review |
| 339460 | A Pixel Story | Mar 30, 2015 | 30 March 2015 |  | archived_release_date_needs_review |
| 705750 | American Patriots: Boston Tea Party | Sep 19, 2017 | September 2017 |  | archived_release_date_needs_review |

## Failures and interpretation limits

API/network errors are retained as `api_error`; they are not counted as games without archives. HTTP errors and failures to validate the exact archived response are retained in the coverage CSV. A run interrupted by rate limiting is marked partial and can be resumed from its cache.

This is an archive-availability audit, not proof that each value was available at a single, consistent prediction cutoff. Wayback coverage is selective; store pages can be incomplete, locale-specific, or partly dynamic. A captured store release date can differ from Dataset 1 or describe Early Access rather than a later full release. Missing platform badges do not establish lack of support. Currency is left uncertain unless the HTML explicitly identifies a code.

Historical text description content is represented only by presence/status and character count, not copied verbatim. No current Dataset 1 values were used to fill archive gaps. No feature is approved and no model was trained.

## Output files

- `data/processed/wayback_archive_coverage.csv` — one row per eligible AppID, capture counts/timestamps, selected capture, status, and errors.
- `data/processed/wayback_historical_metadata.csv` — one row per successfully retrieved archived page with extracted values and per-field statuses.
- `data/processed/wayback_date_review.csv` — separate manual date-definition review list.
- `data/processed/wayback_cache/` — resumable SQLite progress and compressed CDX/HTML cache.
