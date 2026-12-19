# Wayback Sample Content Inspection

**Scope:** Three Steam store page captures only. No current Steam pages or Dataset 1 values were used to fill archived-page gaps. No Dataset 3 files were accessed.

## Method

For each supplied AppID, the Wayback CDX API was queried for HTML captures with status `200`, sorted newest first, and bounded to the last second of the day before the supplied official release date. The exact `timestamp` and `original` returned by CDX were used to fetch the archived response with the Wayback `id_` modifier. This retrieves the archived content without substituting a later capture.

The capture timestamp is the Wayback timestamp (UTC). “Days before release” is the calendar-date difference between the capture date and the supplied official release date; it is not an exact elapsed-hours measurement. `FOUND` means the field value or content is present in the retrieved HTML. `NOT FOUND` means it was not present in the inspected page. `UNCERTAIN/DYNAMIC` is used where the page only shows an ambiguous currency symbol or where absence cannot establish a negative value.

## Capture and retrieval summary

| AppID | Game | Supplied official release date | CDX capture timestamp (UTC) | Calendar days before | CDX original URL | HTML retrieval |
|---:|---|---|---|---:|---|---|
| 310950 | Street Fighter V | 2016-02-15 | 2016-02-14 01:32:15 | 1 | `http://store.steampowered.com:80/app/310950` | **Succeeded**, HTTP 200, 157,287 bytes |
| 704270 | Generation Zero | 2019-03-26 | 2019-01-31 07:18:38 | 54 | `https://store.steampowered.com/app/704270` | **Succeeded**, HTTP 200, 92,952 bytes |
| 633080 | Relic Hunters Legend | 2025-08-14 | 2025-05-21 09:18:39 | 85 | `https://store.steampowered.com/app/633080` | **Succeeded**, HTTP 200, 220,264 bytes |

The capture links below identify the exact archived responses retrieved:

- [Street Fighter V archived HTML](https://web.archive.org/web/20160214013215id_/http://store.steampowered.com:80/app/310950)
- [Generation Zero archived HTML](https://web.archive.org/web/20190131071838id_/https://store.steampowered.com/app/704270)
- [Relic Hunters Legend archived HTML](https://web.archive.org/web/20250521091839id_/https://store.steampowered.com/app/633080)

## Street Fighter V — AppID 310950

The archived page title is “Pre-purchase Street Fighter V on Steam.” CDX selected the latest qualifying HTML capture before the supplied 2016-02-15 date.

| Field | Status | Value present in this archived page |
|---|---|---|
| Game name | **FOUND** | Street Fighter V |
| Release date | **FOUND** | Page says **Feb 16, 2016**, not the supplied official date 2016-02-15. It also says “Available: February 16.” This discrepancy is reported, not reconciled. |
| Genres | **FOUND** | Action |
| Categories / store features | **FOUND** | Single-player; Multi-player; Cross-Platform Multiplayer; Steam Achievements; Full controller support |
| Developer | **FOUND** | Capcom |
| Publisher | **FOUND** | Capcom |
| Supported platforms | **FOUND** | Windows (`win`) badge: **FOUND**. Mac badge: **NOT FOUND**. Linux badge: **NOT FOUND**. Missing badges do not prove that those platforms were unsupported. |
| Supported languages | **FOUND** | The HTML language table lists English, French, Italian, German, Spanish, Arabic, Japanese, Korean, Polish, Portuguese-Brazil, Russian, Simplified Chinese, and Traditional Chinese. Interface and subtitles are marked for all 13; full audio is marked for English and Japanese. |
| Price | **FOUND** | Pre-purchase price shown as **$59.99**. |
| Currency | **UNCERTAIN/DYNAMIC** | The page prints `$`, but the retrieved price element does not specify an ISO currency code. No currency code is inferred. |
| Description | **FOUND** | An “About This Game” description is present. In brief, it describes the fighting franchise, its battle mechanics, online competition, and character features. Some characters in the captured text show encoding replacement artifacts. |

## Generation Zero — AppID 704270

The archived page title is “Pre-purchase Generation Zero on Steam.” The page's release date matches the supplied date.

| Field | Status | Value present in this archived page |
|---|---|---|
| Game name | **FOUND** | Generation Zero |
| Release date | **FOUND** | Mar 26, 2019, matching the supplied official release date. |
| Genres | **FOUND** | Action; Adventure |
| Categories / store features | **FOUND** | Single-player; Online Multi-Player; Online Co-op |
| Developer | **FOUND** | Avalanche Studios |
| Publisher | **FOUND** | Avalanche Studios |
| Supported platforms | **FOUND** | Windows (`win`) badge: **FOUND**. Mac badge: **NOT FOUND**. Linux badge: **NOT FOUND**. Missing badges do not prove that those platforms were unsupported. |
| Supported languages | **FOUND** | The HTML table lists English, French, German, Spanish - Spain, Russian, and Simplified Chinese. Interface and subtitles are marked for all six; full audio is marked for English. |
| Price | **FOUND** | Pre-purchase price shown as **$34.99**. |
| Currency | **UNCERTAIN/DYNAMIC** | The page prints `$`, but no ISO currency code is specified in the retrieved price element. |
| Description | **FOUND** | An “About This Game” description is present. In brief, it describes survival in 1980s Sweden, hostile machines, open-world exploration, and solo/co-op play. |

## Relic Hunters Legend — AppID 633080

The archived page title is “Relic Hunters Legend on Steam.” The capture is 85 calendar days before the supplied 2025-08-14 date, but the page itself lists an earlier date and an Early Access date.

| Field | Status | Value present in this archived page |
|---|---|---|
| Game name | **FOUND** | Relic Hunters Legend |
| Release date | **FOUND, discrepancy** | The page says **Sep 25, 2023** for both “Release Date” and “Early Access Release Date.” This differs from the supplied official date 2025-08-14. The capture is before the supplied date but after the earlier date shown on the page; it should not be described as pre-first-launch evidence. |
| Genres | **FOUND** | Action; Adventure; Indie; RPG; Early Access |
| Categories / store features | **FOUND** | Single-player; Online Co-op; Steam Achievements; Family Sharing |
| Developer | **FOUND** | Rogue Snail |
| Publisher | **FOUND** | Rogue Snail |
| Supported platforms | **FOUND** | Windows (`win`) badge: **FOUND**. Mac badge: **NOT FOUND**. Linux badge: **NOT FOUND**. Missing badges do not prove that those platforms were unsupported. |
| Supported languages | **FOUND** | The HTML table lists English, French, Italian, German, Japanese, Korean, Portuguese - Brazil, Russian, Simplified Chinese, Polish, and Spanish - Latin America. Interface and subtitles are marked for all 11; full audio is marked for English and Portuguese - Brazil. |
| Price | **FOUND** | The page shows **$14.99** for the game. It also lists other separate items, including an edition bundle and DLC; those prices are not the base-game price. |
| Currency | **UNCERTAIN/DYNAMIC** | The base-game price uses `$`, but the retrieved price element does not state an ISO currency code. |
| Description | **FOUND** | An “About This Game” description is present. In brief, it describes a looter-shooter RPG with character customization, weapons, story, and solo/co-op play. |

## Limitations and conclusion

The captured HTML provides useful historical evidence for several fields: name, displayed release date, genre, store categories/features, developer, publisher, language lists, a Windows badge, a displayed price symbol and amount, and description text. The pages therefore show that some metadata was present in these particular archived captures before the supplied dates.

This three-game sample does **not** establish historical coverage or consistency for the full 5,482-game population, nor prove that each field was available at a common prediction time. Two pages also expose important date-definition differences: Street Fighter V's archived page says Feb 16 rather than the supplied Feb 15, and Relic Hunters Legend's page records a 2023 Early Access date rather than the supplied 2025 date. These need explicit project-level interpretation before using archived release dates as training features.

Mac/Linux status was not established where no badge appeared; currency codes were not explicit; and the archived page's language and store content reflect the page as captured, not necessarily a permanent launch record. Do not fill these gaps from current Dataset 1 values. The archives make a broader historical-feature audit worth considering, but no feature is approved by this sample alone.
