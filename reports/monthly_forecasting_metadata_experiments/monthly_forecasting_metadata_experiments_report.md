# Controlled metadata experiments

## Method

The experiment compares the current nine prediction features against separately
joined Dataset 1 metadata. AppID is the only identifier used for joining.
All 13 candidate models are fit once on training rows and evaluated on
validation rows. Within each configuration, baseline and metadata candidates
use exactly the same eligible rows. Extra Trees uses the production parameters
and log1p targets, with inverse transformation and zero clipping.

Selection uses the intersection of validation rows eligible for all six
metadata configurations. The cohort contains 42770 rows across
3764 games; at least 100 rows and
30 games are required. Each metadata candidate is
compared with its matching baseline on those same rows. Candidates are ranked
by paired percentage MAE improvement, then absolute improvement, metadata row
coverage, and metadata game coverage. The existing 3.93/31.86 CCU group
boundaries are used for validation and test group metrics, with sample counts.

Only the selected metadata candidate and its matching baseline are refit on
training plus validation and evaluated on the untouched test set.

## Selection

Selected price_f2p by paired validation percentage MAE improvement (0.709%), then absolute improvement and metadata row/game coverage, using 42770 shared rows across 3764 games.

| configuration | baseline_validation_mae | metadata_validation_mae | absolute_mae_improvement | percent_mae_improvement | shared_validation_row_count | shared_validation_game_count | configuration_validation_row_count | configuration_validation_game_count | metadata_validation_row_coverage_percent | metadata_validation_game_coverage_percent | selected | selection_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| price_f2p | 109.75 | 108.98 | 0.77791 | 0.70878 | 42770 | 3764 | 43219 | 3807 | 95.41 | 95.27 | True | Selected price_f2p by paired validation percentage MAE improvement (0.709%), then absolute improvement and metadata row/game coverage, using 42770 shared rows across 3764 games. |

## Shared-cohort paired validation comparison

| configuration | baseline_validation_mae | metadata_validation_mae | absolute_mae_improvement | percent_mae_improvement | shared_validation_row_count | shared_validation_game_count | configuration_validation_row_count | configuration_validation_game_count | metadata_validation_row_coverage_percent | metadata_validation_game_coverage_percent | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| genres | 106.81 | 124.67 | -17.852 | -16.713 | 42770 | 3764 | 43132 | 3798 | 95.218 | 95.045 | False |
| price_f2p | 109.75 | 108.98 | 0.77791 | 0.70878 | 42770 | 3764 | 43219 | 3807 | 95.41 | 95.27 | True |
| categories | 108.23 | 125.18 | -16.95 | -15.661 | 42770 | 3764 | 42857 | 3773 | 94.611 | 94.419 | False |
| genres_price_f2p_categories | 109.8 | 126.09 | -16.292 | -14.837 | 42770 | 3764 | 42770 | 3764 | 94.419 | 94.194 | False |
| all_useful_metadata | 109.8 | 123.24 | -13.439 | -12.239 | 42770 | 3764 | 42770 | 3764 | 94.419 | 94.194 | False |
| release_date_game_age | 109.75 | 114.95 | -5.194 | -4.7324 | 42770 | 3764 | 43219 | 3807 | 95.41 | 95.27 | False |

## Metadata audit

| field | availability_percent | missing_percent | distinct_values | type | client_supplied_reliably | leakage_risk |
| --- | --- | --- | --- | --- | --- | --- |
| Price | 94.419 | 5.5812 | 250 | numeric | Yes | Current snapshot; price/platforms may change |
| Genres | 94.2 | 5.7995 | 28 | multi-label | Yes | Low to moderate if snapshot is treated as launch-time |
| Categories | 93.605 | 6.3954 | 58 | multi-label | Yes | Low to moderate if snapshot is treated as launch-time |
| Tags | 93.978 | 6.0217 | 445 | multi-label | No — user could provide but high-cardinality | Current snapshot; tags may change after launch |
| Release date | 94.419 | 5.5812 | 2421 | categorical date | Yes | Historical reconstruction not guaranteed |
| Windows | 94.419 | 5.5812 | 2 | numeric boolean | Yes | Current snapshot; price/platforms may change |
| Mac | 94.419 | 5.5812 | 2 | numeric boolean | Yes | Current snapshot; price/platforms may change |
| Linux | 94.419 | 5.5812 | 2 | numeric boolean | Yes | Current snapshot; price/platforms may change |
| free_to_play | 94.419 | 5.5812 | 2 | numeric boolean | Yes | Current snapshot; price/platforms may change |
| Required age | 94.419 | 5.5812 | 9 | numeric | Yes | Low to moderate if snapshot is treated as launch-time |

## Coverage

| configuration | eligible_row_count | eligible_game_count | dropped_row_count | dropped_game_count | metadata_fields | training_rows | validation_rows | validation_games | test_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 538735 | 6317 | 0 | 0 | None | 451062 | 45298 | 3996 | 42375 |
| genres | 507491 | 5968 | 31244 | 349 | Genres | 423801 | 43132 | 3798 | 40558 |
| price_f2p | 508667 | 5978 | 30068 | 339 | Price; free_to_play | 424815 | 43219 | 3807 | 40633 |
| categories | 504281 | 5924 | 34454 | 393 | Categories | 421121 | 42857 | 3773 | 40303 |
| genres_price_f2p_categories | 503105 | 5914 | 35630 | 403 | Genres; Categories; Price; free_to_play | 420107 | 42770 | 3764 | 40228 |
| all_useful_metadata | 503105 | 5914 | 35630 | 403 | Genres; Categories; Price; free_to_play; Windows; Mac; Linux; Required age | 420107 | 42770 | 3764 | 40228 |
| release_date_game_age | 508667 | 5978 | 30068 | 339 | game_age_months | 424815 | 43219 | 3807 | 40633 |

## Validation and test comparison

| configuration | variant | train_mae | validation_mae | validation_rmse | validation_r2 | validation_median_absolute_error | training_row_count | training_game_count | validation_row_count | validation_game_count | absolute_mae_improvement | percent_mae_improvement | selected_for_final_test | test_mae | test_rmse | test_r2 | test_median_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | baseline | 75.206 | 104.9 | 1501.3 | 0.99013 | 1.8247 | 451062 | 6281 | 45298 | 3996 |  |  | False |  |  |  |  |
| genres | baseline | 78.862 | 106.11 | 1480.2 | 0.99085 | 1.8873 | 423801 | 5932 | 43132 | 3798 |  |  | False |  |  |  |  |
| genres | metadata | 83.184 | 123.82 | 2177.3 | 0.98021 | 1.918 | 423801 | 5932 | 43132 | 3798 | -17.718 | -16.698 | False |  |  |  |  |
| price_f2p | baseline | 78.796 | 108.85 | 1591 | 0.98941 | 1.8914 | 424815 | 5942 | 43219 | 3807 |  |  | True | 107.99 | 1242.6 | 0.99512 | 2.1621 |
| price_f2p | metadata | 78.361 | 108.07 | 1528.9 | 0.99022 | 1.8885 | 424815 | 5942 | 43219 | 3807 | 0.77883 | 0.71554 | True | 121.7 | 1696.2 | 0.99092 | 2.1521 |
| categories | baseline | 79.374 | 108.05 | 1596.7 | 0.98942 | 1.9176 | 421121 | 5888 | 42857 | 3773 |  |  | False |  |  |  |  |
| categories | metadata | 82.128 | 124.97 | 2044.7 | 0.98266 | 1.9557 | 421121 | 5888 | 42857 | 3773 | -16.919 | -15.658 | False |  |  |  |  |
| genres_price_f2p_categories | baseline | 79.142 | 109.8 | 1585.7 | 0.98959 | 1.9218 | 420107 | 5878 | 42770 | 3764 |  |  | False |  |  |  |  |
| genres_price_f2p_categories | metadata | 82.738 | 126.09 | 2166.1 | 0.98058 | 1.984 | 420107 | 5878 | 42770 | 3764 | -16.292 | -14.837 | False |  |  |  |  |
| all_useful_metadata | baseline | 79.142 | 109.8 | 1585.7 | 0.98959 | 1.9218 | 420107 | 5878 | 42770 | 3764 |  |  | False |  |  |  |  |
| all_useful_metadata | metadata | 81.48 | 123.24 | 2016.6 | 0.98316 | 1.9802 | 420107 | 5878 | 42770 | 3764 | -13.439 | -12.239 | False |  |  |  |  |
| release_date_game_age | baseline | 78.796 | 108.85 | 1591 | 0.98941 | 1.8914 | 424815 | 5942 | 43219 | 3807 |  |  | False |  |  |  |  |
| release_date_game_age | metadata | 78.099 | 113.97 | 1710 | 0.98777 | 1.8881 | 424815 | 5942 | 43219 | 3807 | -5.1253 | -4.7088 | False |  |  |  |  |

## CCU group metrics and sample counts

| candidate_id | model_name | split | ccu_group | boundary | row_count | mae | rmse | r2 | median_absolute_error | configuration | variant | evaluation_cohort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6979 | 0.56837 | 1.1808 | -1.7756 | 0.38162 | baseline | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 20568 | 1.9927 | 5.3582 | 0.47845 | 1.106 | baseline | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17751 | 265.15 | 2398.3 | 0.99007 | 14.368 | baseline | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6488 | 0.5856 | 1.1824 | -1.8486 | 0.39189 | genres | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19521 | 2.0005 | 5.3414 | 0.48207 | 1.1062 | genres | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17123 | 264.77 | 2349.2 | 0.9908 | 14.792 | genres | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6488 | 0.60719 | 1.2738 | -2.3058 | 0.39339 | genres | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19521 | 2.0065 | 5.2082 | 0.50758 | 1.1131 | genres | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17123 | 309.39 | 3455.7 | 0.9801 | 14.899 | genres | metadata | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6518 | 0.58639 | 1.1921 | -1.8893 | 0.38918 | price_f2p | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19551 | 2.0024 | 5.4065 | 0.47013 | 1.1052 | price_f2p | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17150 | 271.79 | 2525.6 | 0.98935 | 14.791 | price_f2p | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6518 | 0.5869 | 1.2206 | -2.029 | 0.38791 | price_f2p | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19551 | 2.0013 | 5.4427 | 0.463 | 1.1055 | price_f2p | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17150 | 269.83 | 2427.1 | 0.99017 | 14.773 | price_f2p | metadata | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6421 | 0.59182 | 1.2121 | -2.0135 | 0.3933 | categories | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19367 | 2.01 | 5.2899 | 0.49221 | 1.1159 | categories | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17069 | 268.8 | 2530 | 0.98937 | 14.802 | categories | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6421 | 0.60211 | 1.2633 | -2.2735 | 0.38803 | categories | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19367 | 2.0604 | 5.3469 | 0.48121 | 1.1529 | categories | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17069 | 311.21 | 3239.9 | 0.98256 | 15.184 | categories | metadata | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58745 | 1.188 | -1.9015 | 0.39135 | genres_price_f2p_categories | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0109 | 5.3667 | 0.47661 | 1.1158 | genres_price_f2p_categories | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17042 | 273.06 | 2512 | 0.98953 | 14.831 | genres_price_f2p_categories | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.6086 | 1.2973 | -2.4602 | 0.3937 | genres_price_f2p_categories | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.073 | 5.6478 | 0.42033 | 1.1619 | genres_price_f2p_categories | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17042 | 313.87 | 3431.6 | 0.98047 | 15.194 | genres_price_f2p_categories | metadata | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58745 | 1.188 | -1.9015 | 0.39135 | all_useful_metadata | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0109 | 5.3667 | 0.47661 | 1.1158 | all_useful_metadata | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17042 | 273.06 | 2512 | 0.98953 | 14.831 | all_useful_metadata | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.60632 | 1.2492 | -2.2082 | 0.39817 | all_useful_metadata | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0624 | 5.4972 | 0.45084 | 1.1431 | all_useful_metadata | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17042 | 306.73 | 3194.7 | 0.98307 | 15.338 | all_useful_metadata | metadata | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Low | target <= 3.93 | 6518 | 0.58639 | 1.1921 | -1.8893 | 0.38918 | release_date_game_age | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19551 | 2.0024 | 5.4065 | 0.47013 | 1.1052 | release_date_game_age | baseline | configuration_eligible_validation |
| baseline | Extra Trees | Validation | High | target > 31.86 | 17150 | 271.79 | 2525.6 | 0.98935 | 14.791 | release_date_game_age | baseline | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Low | target <= 3.93 | 6518 | 0.59731 | 1.2271 | -2.0611 | 0.39269 | release_date_game_age | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19551 | 1.9888 | 5.149 | 0.51941 | 1.1204 | release_date_game_age | metadata | configuration_eligible_validation |
| metadata | Extra Trees | Validation | High | target > 31.86 | 17150 | 284.72 | 2714.5 | 0.9877 | 14.65 | release_date_game_age | metadata | configuration_eligible_validation |
| price_f2p | Extra Trees | Test | Low | target <= 3.93 | 4715 | 0.59119 | 1.235 | -2.3991 | 0.40323 | price_f2p | baseline | untouched_test |
| price_f2p | Extra Trees | Test | Medium | 3.93 < target <= 31.86 | 19015 | 2.1694 | 5.2506 | 0.51876 | 1.1561 | price_f2p | baseline | untouched_test |
| price_f2p | Extra Trees | Test | High | target > 31.86 | 16903 | 257 | 1926.6 | 0.9951 | 14.859 | price_f2p | baseline | untouched_test |
| price_f2p | Extra Trees | Test | Low | target <= 3.93 | 4715 | 0.59531 | 1.2525 | -2.496 | 0.40892 | price_f2p | metadata | untouched_test |
| price_f2p | Extra Trees | Test | Medium | 3.93 < target <= 31.86 | 19015 | 2.1533 | 5.1013 | 0.54574 | 1.14 | price_f2p | metadata | untouched_test |
| price_f2p | Extra Trees | Test | High | target > 31.86 | 16903 | 289.96 | 2629.9 | 0.99087 | 14.892 | price_f2p | metadata | untouched_test |
| genres | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58927 | 1.1901 | -1.9118 | 0.3952 | genres | baseline | shared_validation_selection |
| genres | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0091 | 5.3647 | 0.477 | 1.1088 | genres | baseline | shared_validation_selection |
| genres | Extra Trees | Validation | High | target > 31.86 | 17042 | 265.57 | 2354.7 | 0.9908 | 14.781 | genres | baseline | shared_validation_selection |
| genres | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.61088 | 1.282 | -2.3789 | 0.39711 | genres | metadata | shared_validation_selection |
| genres | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0149 | 5.2306 | 0.50281 | 1.1175 | genres | metadata | shared_validation_selection |
| genres | Extra Trees | Validation | High | target > 31.86 | 17042 | 310.36 | 3463.8 | 0.9801 | 14.893 | genres | metadata | shared_validation_selection |
| price_f2p | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58981 | 1.2012 | -1.9662 | 0.39172 | price_f2p | baseline | shared_validation_selection |
| price_f2p | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0118 | 5.4335 | 0.4635 | 1.1113 | price_f2p | baseline | shared_validation_selection |
| price_f2p | Extra Trees | Validation | High | target > 31.86 | 17042 | 272.94 | 2533.5 | 0.98935 | 14.786 | price_f2p | baseline | shared_validation_selection |
| price_f2p | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.59044 | 1.2301 | -2.1106 | 0.38957 | price_f2p | metadata | shared_validation_selection |
| price_f2p | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.01 | 5.4699 | 0.45629 | 1.1101 | price_f2p | metadata | shared_validation_selection |
| price_f2p | Extra Trees | Validation | High | target > 31.86 | 17042 | 270.99 | 2434.8 | 0.99017 | 14.773 | price_f2p | metadata | shared_validation_selection |
| categories | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.59158 | 1.2134 | -2.0271 | 0.3933 | categories | baseline | shared_validation_selection |
| categories | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0106 | 5.2932 | 0.49084 | 1.1159 | categories | baseline | shared_validation_selection |
| categories | Extra Trees | Validation | High | target > 31.86 | 17042 | 269.13 | 2532 | 0.98937 | 14.801 | categories | baseline | shared_validation_selection |
| categories | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.60204 | 1.2649 | -2.2894 | 0.38803 | categories | metadata | shared_validation_selection |
| categories | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0611 | 5.3503 | 0.47979 | 1.1529 | categories | metadata | shared_validation_selection |
| categories | Extra Trees | Validation | High | target > 31.86 | 17042 | 311.6 | 3242.4 | 0.98256 | 15.183 | categories | metadata | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58745 | 1.188 | -1.9015 | 0.39135 | genres_price_f2p_categories | baseline | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0109 | 5.3667 | 0.47661 | 1.1158 | genres_price_f2p_categories | baseline | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | High | target > 31.86 | 17042 | 273.06 | 2512 | 0.98953 | 14.831 | genres_price_f2p_categories | baseline | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.6086 | 1.2973 | -2.4602 | 0.3937 | genres_price_f2p_categories | metadata | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.073 | 5.6478 | 0.42033 | 1.1619 | genres_price_f2p_categories | metadata | shared_validation_selection |
| genres_price_f2p_categories | Extra Trees | Validation | High | target > 31.86 | 17042 | 313.87 | 3431.6 | 0.98047 | 15.194 | genres_price_f2p_categories | metadata | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58745 | 1.188 | -1.9015 | 0.39135 | all_useful_metadata | baseline | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0109 | 5.3667 | 0.47661 | 1.1158 | all_useful_metadata | baseline | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | High | target > 31.86 | 17042 | 273.06 | 2512 | 0.98953 | 14.831 | all_useful_metadata | baseline | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.60632 | 1.2492 | -2.2082 | 0.39817 | all_useful_metadata | metadata | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0624 | 5.4972 | 0.45084 | 1.1431 | all_useful_metadata | metadata | shared_validation_selection |
| all_useful_metadata | Extra Trees | Validation | High | target > 31.86 | 17042 | 306.73 | 3194.7 | 0.98307 | 15.338 | all_useful_metadata | metadata | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.58981 | 1.2012 | -1.9662 | 0.39172 | release_date_game_age | baseline | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 2.0118 | 5.4335 | 0.4635 | 1.1113 | release_date_game_age | baseline | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | High | target > 31.86 | 17042 | 272.94 | 2533.5 | 0.98935 | 14.786 | release_date_game_age | baseline | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | Low | target <= 3.93 | 6391 | 0.60104 | 1.2365 | -2.1435 | 0.39477 | release_date_game_age | metadata | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | Medium | 3.93 < target <= 31.86 | 19337 | 1.9976 | 5.1741 | 0.5135 | 1.1267 | release_date_game_age | metadata | shared_validation_selection |
| release_date_game_age | Extra Trees | Validation | High | target > 31.86 | 17042 | 285.99 | 2723.1 | 0.9877 | 14.656 | release_date_game_age | metadata | shared_validation_selection |

## Limitations

Metadata is from a current snapshot and may not represent values at historical
prediction dates. Tags are not included because they are high-cardinality,
changed over time, and not controlled in this experiment. Genres, categories,
platforms, price, and required age may still reflect post-launch or
unreliable current metadata. Release age is included only as a snapshot-derived
proxy and can not establish actual launch age.
