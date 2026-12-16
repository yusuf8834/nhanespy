# Changelog

## 0.5.1 (2026-12-16)

### Fixed

- An interrupted or failed download no longer leaves a partial file in the
  cache that later calls use as a complete table or page. Dropped connections
  are retried, and XPT files are streamed to disk. Partial files left by older
  versions are not detected; pass `overwrite=True` to replace one.
- `build_tabular_pipeline` accepts categorical columns that are all plain
  `bool`, and datetime or timedelta ones next to any other dtype. It also fits
  when every numeric or every categorical column is entirely missing; those
  columns are dropped with a warning.

## 0.5.0 (2026-12-16)

### Added

- `MetadataCatalog.get_variable` takes an optional `cycle`.

### Changed

- `validate_mapping_records`, and so cross-cycle builds and recipes, rejects an
  available mapping whose source table belongs to another cycle, such as
  `P_DEMO` mapped to 2017-2018. Its rows used to be labelled with the wrong
  cycle. A bare table name such as `DEMO` mapped to a later cycle warns.
- `search_public_tables` without `component` reads CDC's five component
  listings (five cached requests instead of one), because only those have
  descriptions. Matches are grouped by component.
- `download_xpt_file` and `cache_warmup_plan` reject ZIP archives,
  `ftp.cdc.gov` folders, and the multi-gigabyte files in CDC's
  `LargeDataFiles` folder (`PAXMIN_*`) instead of downloading them.

### Fixed

- `build_dataset(..., cycles=...)` finds a variable in the requested cycle when
  the catalog lists it in several cycles.
- `build_dataset` returns a variable requested twice in different case once, and
  requesting `SEQN` next to other variables no longer loads an extra table,
  which added rows to outer joins.
- `build_tabular_pipeline` treats `None`, `pd.NA`, and `pd.NaT` like `np.nan`.
  `None` in a categorical column used to become a category of its own and
  `pd.NA` made `fit` fail. Pipelines refitted on data with `None` categories
  produce different features: the spurious `_None` column is gone and those rows
  get the most frequent value. `build_native_tabular_pipeline` now also accepts
  `pd.NA` in numeric columns of object dtype.
- `build_tabular_pipeline` accepts `string` or text `category` columns together
  with `Int64` or `boolean` ones, as `DataFrame.convert_dtypes` returns.
- `nh.table("RXQ_DRUG")` and `nh.codebook("RXQ_DRUG")` use CDC's 1988 path
  instead of a 1999 path that does not exist.
- Public table manifests take `data_url` and `doc_url` from the links in CDC's
  listing. This corrects `PAXRAW_*`, `SPXRAW_*`, `PAX80_*`, `PAXLUX_*`,
  `PAXMIN_*`, and `RXQ_DRUG`. Loading one of these tables by name, other than
  `RXQ_DRUG`, now fails with an error that says what CDC publishes and where.
- Component manifests fill in `description`, so
  `search_public_tables("food security")` finds the `FSQ` tables.
- Public table manifests skip the three "All Years" rows, which are links to
  web pages and used to appear as a table named `ALL YEARS`.
- The `nh.get` examples in the quickstart and guides use 2017-2018, the cycle
  the built-in catalog covers; they used 2015-2016 and failed.

## 0.4.0 (2026-12-16)

### Added

- `nhanespy.ml.build_native_tabular_pipeline` builds a pipeline for models such
  as `HistGradientBoostingClassifier` that handle missing values and categories
  themselves: no imputation, scaling, or one-hot encoding.
- `nhanespy.select_cycles` and `nhanespy.cycle_mask` are now top-level exports
  (the `nhanespy.cycles` submodule path still works).

### Changed

- Dropped the unused `typing-extensions` runtime dependency.
- Rewrote the stale "Phase 6 / experimental" wording in the `nhanespy` and
  `nhanespy.cycles` module docstrings.

### Fixed

- `add_blood_pressure_averages` keeps the pulse or diastolic average of a row
  that has no valid systolic reading, and sets its method column, instead of
  returning missing values. Rows with a valid systolic reading do not change.
- `derive_oscillometric_blood_pressure_averages` (and the
  `oscillometric_blood_pressure` recipe feature) now falls back to the
  auscultatory columns per row instead of for the whole frame, so `BPX` rows
  in a frame that also has `BPXO` rows no longer get missing averages. The
  fallback averages also include the fourth reading and skip zero diastolic
  readings, which changes auscultatory averages (for example the 2017-2018
  `BPX_J` mean diastolic goes from 68.3 to 69.5 mm Hg). Averages of frames
  with only oscillometric readings do not change.
- `apply_missing_codes` and `clean` keep numeric columns numeric. A column in
  which a missing code was found used to become `object` with `pd.NA`; it is
  now `float64` with `NaN`, the same as `apply_special_codes`.
- `codebook()` and `parse_codebook_html` return CDC's table title as the table
  `description` (for example "Smoking - Cigarette Use" for `P_SMQ`) instead of
  "National Health and Nutrition Examination Survey" for every table.
- `manifest()` documents that its years come from CDC's listing, that the
  listing CDC served in April 2026 had wrong years for some tables, and that
  `overwrite=True` replaces a cached copy of it.
- Year filters on the table manifest use the real cycle years for rows without
  a years value: 2021-2023 for `_L` tables and 2017-2020 for `P_` tables.
- Download errors include the HTTP status. For a 404, the message says the
  table may not be published for that cycle or may be restricted.
- `build_dataset` with a catalog that lists a requested variable in two tables
  of the cycle now returns both copies as `NAME__TABLE` with a
  `SharedColumnWarning`, instead of silently reading only the last-listed
  table. The built-in catalog has no such variables.
- `validate_mapping_records` accepts two `SourceTableMapping` records of one
  family and cycle that name different tables, as it already did for variable
  mappings. Two records for the same table are still rejected.
- `normalize_cycle(2018.0)` now accepts whole-number floats and NumPy scalars,
  like `cycle_for_year`; a non-integral float such as `2018.5` raises
  `ValueError: Invalid NHANES survey year` (it used to say "Unknown NHANES
  cycle"). `cycle_mask` and `select_cycles` accept the same scalars.
- `calibration_by_confidence` raises `ValueError` when `y_true` and
  `probabilities` differ in length (a short `y_true` used to be scored as
  all-wrong for the missing rows). Evaluation label type hints now allow
  integer labels.

## 0.3.0 (2026-12-15)

### Fixed

- `codebook()` and `parse_codebook_html` no longer turn a CDC page's title
  heading (for example "Smoking - Cigarette Use (P_SMQ)") into a bogus first
  variable such as `Smoking` or `alpha`; only anchored variable sections count.
- Builds with a variable shared by four or more tables of a cycle (such as a
  lab subsample weight) no longer fail with a pandas `MergeError`, and a third
  copy no longer keeps the bare name.
- A failed within-cycle merge now follows `errors`: `"raise"` names the cycle
  and tables, `"ignore"` records `merge_error` diagnostics and drops that
  cycle. Merge diagnostics report the mapping's `required` flag.

### Changed

- Cycle definitions now match what CDC released. The `L` cycle is labelled
  `August 2021-August 2023` (end year 2023; the years 2021-2023 and the names
  `"2021-2023"` and `"08/2021-08/2023"` resolve to it); its `cycle_id` stays
  `"2021-2022"`. The `2019-2020` (`K`) and `2023-2024` (`M`) cycles, which
  CDC never released, are removed: the years 2019, 2020, and 2024, those
  labels, and those suffixes now raise a `ValueError` that names the cycle to
  use instead. `normalize_cycle` and `cycle_for_year` raise `TypeError` for
  booleans and a clear `ValueError` for non-ASCII digits and fractional years.
- A variable found in two tables of one cycle (for example `RHD018` in `MCQ`
  and `RHQ`) is now kept once per table as `NAME__FAMILY` (`RHD018__MCQ`) in
  cross-cycle builds and as `NAME__TABLE` in `build_participant_table`,
  instead of pandas' `NAME_x`/`NAME_y`. A `SharedColumnWarning` and the merge
  diagnostics name the renames. Builds without shared variables are
  unchanged.

## 0.2.0 (2026-12-12)

Fixes and features from the first round of user-reported issues.

### Fixed

- Zero values that NHANES XPT files encode as about `5.4e-79` (for example
  zero exam weights) now load as `0.0` (#2).
- `build_cross_cycle_participant_table` skips tables CDC never published for a
  cycle (for example `BPXO_I`, `P_BPX`) with a `table_unavailable` diagnostic
  and one `UnpublishedTableWarning`; other failures still raise (#3).
- Codebook variable names match DataFrame columns regardless of case
  (`MCQ300c` vs `MCQ300C`), and `clean()` warns instead of silently doing
  nothing for columns it has no metadata for (#5).
- The blood-pressure pulse fallback uses `BPXPLS` (pulse rate), not `BPXPULS`
  (regular/irregular code) (#3).
- Downloads no longer retry HTTP 4xx responses (except 408 and 429).
- The package imports on Python 3.10 again.

### Added

- `nhanespy.evaluation.binary_screening_metrics`, `threshold_for_specificity`,
  and `threshold_for_sensitivity`: AUC, sensitivity, and specificity with an
  optional `sample_weight` (#1).
- `nhanespy.add_pooled_weight`: one pooled interview or exam weight for a
  frame that stacks several cycles, following CDC guidance (#6).
- `nhanespy.apply_special_codes(df, table_name=...)` and
  `nhanespy.apply_special_codes_by_source(result)`: set codebook-defined
  refused/don't-know codes to missing, for one table or a whole cross-cycle
  build (#5).
- `nhanespy.cycles.select_cycles` and `cycle_mask`: select rows by any name a
  cycle goes by, such as `"2017-2020"` (#4).
- `nhanespy.features.add_blood_pressure_averages`: one systolic, diastolic,
  and pulse average across the auscultatory and oscillometric tables, with a
  device column (#3).
- Cross-cycle build results record which columns each source table
  contributed (`sources["columns"]`, `sources["source_columns"]`).

## 0.1.0 (2026-07-06)

Initial public release.
