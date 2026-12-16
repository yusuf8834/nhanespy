# Changelog

## Unreleased

### Added

- `nhanespy.select_cycles` and `nhanespy.cycle_mask` are now top-level exports
  (the `nhanespy.cycles` submodule path still works).

### Changed

- Dropped the unused `typing-extensions` runtime dependency.
- Rewrote the stale "Phase 6 / experimental" wording in the `nhanespy` and
  `nhanespy.cycles` module docstrings.

### Fixed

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
