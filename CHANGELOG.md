# Changelog

## Unreleased

### Fixed

- `codebook()` and `parse_codebook_html` no longer turn a CDC page's title
  heading (for example "Smoking - Cigarette Use (P_SMQ)") into a bogus first
  variable such as `Smoking` or `alpha`; only anchored variable sections count.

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
