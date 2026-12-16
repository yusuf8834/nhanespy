# Cross-Cycle Trends

This guide describes the package direction for multi-cycle trend work and the
current practical approach.

## Current State

`nhanespy.dataset.build_cross_cycle_participant_table` builds a repeated
cross-sectional participant table across cycles. You give it cycles and
cycle-neutral table families. For each cycle it loads one table per family
(`BPX` becomes `BPX_I` for 2015-2016 and `P_BPX` for 2017-March 2020),
rejects tables without exactly one row per `SEQN`, merges the tables of that
cycle on `SEQN`, adds the cycle columns described below, and stacks the
cycles. It returns a `CrossCycleBuildResult` with:

- `data`: the combined participant table
- `diagnostics`: one row per table and stage (`load`, `merge`) with a
  `status` such as `loaded`, `merged`, `load_error`, `key_error`,
  `merge_error`, or `table_unavailable`, and an `action` such as `loaded` or
  `skipped`
- `sources`: provenance for every table that was loaded and merged,
  including the `columns` of `data` it contributed and their
  `source_columns` names in the table
- `mappings`: the table mappings the build used

### Variables found in two tables of one cycle

A few variables appear in more than one table of the same cycle. Among the
common questionnaire and exam families, `RHD018` (month of first menstrual
period) is in both `MCQ` and `RHQ` in 2017-2018 and 2017-March 2020. Among
laboratory tables, subsample weights (`WTSAPRP`, `WTSAFPRP`), urinary
creatinine (`URXUCR`), and fasting times (`PHAFSTHR`, `PHAFSTMN`) are
repeated in several tables. The builder keeps every copy and names it
`NAME__FAMILY`:

```python
result = build_cross_cycle_participant_table(
    cycles=["2017-2020"],
    source_families=["DEMO", "MCQ", "RHQ"],
)
# SharedColumnWarning: Variable(s) found in more than one table of a cycle
# were kept once per table as NAME__FAMILY: RHD018 (MCQ, RHQ). ...
result.data[["RHD018__MCQ", "RHD018__RHQ"]]
```

The copies are not compared or combined. Weight and creatinine copies are
usually identical, but the two `RHD018` copies are filled for different
participants, so dropping either one would lose data. If the copies mean the
same thing, combine them yourself, for example
`data["RHD018__RHQ"].combine_first(data["RHD018__MCQ"])`. A variable renamed
in one cycle is renamed in every cycle of the build, so each family's copy
keeps one column across cycles. The `merge` diagnostics rows list the
renames in `message`, and `sources` maps each renamed column back to its
name in the table (`source_columns`), which
`apply_special_codes_by_source` uses to clean each copy with its own table's
codebook. NHANESPy 0.2.0 and earlier named the copies `RHD018_x` and
`RHD018_y`.

If a cycle's tables cannot be merged (for example `SEQN` is numeric in one
table and text in another), `errors="raise"` (the default) raises a
`ValueError` naming the cycle and the tables. With `errors="ignore"`, that
cycle is left out of `data` and `sources`, and each of its tables gets a
`merge` diagnostics row with status `merge_error` and action `skipped`.

### Example: blood pressure across a device change

NHANES measured blood pressure with a mercury sphygmomanometer (`BPX`
tables) through 2017-2018 and with an oscillometric device (`BPXO`) from
2017-2018 on. Request both families and the builder takes whichever exists in
each cycle:

```python
from nhanespy.dataset import build_cross_cycle_participant_table
from nhanespy.features import add_blood_pressure_averages

result = build_cross_cycle_participant_table(
    cycles=["2015-2016", "2017-2020"],
    source_families=["DEMO", "BPX", "BPXO"],
)
# UnpublishedTableWarning: Skipped 2 NHANES table(s) that CDC did not publish
# for the requested cycle: BPXO_I (2015-2016), P_BPX (2017-March 2020
# pre-pandemic). See result.diagnostics.

result.diagnostics.query("action == 'skipped'")[
    ["source_table", "cycle_label", "status"]
]
#   source_table                   cycle_label             status
# 2       BPXO_I                     2015-2016  table_unavailable
# 6        P_BPX  2017-March 2020 pre-pandemic  table_unavailable

bp = add_blood_pressure_averages(result.data)
bp.groupby(["nhanes_cycle_id", "BP_METHOD"])[
    ["BP_SYSTOLIC_AVG", "BP_DIASTOLIC_AVG", "BP_PULSE_AVG"]
].mean().round(1)
#                                      BP_SYSTOLIC_AVG  BP_DIASTOLIC_AVG  BP_PULSE_AVG
# nhanes_cycle_id       BP_METHOD
# 2015-2016             auscultatory             120.4              66.6          74.6
# prepandemic-2017-2020 oscillometric            119.8              71.6          71.9
```

The means are unweighted, for illustration only. `add_blood_pressure_averages`
puts the average systolic, diastolic, and pulse from either device into one
set of columns and records the device in `BP_METHOD`. It treats zero readings
as missing. When a 2017-2018 participant has readings from both devices, the
oscillometric readings are used by default (`prefer="auscultatory"` switches
this). The two devices do not measure identically and no correction is
applied; see the function docstring for the NCHS comparison study.

### Refused and don't-know codes

Questionnaire columns hold refused and don't-know answers as numbers that
differ by variable, and sometimes by cycle (`MCQ206` uses 777/999 in
2013-2014 and 77777/99999 in 2015-2016). `apply_special_codes_by_source`
cleans the whole result in one call: it applies each source table's CDC
codebook only to that table's columns in that table's cycle, using the
`columns` that `result.sources` records for every table. Tables skipped as
never published have no `sources` row and need no codebook. See
[Raw vs Cleaned Data](../concepts/raw-vs-cleaned.md) for which codes count as
missing and how failures are handled.

```python
import pandas as pd

from nhanespy.cleaning import apply_special_codes_by_source

result = build_cross_cycle_participant_table(
    cycles=["2011-2012", "2013-2014", "2015-2016", "2017-2020"],
    source_families=["DEMO", "MCQ", "PAQ", "BPQ", "RHQ", "SMQ", "DIQ"],
)
data, report = apply_special_codes_by_source(result, return_report=True)

pd.DataFrame({
    "before": result.data["MCQ300C"].value_counts(dropna=False),
    "after": data["MCQ300C"].value_counts(dropna=False),
}).fillna(0).astype(int)
#          before  after
# MCQ300C
# 1.0       11333  11333
# 2.0       14483  14483
# 7.0           5      0
# 9.0         458      0
# NaN       19183  19646
```

### Tables that were never published

Not every family exists in every cycle. When a table fails to load, the
builder checks whether CDC published it:

- A table missing from the CDC public table manifest for that cycle (or
  listed as withdrawn) is skipped. Its diagnostics row gets status
  `table_unavailable` (or `withdrawn`) and action `skipped`, and one
  `UnpublishedTableWarning` names every skipped table.
- Any other failure, such as a network error or a broken file, still raises
  with the default `errors="raise"`. `errors="ignore"` records it as
  `load_error` and continues.
- A family that is unpublished in every requested cycle raises, because that
  usually means a misspelled family name.
- If the manifest itself cannot be fetched, the original load error is
  handled as if there were no check.

The `published_tables` argument controls the check:

- `"auto"` (default): download the CDC manifest the first time a table fails.
  This happens only with the default CDC loader. A custom `table_loader`
  (such as a dict of DataFrames) keeps plain load errors.
- a list of table names or the records from `nhanespy.manifest()`: use that
  list with any loader, without network access.
- `None`: no check; every load failure is handled by `errors`.

## Planned

Cycle helpers (`nhanespy.cycles`), the builder above, harmonized derived
features (`nhanespy.features`, such as `add_blood_pressure_averages`), and
pooled survey weights (`nhanespy.add_pooled_weight`) are available now. Not
yet implemented:

- repeated cross-sectional trend exports
- experimental pseudo-longitudinal cohort builders

## Important Caveat

Cross-cycle NHANES trend datasets are usually repeated cross-sectional, not
true longitudinal data. Any future package support should preserve that
distinction in both API naming and documentation.


## Cycle Names: `cycle_id` vs `label`

`build_cross_cycle_participant_table` accepts a cycle in many spellings (a
year, a table suffix such as `"J"`, a label such as `"2017-2018"`, or
`"2017-2020"` / `"P"` for the pre-pandemic file). The output always uses one
canonical record per cycle, so the value you passed in is **not** necessarily
what appears in the data:

| You pass | `nhanes_cycle_id` | `nhanes_cycle_label` |
| --- | --- | --- |
| `2017`, `"J"`, `"2017-2018"` | `2017-2018` | `2017-2018` |
| `"2017-2020"`, `"P"`, `"2017-March 2020"` | `prepandemic-2017-2020` | `2017-March 2020 pre-pandemic` |
| `2021`-`2023`, `"L"`, `"2021-2023"`, `"2021-2022"` | `2021-2022` | `August 2021-August 2023` |
| `"Y"`, `"nnyfs"` | `nnyfs-2012` | `NNYFS 2012` |

- `nhanes_cycle_id` is the stable, machine-readable key. Use it for filtering,
  grouping, and joins.
- `nhanes_cycle_label` is for display (plot titles, tables). Its wording can
  differ from the ID and should not be parsed.
- The `L` cycle is CDC's August 2021-August 2023 cycle. Its ID stays
  `2021-2022`, the name earlier NHANESPy versions used, so stored IDs keep
  working.
- CDC never released 2019-2020 (`K`) or 2023-2024 (`M`) as cycles. The years
  2019, 2020, and 2024, the labels `"2019-2020"` and `"2023-2024"`, and the
  suffixes `"K"` and `"M"` raise a `ValueError` that names the cycle to use
  instead: the 2019-March 2020 data are only in the pre-pandemic `P_` files.

Do not compare the column to the string you passed in
(`data["nhanes_cycle_id"] == "2017-2020"` matches nothing), and do not
substring-match (`str.contains("2017")` also matches `2017-2018`). Use the
helpers `nhanespy.select_cycles` and `nhanespy.cycle_mask`, which normalize
every name before comparing:

```python
import nhanespy as nh

pre = nh.select_cycles(result.data, "2017-2020")           # one cycle, any alias
some = nh.select_cycles(result.data, ["P", 2005])          # several cycles
mask = nh.cycle_mask(result.data["nhanes_cycle_id"], "P")  # boolean Series
```

Both are also importable from `nhanespy.cycles`, along with the rest of the
cycle and table-name helpers.

An unrecognized name raises `ValueError` rather than returning zero rows.

A bare year selects a two-year continuous cycle: `2017` means `2017-2018`,
never the pre-pandemic file, even though 2017-2020 overlaps it. The
pre-pandemic cycle covers roughly 3.2 years, not two, which matters when
pooling survey weights across cycles.
