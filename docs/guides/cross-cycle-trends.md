# Cross-Cycle Trends

This guide describes the package direction for multi-cycle trend work and the
current practical approach.

## Current State

NHANESPy already supports raw loading of public tables across many cycles.
However, the higher-level metadata-backed builder is still one-cycle only.

That means the current practical route for trend work is:

1. load raw public tables cycle by cycle
2. apply careful, documented variable mappings
3. merge only tables that are safe at the person level
4. document fallback variables and cross-cycle caveats

## Planned Package Direction

Phase 2.7 introduces the package direction for:

- reusable cycle helpers
- safe multi-cycle builders
- harmonized derived features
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
| `"Y"`, `"nnyfs"` | `nnyfs-2012` | `NNYFS 2012` |

- `nhanes_cycle_id` is the stable, machine-readable key. Use it for filtering,
  grouping, and joins.
- `nhanes_cycle_label` is for display (plot titles, tables). Its wording can
  differ from the ID and should not be parsed.

Do not compare the column to the string you passed in
(`data["nhanes_cycle_id"] == "2017-2020"` matches nothing), and do not
substring-match (`str.contains("2017")` also matches `2017-2018`). Use the
helpers in `nhanespy.cycles`, which normalize every name before comparing:

```python
from nhanespy.cycles import cycle_mask, select_cycles

pre = select_cycles(result.data, "2017-2020")           # one cycle, any alias
some = select_cycles(result.data, ["P", 2005])          # several cycles
mask = cycle_mask(result.data["nhanes_cycle_id"], "P")  # boolean Series
```

An unrecognized name raises `ValueError` rather than returning zero rows.

A bare year selects a two-year continuous cycle: `2017` means `2017-2018`,
never the pre-pandemic file, even though 2017-2020 overlaps it. The
pre-pandemic cycle covers roughly 3.2 years, not two, which matters when
pooling survey weights across cycles.
