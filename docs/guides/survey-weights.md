# Survey Weights

NHANES uses a complex, multistage survey design with oversampling. Weighted
estimates use the sample weights so that results describe the U.S. civilian
non-institutionalized population; unweighted results do not.

## What NHANESPy Does

`nhanespy.add_pooled_weight` (also importable from `nhanespy.weights`) builds
one pooled weight for a frame that stacks several survey cycles. For each cycle
it picks the right weight variable and scales it by that cycle's share of the
pooled period.

```python
import nhanespy as nh

# `frame` stacks 2011-2012, 2013-2014, 2015-2016 and 2017-March 2020
# pre-pandemic rows, with an `nhanes_cycle_id` column and the DEMO weights.
frame, report = nh.add_pooled_weight(frame, "mec", return_report=True)
frame["WTMEC_POOLED"]   # the pooled MEC exam weight
report                  # per-cycle source weight, factor, and row counts
```

`kind="interview"` uses the interview weights and writes `WTINT_POOLED`;
`kind="mec"` (alias `"exam"`) uses the MEC exam weights and writes
`WTMEC_POOLED`. Use the
weight for the component collected on the fewest participants: if any analysis
variable comes from the MEC exam, use `"mec"`. Pass `name=` for another output
column and `cycle_column=` if the cycle column is not `nhanes_cycle_id`.

### Weight variables

| Cycles in the frame | Interview | MEC exam |
| --- | --- | --- |
| Any 2-year cycle from 2001-2002 on, or 1999-2000 alone | `WTINT2YR` | `WTMEC2YR` |
| 1999-2000 together with 2001-2002 | `WTINT4YR` | `WTMEC4YR` |
| 2017-March 2020 pre-pandemic (`P_DEMO`) | `WTINTPRP` | `WTMECPRP` |
| August 2021-August 2023 (package cycle `2021-2022`) | `WTINT2YR` | `WTMEC2YR` |

All of these are on the demographics file (`DEMO_*` or `P_DEMO`), so the frame
needs that table merged for every cycle.

### Scaling rule

Each weight is multiplied by the number of years it represents divided by the
total years pooled:

- 2-year cycles represent 2 years, so pooling only 2-year cycles from
  2001-2002 on divides each weight by the number of cycles.
- The 2017-March 2020 pre-pandemic weights represent 3.2 years. Pooling
  2015-2016 with 2017-March 2020 uses `2/5.2` and `3.2/5.2`. Pooling
  2011-2012 through 2017-March 2020 uses `2/9.2` for each 2-year cycle and
  `3.2/9.2` for the pre-pandemic rows.
- The 1999-2002 4-year weights represent 4 years. Pooling 1999-2004 uses
  `4/6` (CDC writes `2/3`) on `WTMEC4YR` and `2/6` on the 2003-2004
  `WTMEC2YR`.

### Checks

The helper raises a `ValueError` when:

- a cycle in the frame has no weight column, or that column is entirely
  missing, non-numeric, or negative for that cycle;
- 1999-2000 is pooled with later cycles without 2001-2002 (CDC requires the
  4-year weights, which only exist for 1999-2002, because 1999-2000 weights
  use the 1990 Census base);
- 2017-2018 is pooled with 2017-March 2020 pre-pandemic (the pre-pandemic
  files already contain the 2017-2018 participants);
- the frame contains a cycle CDC never released (`2019-2020`, `2023-2024`)
  or one without CDC weighting guidance for pooling (NNYFS);
- a row has no cycle id.

It warns when some rows have a missing weight (usually participants not in
`DEMO`; their pooled weight is missing too), and when August 2021-August 2023
is pooled with earlier cycles, which CDC generally does not recommend because
of the 1.5-year gap after March 2020.

A zero MEC weight is legitimate: the participant was interviewed but not
examined. Zeros are kept and counted in the report. NHANESPy's own XPT reader
returns these zeros as `0.0`; as a safeguard for frames loaded elsewhere, tiny
values such as `5.4e-79` (how some readers decode the SAS zero) are also
treated as zero.

Cycles do not have to be adjacent. If they are not (for example 2011-2012 with
2015-2016), the pooled weight describes the pooled periods, not the gap
between them.

## What NHANESPy Does Not Do

- **Subsample weights**: fasting (`WTSAF*`), dietary recall (`WTDR*`),
  environmental and other subsamples, and the 2021-2023 phlebotomy weight
  (`WTPH2YR`) are not handled. The same years-share scaling applies to them,
  but you have to build them yourself.
- **Variance estimation**: the pooled weight is not enough for standard
  errors. Use it with the design variables `SDMVSTRA` and `SDMVPSU` in
  survey-aware software (for example R `survey`, SAS `PROC SURVEY*`, or
  Python `samplics`).
- **Strata/PSU handling**: NHANESPy does not check or recode design variables.
- **Trend checks**: pooling assumes no trend over the combined period, and
  that the pooled variables were collected the same way in every cycle. CDC
  asks analysts to check both.

## Weighted Model Evaluation

`nhanespy.evaluation.binary_screening_metrics` (AUC, sensitivity,
specificity), `threshold_for_specificity`, and `threshold_for_sensitivity`
accept the pooled weight as `sample_weight`. They return weighted point
estimates only, with no design-based standard errors or confidence intervals.
They reject missing weights, so drop rows without a pooled weight first.

```python
from nhanespy.evaluation import (
    binary_screening_metrics,
    threshold_for_specificity,
)

frame = nh.add_pooled_weight(frame, "mec")
scored = frame.dropna(subset=["WTMEC_POOLED"])

cutoff = threshold_for_specificity(
    scored["diabetes"],
    scored["risk_score"],
    0.80,
    sample_weight=scored["WTMEC_POOLED"],
)
metrics = binary_screening_metrics(
    scored["diabetes"],
    scored["risk_score"],
    threshold=cutoff,
    sample_weight=scored["WTMEC_POOLED"],
)
```

Zero weights (participants not examined) are allowed and simply contribute
nothing.

## Sources

- NHANES Tutorials, Weighting Module, section "Constructing Weights for
  Combined NHANES Survey Cycles":
  <https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx>
- NHANES Analytic Guidance and Brief Overview for the 2017-March 2020
  Pre-pandemic Data Files:
  <https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/overviewbrief.aspx?Cycle=2017-2020>
- NHANES Analytic Guidance and Brief Overview for the August 2021-August 2023
  Data Files:
  <https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/overviewbrief.aspx?Cycle=2021-2023>
- NHANES Survey Methods and Analytic Guidelines:
  <https://wwwn.cdc.gov/nchs/nhanes/analyticguidelines.aspx>
