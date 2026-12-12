"""Combine NHANES survey weights across pooled survey cycles.

NHANES releases one full-sample interview weight and one MEC exam weight per
survey cycle, on the demographics (``DEMO``) file. When several cycles are
concatenated into one analysis frame, the per-cycle weights have to be
replaced by a single pooled weight so that weighted estimates describe the
population at the midpoint of the combined period. This module builds that
pooled weight following CDC/NCHS guidance.

Only the full-sample interview and MEC exam weights are handled. Subsample
weights, variance estimation, and strata/PSU handling are out of scope.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from nhanespy.cycles import NHANESCycle, normalize_cycle

WeightKind = Literal["interview", "mec", "exam"]

#: Absolute values below this are treated as zero. NHANESPy's own XPT reader
#: returns 0.0, but frames loaded elsewhere (or by older versions) can hold
#: about 5.4e-79 for the SAS zero. Matches :func:`nhanespy.apply_special_codes`.
_TINY_ZERO_TOLERANCE = 1e-70

_TWO_YEAR_WEIGHTS = {"interview": "WTINT2YR", "mec": "WTMEC2YR"}
_FOUR_YEAR_WEIGHTS = {"interview": "WTINT4YR", "mec": "WTMEC4YR"}
_PREPANDEMIC_WEIGHTS = {"interview": "WTINTPRP", "mec": "WTMECPRP"}
_DEFAULT_NAMES = {"interview": "WTINT_POOLED", "mec": "WTMEC_POOLED"}
_KIND_ALIASES = {"exam": "mec"}

# Years of data collection represented by each supported cycle's weights.
# 2017-March 2020 pre-pandemic files represent 3.2 years (CDC pre-pandemic
# analytic guidance); every other supported cycle represents 2 years.
_CYCLE_YEARS: dict[str, float] = {
    "1999-2000": 2.0,
    "2001-2002": 2.0,
    "2003-2004": 2.0,
    "2005-2006": 2.0,
    "2007-2008": 2.0,
    "2009-2010": 2.0,
    "2011-2012": 2.0,
    "2013-2014": 2.0,
    "2015-2016": 2.0,
    "2017-2018": 2.0,
    "prepandemic-2017-2020": 3.2,
    # Package cycle "2021-2022" (suffix L) is CDC's August 2021-August 2023
    # cycle, which "represents a two-year data collection period".
    "2021-2022": 2.0,
}

_UNSUPPORTED_REASONS: dict[str, str] = {
    "2019-2020": (
        "the 2019-March 2020 data are not nationally representative and CDC "
        "provides no survey weights for them alone; use the 2017-March 2020 "
        "pre-pandemic files ('prepandemic-2017-2020') instead"
    ),
    "2023-2024": (
        "NHANESPy has no CDC weighting guidance for this cycle"
    ),
    "nnyfs-2012": (
        "the NHANES National Youth Fitness Survey is a separate survey with "
        "its own weights and cannot be pooled with NHANES cycles"
    ),
}

_REPORT_COLUMNS = (
    "cycle_id",
    "cycle_label",
    "source_weight",
    "weight_years",
    "total_years",
    "factor",
    "rows",
    "positive",
    "zero",
    "missing",
)


@dataclass(frozen=True, slots=True)
class _CyclePlan:
    cycle: NHANESCycle
    source_weight: str
    weight_years: float


def add_pooled_weight(
    frame: pd.DataFrame,
    kind: WeightKind,
    *,
    name: str | None = None,
    cycle_column: str = "nhanes_cycle_id",
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Add a pooled interview or MEC exam weight for a multi-cycle frame.

    For each cycle in ``frame``, the helper picks the CDC weight variable for
    the requested ``kind`` and multiplies it by the share of the pooled period
    that the weight represents. Rows from a single cycle get a factor of 1.

    Parameters
    ----------
    frame
        Repeated cross-sectional frame with one row per participant per cycle,
        such as the ``data`` of
        :func:`nhanespy.dataset.build_cross_cycle_participant_table`. It must
        contain ``cycle_column`` and the weight columns listed in Notes for
        every cycle present.
    kind
        ``"interview"`` for the full-sample interview weight (``WTINT*``) or
        ``"mec"`` for the full-sample MEC exam weight (``WTMEC*``);
        ``"exam"`` is accepted as an alias of ``"mec"``. Use the weight for
        the component collected on the fewest participants: if any analysis
        variable comes from the MEC exam, use ``"mec"``.
    name
        Output column name. Defaults to ``"WTINT_POOLED"`` or
        ``"WTMEC_POOLED"``. An existing column with this name is replaced.
    cycle_column
        Column holding cycle identifiers. Values are resolved with
        :func:`nhanespy.cycles.normalize_cycle`, so cycle ids such as
        ``"2015-2016"`` and ``"prepandemic-2017-2020"`` are accepted.
    return_report
        If ``True``, also return a per-cycle report.

    Returns
    -------
    pandas.DataFrame or tuple of pandas.DataFrame
        Copy of ``frame`` with the pooled weight column added. With
        ``return_report=True``, ``(frame, report)`` where ``report`` has one
        row per cycle with columns ``cycle_id``, ``cycle_label``,
        ``source_weight``, ``weight_years`` (years represented by the source
        weight), ``total_years`` (length of the pooled period), ``factor``,
        ``rows``, ``positive``, ``zero``, and ``missing`` (row counts by
        source weight value).

    Raises
    ------
    ValueError
        If ``kind`` is invalid; ``cycle_column`` is absent or has missing
        values; a cycle is unknown or not supported (2019-2020, 2023-2024,
        NNYFS); 2017-2018 is pooled with 2017-March 2020 pre-pandemic;
        1999-2000 is pooled with later cycles without 2001-2002; a needed
        weight column is absent, non-numeric, negative, or entirely missing
        for a cycle; or ``name`` would overwrite a source weight column.

    Warns
    -----
    UserWarning
        If some rows have a missing source weight (their pooled weight is
        missing too), or if the August 2021-August 2023 cycle (package id
        ``"2021-2022"``) is pooled with other cycles, which CDC generally
        does not recommend.

    Notes
    -----
    Weight variables used, all from the ``DEMO`` / ``P_DEMO`` files
    (``"interview"`` / ``"mec"``):

    * 2-year cycles from 2001-2002 on, and 1999-2000 on its own:
      ``WTINT2YR`` / ``WTMEC2YR``.
    * 1999-2000 and 2001-2002 when both are pooled: ``WTINT4YR`` /
      ``WTMEC4YR``.
    * 2017-March 2020 pre-pandemic: ``WTINTPRP`` / ``WTMECPRP``.
    * August 2021-August 2023 (package id ``"2021-2022"``): ``WTINT2YR`` /
      ``WTMEC2YR``.

    Rules, from the NHANES Weighting tutorial ("Constructing Weights for
    Combined NHANES Survey Cycles") and the 2017-March 2020 pre-pandemic
    analytic guidance:

    * Each weight is multiplied by the years it represents divided by the
      total years pooled. For 2-year cycles from 2001-2002 on this is
      ``1 / number_of_cycles``. The pre-pandemic weights represent 3.2 years,
      so pooling 2015-2016 with 2017-March 2020 uses ``2/5.2`` and
      ``3.2/5.2``; pooling 2011-2012 through 2017-March 2020 uses ``2/9.2``
      and ``3.2/9.2``.
    * 1999-2000 weights use the 1990 Census population base and later weights
      use the 2000 Census base, so when 1999-2000 is pooled with 2001-2002 the
      4-year weights (``WTINT4YR``/``WTMEC4YR``) must be used. They represent
      4 years, so pooling 1999-2004 uses ``4/6 * WTMEC4YR`` (CDC: ``2/3``) and
      ``2/6 * WTMEC2YR``. CDC gives no rule for pooling 1999-2000 with later
      cycles without 2001-2002, so that is rejected.
    * The pre-pandemic files contain the full 2017-2018 sample plus the
      2019-March 2020 data, so 2017-2018 and 2017-March 2020 cannot be pooled.
      The partial 2019-2020 cycle has no weights of its own.
    * CDC generally does not recommend pooling August 2021-August 2023 with
      earlier cycles because of the 1.5-year gap; it is allowed with a
      warning and treated as a 2-year cycle.
    * Cycles do not have to be adjacent. If they are not (for example
      2011-2012 with 2015-2016), the pooled weight describes the population
      over the pooled periods only, not over the gap between them.

    A zero MEC weight is legitimate: it marks a participant who was
    interviewed but not examined. Zeros are kept and counted in the report.
    NHANESPy's own XPT reader returns these zeros as ``0.0``. As a safeguard
    for frames loaded elsewhere, values below ``1e-70`` in absolute size
    (some readers decode the SAS zero as about ``5.4e-79``) are also treated
    as zero and written as ``0.0`` in the pooled column; the source weight
    columns are left unchanged.

    Out of scope: subsample weights (fasting ``WTSAF*``, dietary ``WTDR*``,
    environmental and other subsamples, 2021-2023 phlebotomy ``WTPH2YR``),
    variance estimation, and strata/PSU (``SDMVSTRA``/``SDMVPSU``) handling.
    The pooled weight still has to be used with the design variables in
    survey-aware software for valid standard errors.

    References
    ----------
    * NHANES Tutorials, Weighting Module:
      https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx
    * NHANES Analytic Guidance and Brief Overview for the 2017-March 2020
      Pre-pandemic Data Files:
      https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/overviewbrief.aspx?Cycle=2017-2020
    * NHANES Analytic Guidance and Brief Overview for the August
      2021-August 2023 Data Files:
      https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/overviewbrief.aspx?Cycle=2021-2023
    * NHANES Survey Methods and Analytic Guidelines:
      https://wwwn.cdc.gov/nchs/nhanes/analyticguidelines.aspx

    Examples
    --------
    >>> import pandas as pd
    >>> from nhanespy.weights import add_pooled_weight
    >>> frame = pd.DataFrame(
    ...     {
    ...         "nhanes_cycle_id": ["2015-2016", "prepandemic-2017-2020"],
    ...         "WTMEC2YR": [52000.0, None],
    ...         "WTMECPRP": [None, 78000.0],
    ...     }
    ... )
    >>> add_pooled_weight(frame, "mec")["WTMEC_POOLED"].round(1).tolist()
    [20000.0, 48000.0]
    """

    kind = _KIND_ALIASES.get(kind, kind)
    if kind not in _TWO_YEAR_WEIGHTS:
        raise ValueError(
            f"kind must be 'interview' or 'mec' (alias 'exam'), not {kind!r}"
        )
    output = name if name is not None else _DEFAULT_NAMES[kind]
    if cycle_column not in frame.columns:
        raise ValueError(
            f"Cycle column {cycle_column!r} is not in the frame; pass "
            "cycle_column= to name the column that identifies NHANES cycles"
        )

    raw_cycles = frame[cycle_column]
    missing_cycle = int(raw_cycles.isna().sum())
    if missing_cycle:
        raise ValueError(
            f"{missing_cycle} row(s) have no value in {cycle_column!r}; every "
            "row needs a cycle to receive a pooled weight"
        )

    masks = _cycle_masks(raw_cycles)
    if not masks:
        raise ValueError("The frame has no rows to weight")
    plans = _plan_cycles(masks, kind)

    source_columns = {plan.source_weight for plan in plans}
    if output in source_columns:
        raise ValueError(
            f"Output column {output!r} is a source weight used by this pooling; "
            "choose another name"
        )

    total_years = sum(_CYCLE_YEARS[cycle_id] for cycle_id in masks)
    result = frame.copy()
    pooled = pd.Series(float("nan"), index=frame.index, dtype="float64")
    report_rows: list[dict[str, object]] = []

    for plan in plans:
        mask = masks[plan.cycle.cycle_id]
        values = _cycle_weight_values(frame, plan, mask)
        factor = plan.weight_years / total_years
        pooled[mask.to_numpy()] = (values * factor).to_numpy()
        report_rows.append(
            {
                "cycle_id": plan.cycle.cycle_id,
                "cycle_label": plan.cycle.label,
                "source_weight": plan.source_weight,
                "weight_years": plan.weight_years,
                "total_years": total_years,
                "factor": factor,
                "rows": int(mask.sum()),
                "positive": int(values.gt(0).sum()),
                "zero": int(values.eq(0).sum()),
                "missing": int(values.isna().sum()),
            }
        )

    result[output] = pooled
    report = pd.DataFrame(report_rows, columns=list(_REPORT_COLUMNS))

    missing_rows = report.loc[report["missing"] > 0]
    if not missing_rows.empty:
        detail = ", ".join(
            f"{row.cycle_id}: {row.missing} ({row.source_weight})"
            for row in missing_rows.itertuples()
        )
        warnings.warn(
            f"{int(missing_rows['missing'].sum())} row(s) have a missing source "
            f"weight and get a missing {output}: {detail}. These rows are "
            "usually participants absent from the DEMO table.",
            UserWarning,
            stacklevel=2,
        )

    if return_report:
        return result, report
    return result


def _cycle_masks(raw_cycles: pd.Series) -> dict[str, pd.Series]:
    """Map each cycle id to a row mask, ordered by survey cycle."""

    masks: dict[str, pd.Series] = {}
    cycles: dict[str, NHANESCycle] = {}
    for raw in pd.unique(raw_cycles):
        try:
            cycle = normalize_cycle(str(raw))
        except ValueError as exc:
            raise ValueError(f"Unknown NHANES cycle {raw!r} in the frame") from exc
        mask = raw_cycles == raw
        if cycle.cycle_id in masks:
            masks[cycle.cycle_id] = masks[cycle.cycle_id] | mask
        else:
            masks[cycle.cycle_id] = mask
        cycles[cycle.cycle_id] = cycle

    order = {cycle_id: index for index, cycle_id in enumerate(_CYCLE_YEARS)}
    for cycle_id, cycle in cycles.items():
        if cycle_id not in order:
            reason = _UNSUPPORTED_REASONS.get(
                cycle_id, "NHANESPy has no CDC weighting guidance for this cycle"
            )
            raise ValueError(
                f"Cannot build pooled weights for cycle {cycle.label!r}: {reason}"
            )
    return dict(sorted(masks.items(), key=lambda item: order[item[0]]))


def _plan_cycles(masks: dict[str, pd.Series], kind: WeightKind) -> list[_CyclePlan]:
    """Choose the source weight and years represented for each cycle."""

    cycle_ids = set(masks)
    if {"2017-2018", "prepandemic-2017-2020"} <= cycle_ids:
        raise ValueError(
            "Cannot pool 2017-2018 with 2017-March 2020 pre-pandemic: the "
            "pre-pandemic files already contain the 2017-2018 participants. "
            "Keep one of the two."
        )
    use_four_year = {"1999-2000", "2001-2002"} <= cycle_ids
    if "1999-2000" in cycle_ids and len(cycle_ids) > 1 and not use_four_year:
        raise ValueError(
            "1999-2000 can only be pooled with later cycles together with "
            "2001-2002, using the 4-year weights (WTINT4YR/WTMEC4YR). 1999-2000 "
            "2-year weights use the 1990 Census base and are not comparable "
            "with later cycles."
        )
    if "2021-2022" in cycle_ids and len(cycle_ids) > 1:
        warnings.warn(
            "CDC generally does not recommend pooling August 2021-August 2023 "
            "(package cycle '2021-2022') with earlier cycles because of the "
            "1.5-year gap after March 2020. Its weights are scaled as a 2-year "
            "cycle.",
            UserWarning,
            stacklevel=3,
        )

    plans: list[_CyclePlan] = []
    for cycle_id in masks:
        cycle = normalize_cycle(cycle_id)
        if use_four_year and cycle_id in {"1999-2000", "2001-2002"}:
            # The 4-year weight represents 1999-2002 as a whole.
            plans.append(_CyclePlan(cycle, _FOUR_YEAR_WEIGHTS[kind], 4.0))
        elif cycle_id == "prepandemic-2017-2020":
            plans.append(
                _CyclePlan(cycle, _PREPANDEMIC_WEIGHTS[kind], _CYCLE_YEARS[cycle_id])
            )
        else:
            plans.append(
                _CyclePlan(cycle, _TWO_YEAR_WEIGHTS[kind], _CYCLE_YEARS[cycle_id])
            )
    return plans


def _cycle_weight_values(
    frame: pd.DataFrame,
    plan: _CyclePlan,
    mask: pd.Series,
) -> pd.Series:
    """Return validated source weights for one cycle, with tiny zeros as 0."""

    column = plan.source_weight
    label = plan.cycle.label
    if column not in frame.columns:
        raise ValueError(
            f"Cycle {label!r} needs weight column {column!r}, which is not in "
            "the frame. Include it from the cycle's DEMO table."
        )
    try:
        values = pd.to_numeric(frame.loc[mask, column], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Weight column {column!r} is not numeric") from exc
    values = values.astype("float64")
    values = values.mask(values.abs().lt(_TINY_ZERO_TOLERANCE), 0.0)
    if values.isna().all():
        raise ValueError(
            f"Weight column {column!r} is entirely missing for cycle {label!r}. "
            "Check that the cycle's DEMO table was merged."
        )
    if values.lt(0).any():
        raise ValueError(
            f"Weight column {column!r} has negative values for cycle {label!r}"
        )
    return values


__all__ = ["add_pooled_weight"]
