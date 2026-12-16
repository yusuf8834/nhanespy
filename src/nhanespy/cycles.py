"""Survey cycles, table-name suffixes, and cycle selection for NHANES.

This module is the single place that knows which NHANES cycle a year, label,
table suffix, or table name belongs to. :func:`normalize_cycle` turns any
accepted spelling into one :class:`NHANESCycle` record; :func:`cycle_for_year`,
:func:`cycle_for_suffix`, and :func:`parse_table_name` resolve years, suffixes,
and table names; :func:`table_name_for_cycle` goes the other way; and
:func:`select_cycles` and :func:`cycle_mask` filter cross-cycle data by cycle
whatever spelling the caller uses. The last two are also available as
``nhanespy.select_cycles`` and ``nhanespy.cycle_mask``; everything else is
imported from ``nhanespy.cycles``.

The behavior follows the local R ``nhanesA`` reference for NHANES-specific
edge cases, especially ``nhanes_constants.R`` and
``nhanes_internal_functions.R``:

* odd and even years map to the same two-year continuous NHANES cycle;
* most continuous tables use a suffix such as ``_J`` for 2017-2018;
* suffix ``_L`` is CDC's August 2021-August 2023 cycle; R ``nhanesA`` lists
  ``K`` (2019-2020) and ``M`` (2023-2024) too, but CDC never released public
  tables for either, so they are rejected with an explanatory error;
* 1999-2000 public tables commonly have no suffix;
* pre-pandemic tables use the ``P_`` prefix;
* NNYFS tables use the ``Y_`` prefix;
* a few historical anomaly tables need explicit year handling.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

CycleKind = Literal["continuous", "prepandemic", "nnyfs"]


@dataclass(frozen=True, slots=True)
class NHANESCycle:
    """Describe an NHANES survey cycle.

    Parameters
    ----------
    cycle_id
        Stable cycle identifier for package records.
    label
        Human-readable cycle label, such as ``"2017-2018"``.
    start_year
        First survey year represented by the cycle.
    end_year
        Last survey year represented by the cycle.
    suffix
        Table suffix or special prefix marker. Continuous cycles use letters
        such as ``"J"``. Pre-pandemic and NNYFS use ``"P"`` and ``"Y"``.
    kind
        Cycle kind: ``"continuous"``, ``"prepandemic"``, or ``"nnyfs"``.
    data_path_year
        CDC data-path year or special collection name used when constructing
        table URLs. This preserves R ``nhanesA`` behavior for ``P_`` and
        ``Y_`` tables.
    notes
        Optional NHANES-specific caveat.
    """

    cycle_id: str
    label: str
    start_year: int
    end_year: int
    suffix: str
    kind: CycleKind = "continuous"
    data_path_year: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        """Normalize suffixes and default the CDC data-path year."""

        suffix = self.suffix.upper()
        object.__setattr__(self, "suffix", suffix)
        if self.data_path_year is None:
            object.__setattr__(self, "data_path_year", str(self.start_year))


@dataclass(frozen=True, slots=True)
class CycleParseResult:
    """Describe table-name parsing into source-family and cycle context.

    Parameters
    ----------
    table_name
        Normalized NHANES table name.
    source_family
        Table family without the cycle suffix/prefix where that can be safely
        inferred.
    cycle
        Parsed cycle record.
    mapping_kind
        How the cycle was inferred, such as ``"suffix"``, ``"prepandemic"``,
        ``"nnyfs"``, ``"no_suffix_1999"``, or ``"known_exception"``.
    notes
        Optional caveat about special-case parsing.
    """

    table_name: str
    source_family: str
    cycle: NHANESCycle
    mapping_kind: str
    notes: str | None = None


CONTINUOUS_CYCLES: tuple[NHANESCycle, ...] = (
    NHANESCycle("1999-2000", "1999-2000", 1999, 2000, "A"),
    NHANESCycle("2001-2002", "2001-2002", 2001, 2002, "B"),
    NHANESCycle("2003-2004", "2003-2004", 2003, 2004, "C"),
    NHANESCycle("2005-2006", "2005-2006", 2005, 2006, "D"),
    NHANESCycle("2007-2008", "2007-2008", 2007, 2008, "E"),
    NHANESCycle("2009-2010", "2009-2010", 2009, 2010, "F"),
    NHANESCycle("2011-2012", "2011-2012", 2011, 2012, "G"),
    NHANESCycle("2013-2014", "2013-2014", 2013, 2014, "H"),
    NHANESCycle("2015-2016", "2015-2016", 2015, 2016, "I"),
    NHANESCycle("2017-2018", "2017-2018", 2017, 2018, "J"),
    # CDC's cycle after 2017-March 2020 ran from August 2021 to August 2023
    # (DEMO_L: SDDSRVYR 12 "NHANES August 2021-August 2023 public release").
    # Its cycle_id keeps the old "2021-2022" value so stored ids and pooled
    # weight lookups keep working; "2021-2023" is accepted as an alias.
    NHANESCycle(
        "2021-2022",
        "August 2021-August 2023",
        2021,
        2023,
        "L",
        notes=(
            "CDC's August 2021-August 2023 cycle. The cycle_id '2021-2022' "
            "predates the correct label and is kept for compatibility."
        ),
    ),
)

PREPANDEMIC_CYCLE = NHANESCycle(
    "prepandemic-2017-2020",
    "2017-March 2020 pre-pandemic",
    2017,
    2020,
    "P",
    kind="prepandemic",
    data_path_year="2017",
    notes="CDC pre-pandemic public tables use P_ table names.",
)

NNYFS_CYCLE = NHANESCycle(
    "nnyfs-2012",
    "NNYFS 2012",
    2012,
    2012,
    "Y",
    kind="nnyfs",
    data_path_year="Nnyfs",
    notes="National Youth Fitness Survey tables use Y_ table names.",
)

KNOWN_CYCLES: tuple[NHANESCycle, ...] = (
    *CONTINUOUS_CYCLES,
    PREPANDEMIC_CYCLE,
    NNYFS_CYCLE,
)

ANOMALY_TABLE_YEARS: dict[str, str] = {
    "SSUECD_R": "2003",
    "CHLMD_DR": "2005",
    "HSV_DR": "2005",
    "PFC_POOL": "2001",
    "SSNH4THY": "2001",
}

# Extra spellings of the pre-pandemic cycle. "2017-2020" is accepted because the
# pre-pandemic file is the only collection that spans 2017 through early 2020;
# it does not match any two-year cycle label.
_PREPANDEMIC_ALIASES = frozenset(
    {
        "p",
        "prepandemic",
        "pre-pandemic",
        "2017-2020",
        "2017-march 2020",
    }
)
_DASHES = re.compile("[\u2010-\u2015\u2212]")
_NNYFS_ALIASES = frozenset({"y", "nnyfs", "nnyfs 2012", "2012 youth"})

# Extra spellings of continuous cycles, keyed by casefolded text. CDC writes
# the L cycle as "2021-2023" in URLs and data listings and as
# "08/2021-08/2023" in its site navigation.
_CONTINUOUS_ALIASES = {"2021-2023": "2021-2022", "08/2021-08/2023": "2021-2022"}

# Cycles that R nhanesA and older NHANESPy versions listed but for which CDC
# never released public data files. They are rejected with these messages
# instead of resolving to a cycle whose tables would all be missing.
_NO_2019_2020 = (
    "CDC never released 2019-2020 (suffix K) public data as a cycle of its "
    "own: data collected in 2019-March 2020 were published only in the "
    "2017-March 2020 pre-pandemic files (P_ tables). Use 'P' "
    "(cycle id 'prepandemic-2017-2020') or 2017-2018 ('J')"
)
_NO_2023_2024 = (
    "CDC has released no 2023-2024 (suffix M) cycle: data collected through "
    "August 2023 are in the August 2021-August 2023 cycle (suffix L, cycle id "
    "'2021-2022', also accepted as '2021-2023')"
)
_UNRELEASED_LABELS = {
    "2019-2020": _NO_2019_2020,
    "2023-2024": _NO_2023_2024,
}
_UNRELEASED_SUFFIXES = {"K": _NO_2019_2020, "M": _NO_2023_2024}
_UNRELEASED_YEARS = {2019: _NO_2019_2020, 2020: _NO_2019_2020, 2024: _NO_2023_2024}

_CYCLES_BY_SUFFIX = {cycle.suffix: cycle for cycle in KNOWN_CYCLES}
_CYCLES_BY_LABEL = {
    cycle.label.casefold(): cycle
    for cycle in KNOWN_CYCLES
} | {cycle.cycle_id.casefold(): cycle for cycle in KNOWN_CYCLES}
_CYCLES_BY_LABEL |= {
    alias: _CYCLES_BY_LABEL[cycle_id] for alias, cycle_id in _CONTINUOUS_ALIASES.items()
}
_CONTINUOUS_BY_YEAR = {
    str(year): cycle
    for cycle in CONTINUOUS_CYCLES
    for year in range(cycle.start_year, cycle.end_year + 1)
}


def known_cycles(*, include_special: bool = True) -> tuple[NHANESCycle, ...]:
    """Return known NHANES cycles.

    Parameters
    ----------
    include_special
        Include special non-continuous collections, currently pre-pandemic
        ``P_`` tables and NNYFS ``Y_`` tables.

    Returns
    -------
    tuple of NHANESCycle
        Cycle records sorted by survey order, followed by special collections.
    """

    return KNOWN_CYCLES if include_special else CONTINUOUS_CYCLES


def normalize_cycle(value: str | int | float | NHANESCycle) -> NHANESCycle:
    """Normalize a cycle-like value to an :class:`NHANESCycle`.

    Matching is case-insensitive, ignores surrounding whitespace, and treats
    en/em dashes as hyphens. Every accepted spelling resolves to one canonical
    record, so ``cycle.cycle_id`` is the only name that needs to be compared
    when selecting rows (see :func:`cycle_mask`).

    Accepted spellings:

    * a year, as ``int``, a whole-number ``float`` or NumPy scalar, or an
      ASCII digit string (``2017``, ``2018.0``, ``"2018"``): the continuous
      cycle containing that year (all map to ``"2017-2018"``).
      2021, 2022, and 2023 map to August 2021-August 2023. A year never
      selects the pre-pandemic cycle, even though 2017-2020 overlaps it;
    * a continuous cycle label or ID (``"2017-2018"``). The August
      2021-August 2023 cycle (suffix ``L``) has the ID ``"2021-2022"`` and
      also accepts ``"2021-2023"``, ``"08/2021-08/2023"``, and its label
      ``"August 2021-August 2023"``;
    * a one-letter table suffix (``"J"``);
    * pre-pandemic: ``"P"``, ``"prepandemic"``, ``"pre-pandemic"``,
      ``"2017-2020"``, ``"2017-March 2020"``, and its label
      ``"2017-March 2020 pre-pandemic"`` / ID ``"prepandemic-2017-2020"``;
    * NNYFS: ``"Y"``, ``"nnyfs"``, ``"nnyfs 2012"``, ``"2012 youth"``, and
      its ID ``"nnyfs-2012"``. The bare year ``2012`` is *not* NNYFS; it maps
      to ``"2011-2012"``.

    Parameters
    ----------
    value
        Cycle record, year, suffix, cycle label, or supported special value
        as listed above.

    Returns
    -------
    NHANESCycle
        Normalized cycle record.

    Raises
    ------
    TypeError
        If the value is a boolean.
    ValueError
        If the value is empty, is a float that is not a whole number (such as
        ``2018.5``), or does not match a known cycle. Values naming
        a cycle CDC never released get a message saying where those data
        are: 2019, 2020, ``"2019-2020"``, and ``"K"`` (only inside the
        2017-March 2020 pre-pandemic ``P_`` files), and 2024,
        ``"2023-2024"``, and ``"M"`` (no such cycle; see August 2021-August
        2023).

    Notes
    -----
    The 2017-2018 cycle (``"J"``) is a released cycle of its own, although
    its participants are also part of the 2017-March 2020 pre-pandemic files.

    ``"2017-2020"`` resolves to the pre-pandemic cycle, whose ``cycle_id`` is
    ``"prepandemic-2017-2020"``; the strings ``"2017-2020"`` and
    ``"prepandemic-2017-2020"`` are two spellings of one cycle, and the
    ``label`` column holds a third. Compare against ``cycle_id`` or use
    :func:`cycle_mask` rather than comparing to the string you passed in.
    """

    if isinstance(value, NHANESCycle):
        return value
    _reject_bool(value, "NHANES cycle")
    if isinstance(value, (numbers.Integral, numbers.Real)):
        return cycle_for_year(value)

    text = str(value).strip()
    if not text:
        raise ValueError("NHANES cycle value is required")

    if text.isdigit():
        return cycle_for_year(text)

    folded = _DASHES.sub("-", text.casefold())
    folded = re.sub(r"\s+", " ", folded)
    if folded in _PREPANDEMIC_ALIASES:
        return PREPANDEMIC_CYCLE
    if folded in _NNYFS_ALIASES:
        return NNYFS_CYCLE
    if folded in _CYCLES_BY_LABEL:
        return _CYCLES_BY_LABEL[folded]
    if folded in _UNRELEASED_LABELS:
        raise ValueError(f"{_UNRELEASED_LABELS[folded]}; got {value!r}")

    if len(text) == 1 and text.isalpha():
        return cycle_for_suffix(text)

    raise ValueError(f"Unknown NHANES cycle: {value!r}")


def cycle_mask(
    values: pd.Series,
    cycles: (
        str | int | float | NHANESCycle | Iterable[str | int | float | NHANESCycle]
    ),
) -> pd.Series:
    """Return a boolean mask of rows whose cycle is one of ``cycles``.

    Each entry in ``cycles`` may be any spelling accepted by
    :func:`normalize_cycle`; it is converted to the canonical record before
    comparing, so ``"2017-2020"``, ``"P"``, and ``"prepandemic-2017-2020"``
    all select the same rows. An unrecognized name raises instead of silently
    matching nothing.

    Parameters
    ----------
    values
        Series holding canonical cycle names, normally the
        ``nhanes_cycle_id`` column of
        :func:`nhanespy.dataset.build_cross_cycle_participant_table` output.
        The ``nhanes_cycle_label`` column also works.
    cycles
        One cycle-like value or an iterable of them.

    Returns
    -------
    pandas.Series
        Boolean series aligned to ``values``.

    Raises
    ------
    ValueError
        If any entry in ``cycles`` is not a known cycle.

    Examples
    --------
    >>> ids = pd.Series(["2017-2018", "prepandemic-2017-2020"])
    >>> cycle_mask(ids, "2017-2020").tolist()
    [False, True]
    """

    wanted = _normalize_cycle_collection(cycles)
    names = {cycle.cycle_id for cycle in wanted} | {cycle.label for cycle in wanted}
    return values.isin(names)


def select_cycles(
    data: pd.DataFrame,
    cycles: (
        str | int | float | NHANESCycle | Iterable[str | int | float | NHANESCycle]
    ),
    *,
    cycle_id_column: str = "nhanes_cycle_id",
) -> pd.DataFrame:
    """Return the rows of ``data`` that belong to ``cycles``.

    Parameters
    ----------
    data
        Table with a cycle ID column, such as the ``data`` frame returned by
        :func:`nhanespy.dataset.build_cross_cycle_participant_table`.
    cycles
        One cycle-like value or an iterable of them; see :func:`cycle_mask`.
    cycle_id_column
        Name of the cycle ID column. Pass the same name used for the builder's
        ``cycle_id_column`` if it was changed.

    Returns
    -------
    pandas.DataFrame
        Filtered rows, keeping the original index.

    Raises
    ------
    KeyError
        If ``cycle_id_column`` is not a column of ``data``.
    ValueError
        If any entry in ``cycles`` is not a known cycle.
    """

    if cycle_id_column not in data.columns:
        raise KeyError(f"Column {cycle_id_column!r} not found in data")
    return data[cycle_mask(data[cycle_id_column], cycles)]


def _normalize_cycle_collection(
    cycles: (
        str | int | float | NHANESCycle | Iterable[str | int | float | NHANESCycle]
    ),
) -> tuple[NHANESCycle, ...]:
    if isinstance(cycles, (str, numbers.Real, np.generic, NHANESCycle)):
        cycles = [cycles]
    return tuple(normalize_cycle(cycle) for cycle in cycles)


def cycle_for_year(year: int | float | str) -> NHANESCycle:
    """Return the continuous NHANES cycle that contains ``year``.

    Either year in a two-year cycle maps to the same cycle record, as in R
    ``nhanesA``. Unlike ``nhanesA``, 2021, 2022, and 2023 all map to CDC's
    August 2021-August 2023 cycle, and 2019, 2020, and 2024 raise because
    CDC released no continuous cycle for them.

    Parameters
    ----------
    year
        Survey year as an integer, a whole-number float (NumPy integer and
        float scalars included), or a string of ASCII digits.

    Returns
    -------
    NHANESCycle
        Continuous cycle containing ``year``.

    Raises
    ------
    TypeError
        If ``year`` is a boolean.
    ValueError
        If ``year`` is not a whole number (for example ``2018.5``) or a
        string of ASCII digits, or no released continuous cycle contains it.
    """

    _reject_bool(year, "NHANES survey year")
    if isinstance(year, numbers.Integral):
        year_int = int(year)
    elif isinstance(year, (float, np.floating)) and float(year).is_integer():
        year_int = int(year)
    elif isinstance(year, str) and year.strip().isascii() and year.strip().isdigit():
        year_int = int(year.strip())
    else:
        hint = ""
        if isinstance(year, str) and year.strip().isdigit():
            hint = "; write the year with ASCII digits 0-9"
        raise ValueError(f"Invalid NHANES survey year: {year!r}{hint}")

    if year_int in _UNRELEASED_YEARS:
        raise ValueError(f"{_UNRELEASED_YEARS[year_int]}; got year {year_int}")
    try:
        return _CONTINUOUS_BY_YEAR[str(year_int)]
    except KeyError as exc:
        raise ValueError(f"Data for year {year_int} are not available") from exc


def cycle_for_suffix(suffix: str) -> NHANESCycle:
    """Return the NHANES cycle represented by a table suffix or prefix marker."""

    text = str(suffix).strip().upper().removeprefix("_")
    if not text:
        raise ValueError("NHANES table suffix is required")
    if text in _UNRELEASED_SUFFIXES:
        raise ValueError(f"{_UNRELEASED_SUFFIXES[text]}; got suffix {text!r}")
    try:
        return _CYCLES_BY_SUFFIX[text]
    except KeyError as exc:
        raise ValueError(f"Unknown NHANES table suffix {text!r}") from exc


def _reject_bool(value: object, what: str) -> None:
    # bool is an int subclass, so True would otherwise mean the year 1.
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must not be a boolean; got {value!r}")


def parse_table_name(table_name: str) -> CycleParseResult:
    """Parse an NHANES table name into source-family and cycle context.

    Parameters
    ----------
    table_name
        NHANES table name, with optional ``.XPT`` or ``.HTM`` extension.

    Returns
    -------
    CycleParseResult
        Structured table-family and cycle parse result.

    Raises
    ------
    ValueError
        If the table name is empty, has an invalid ``_R`` suffix form, or uses
        an unknown suffix.
    """

    normalized = _normalize_table_name(table_name)
    if normalized in ANOMALY_TABLE_YEARS:
        cycle = cycle_for_year(ANOMALY_TABLE_YEARS[normalized])
        return CycleParseResult(
            table_name=normalized,
            source_family=_source_family_from_special_table(normalized),
            cycle=cycle,
            mapping_kind="known_exception",
            notes="Cycle inferred from R nhanesA anomaly table list.",
        )
    if normalized.startswith("P_"):
        return CycleParseResult(
            table_name=normalized,
            source_family=normalized[2:],
            cycle=PREPANDEMIC_CYCLE,
            mapping_kind="prepandemic",
        )
    if normalized.startswith("Y_"):
        return CycleParseResult(
            table_name=normalized,
            source_family=normalized[2:],
            cycle=NNYFS_CYCLE,
            mapping_kind="nnyfs",
        )

    underscores = [match.start() for match in re.finditer("_", normalized)]
    if not underscores:
        return CycleParseResult(
            table_name=normalized,
            source_family=normalized,
            cycle=cycle_for_year(1999),
            mapping_kind="no_suffix_1999",
        )

    last = underscores[-1]
    if last + 1 != len(normalized) - 1:
        return CycleParseResult(
            table_name=normalized,
            source_family=normalized,
            cycle=cycle_for_year(1999),
            mapping_kind="underscore_not_suffix",
            notes="R nhanesA treats tables without a final one-letter suffix as 1999.",
        )

    suffix = normalized[-1]
    source_family_end = last
    if suffix == "R":
        if len(underscores) < 2:
            raise ValueError(f"Invalid NHANES table name: {normalized}")
        source_family_end = underscores[-2]
        suffix = normalized[underscores[-2] + 1]

    return CycleParseResult(
        table_name=normalized,
        source_family=normalized[:source_family_end],
        cycle=cycle_for_suffix(suffix),
        mapping_kind="suffix",
    )


def cycle_for_table(table_name: str) -> NHANESCycle:
    """Return the cycle inferred from an NHANES table name."""

    return parse_table_name(table_name).cycle


def table_source_family(table_name: str) -> str:
    """Return the table family after removing cycle suffix/prefix context."""

    return parse_table_name(table_name).source_family


def table_name_for_cycle(source_family: str, cycle: str | int | NHANESCycle) -> str:
    """Return a table name for ``source_family`` in ``cycle``.

    Parameters
    ----------
    source_family
        Table family such as ``"DEMO"`` or a current table such as
        ``"P_DEMO"``. Existing cycle context is stripped before constructing
        the requested table name.
    cycle
        Cycle-like value accepted by :func:`normalize_cycle`.

    Returns
    -------
    str
        Table name using R ``nhanesA`` suffix/prefix conventions. For
        1999-2000, the default output has no suffix because those public tables
        commonly used unsuffixed names.
    """

    family = table_source_family(source_family)
    target_cycle = normalize_cycle(cycle)
    if target_cycle.kind == "prepandemic":
        return f"P_{family}"
    if target_cycle.kind == "nnyfs":
        return f"Y_{family}"
    if target_cycle.start_year == 1999:
        return family
    return f"{family}_{target_cycle.suffix}"


def _normalize_table_name(table_name: str) -> str:
    cleaned = str(table_name).strip().upper()
    if not cleaned:
        raise ValueError("NHANES table name is required")
    return cleaned.removesuffix(".XPT").removesuffix(".HTM")


def _source_family_from_special_table(table_name: str) -> str:
    if table_name in {"PFC_POOL", "SSNH4THY"}:
        return table_name
    for suffix in ("_DR", "_R"):
        if table_name.endswith(suffix):
            return table_name.removesuffix(suffix)
    return table_name


__all__ = [
    "ANOMALY_TABLE_YEARS",
    "CONTINUOUS_CYCLES",
    "KNOWN_CYCLES",
    "NNYFS_CYCLE",
    "NHANESCycle",
    "PREPANDEMIC_CYCLE",
    "CycleParseResult",
    "cycle_for_suffix",
    "cycle_for_table",
    "cycle_for_year",
    "cycle_mask",
    "known_cycles",
    "normalize_cycle",
    "parse_table_name",
    "select_cycles",
    "table_name_for_cycle",
    "table_source_family",
]
