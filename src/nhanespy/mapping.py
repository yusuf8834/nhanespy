"""Experimental source mapping records for cross-cycle NHANES datasets.

This module makes source-table and source-variable decisions explicit before a
harmonized repeated cross-sectional dataset is built. R ``nhanesA`` exposes the
discovery evidence for this work through functions such as ``nhanesManifest``,
``nhanesSearch``, ``nhanesTableVars``, ``nhanesCodebook``, and
``nhanesTranslate``. NHANESPy adapts that pattern by storing the evidence in
small Python records that are easy to validate and inspect as pandas
DataFrames.

The API is experimental in Phase 6 and intentionally submodule-only. Builders
and recipes should use these records instead of inferring cross-cycle variable
mappings silently.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd

from nhanespy.cycles import (
    NHANESCycle,
    normalize_cycle,
    parse_table_name,
    table_name_for_cycle,
)
from nhanespy.cycles import table_source_family as cycle_table_source_family
from nhanespy.download import normalize_table_name


class MappingStatus(str, Enum):
    """Status values for source-table and source-variable mappings.

    Values mirror the Phase 6 cross-cycle audit needs. ``available`` means the
    requested source is present directly. Alias, fallback, and derivation
    statuses mean the source can support a harmonized output but needs an
    explicit caveat. Unavailable, restricted, withdrawn, deferred, and error
    statuses keep gaps visible as first-class records.
    """

    AVAILABLE = "available"
    AVAILABLE_VIA_ALIAS = "available_via_alias"
    AVAILABLE_VIA_FALLBACK = "available_via_fallback"
    AVAILABLE_REQUIRES_DERIVATION_REBUILD = (
        "available_requires_derivation_rebuild"
    )
    TABLE_UNAVAILABLE = "table_unavailable"
    VARIABLE_UNAVAILABLE = "variable_unavailable"
    SOURCE_FAMILY_UNAVAILABLE = "source_family_unavailable"
    DEFERRED = "deferred"
    RESTRICTED_OR_LIMITED_ACCESS = "restricted_or_limited_access"
    WITHDRAWN = "withdrawn"
    ERROR = "error"


class MappingKind(str, Enum):
    """Describe how a source mapping supports the harmonized output."""

    DIRECT = "direct"
    ALIAS = "alias"
    FALLBACK = "fallback"
    DERIVED = "derived"
    UNAVAILABLE = "unavailable"
    SOURCE_FAMILY_GAP = "source_family_gap"
    DEFERRED = "deferred"
    RESTRICTED = "restricted"
    WITHDRAWN = "withdrawn"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class MappingEvidence:
    """Evidence used to justify one source mapping.

    Parameters
    ----------
    component
        NHANES component, such as ``"Demographics"`` or ``"Laboratory"``.
    table_description
        Human-readable table description from manifest, search, or table
        variable output.
    variable_description
        Human-readable variable description from manifest, search, table
        variables, or codebook output.
    manifest_status
        Table-level manifest evidence, for example ``"available"`` or
        ``"not_found"``.
    variable_manifest_status
        Variable-level manifest evidence.
    codebook_status
        Codebook evidence status, such as ``"parsed"``, ``"missing"``, or
        ``"not_checked"``.
    translation_status
        Translation lookup evidence status.
    table_summary_status
        Table-summary evidence status.
    data_url
        Source XPT URL when known.
    doc_url
        Source documentation/codebook URL when known.
    source
        Short label for the evidence source or workflow.
    search_terms
        Search terms used to discover or verify the mapping.
    notes
        Optional caveat about the evidence.

    Notes
    -----
    R ``nhanesA`` returns discovery evidence through separate DataFrames and
    lists. NHANESPy keeps those outputs as evidence fields while leaving raw
    NHANES values unchanged unless a later cleaning step is requested.
    """

    component: str | None = None
    table_description: str | None = None
    variable_description: str | None = None
    manifest_status: str | None = None
    variable_manifest_status: str | None = None
    codebook_status: str | None = None
    translation_status: str | None = None
    table_summary_status: str | None = None
    data_url: str | None = None
    doc_url: str | None = None
    source: str | None = None
    search_terms: tuple[str, ...] = field(default_factory=tuple)
    notes: str | None = None

    def __post_init__(self) -> None:
        """Freeze search terms as clean strings."""

        object.__setattr__(
            self,
            "search_terms",
            _normalize_text_tuple(self.search_terms, uppercase=False),
        )


@dataclass(frozen=True, slots=True)
class SourceTableMapping:
    """Declare table-family availability for one NHANES cycle.

    Parameters
    ----------
    source_family
        Cycle-neutral table family, such as ``"DEMO"`` or ``"BMX"``.
        Existing cycle prefixes or suffixes are stripped when possible.
    cycle
        Cycle-like value accepted by :func:`nhanespy.cycles.normalize_cycle`.
    source_table
        Actual or expected NHANES table name for the cycle. When omitted,
        NHANESPy constructs it from ``source_family`` and ``cycle`` using the
        Phase 6 cycle helpers.
        :func:`validate_mapping_records` rejects a table of another cycle.
    status
        Mapping status. Use unavailable, restricted, withdrawn, deferred, or
        error statuses to keep gaps visible instead of dropping rows.
    kind
        Mapping kind, such as direct source, source-family gap, or deferred.
    evidence
        Optional discovery evidence from manifest, search, codebook, or table
        summary APIs.
    reason
        Human-readable reason for the mapping decision.
    caveats
        Optional caveats that should appear in audit tables.
    required
        Whether a later recipe or builder should treat this table as required.

    Notes
    -----
    This record is a Python-first adaptation of R ``nhanesA`` table discovery
    workflows such as ``nhanesManifest``, ``nhanesTables``, and
    ``nhanesTableVars``. It does not download data and does not imply that a
    table is safe to join by ``SEQN``.
    """

    source_family: str
    cycle: str | int | NHANESCycle
    source_table: str | None = None
    status: MappingStatus | str = MappingStatus.AVAILABLE
    kind: MappingKind | str = MappingKind.DIRECT
    evidence: MappingEvidence = field(default_factory=MappingEvidence)
    reason: str | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self) -> None:
        """Normalize cycle, table, status, kind, and caveat fields."""

        cycle = normalize_cycle(self.cycle)
        family = _normalize_source_family(self.source_family)
        table = (
            normalize_table_name(self.source_table)
            if self.source_table
            else table_name_for_cycle(family, cycle)
        )
        object.__setattr__(self, "cycle", cycle)
        object.__setattr__(self, "source_family", family)
        object.__setattr__(self, "source_table", table)
        object.__setattr__(self, "status", _coerce_status(self.status))
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )


@dataclass(frozen=True, slots=True)
class SourceVariableMapping:
    """Declare how source variables support one harmonized output field.

    Parameters
    ----------
    harmonized_variable
        Output field name that a recipe or builder intends to create.
    cycle
        Cycle-like value accepted by :func:`nhanespy.cycles.normalize_cycle`.
    source_table
        Actual or expected NHANES table that contains the source variable.
        If omitted and ``source_family`` is provided, the table name is
        constructed from the cycle helpers.
        :func:`validate_mapping_records` rejects a table of another cycle.
    source_variable
        Primary source variable selected for this harmonized output. Leave this
        empty for unavailable, source-family-gap, or deferred records.
    source_family
        Cycle-neutral source table family. If omitted and ``source_table`` is
        provided, the family is derived from the table name.
    source_variables
        Full set of source variables required by the mapping. This is useful
        for derived features that need multiple columns. When omitted and
        ``source_variable`` is provided, it defaults to that single variable.
    fallback_variables
        Alternative variables that were considered or accepted as fallbacks.
    status
        Mapping status. Missing, fallback, deferred, and restricted decisions
        should be represented here rather than hidden in warnings.
    kind
        Mapping kind, such as direct, alias, fallback, derived, unavailable, or
        deferred.
    evidence
        Optional discovery evidence from manifest, search, table variable,
        codebook, translation, or table-summary APIs.
    reason
        Human-readable reason for the mapping decision.
    caveats
        Optional caveats that should appear in audit tables.
    required
        Whether a later recipe or builder should treat this variable as
        required.

    Notes
    -----
    R ``nhanesA`` helps users find candidate variables through
    ``nhanesSearch``, ``nhanesSearchVarName``, ``nhanesTableVars``,
    ``nhanesCodebook``, and ``nhanesTranslate``. This record keeps the final
    Python mapping decision explicit so cross-cycle builders do not infer
    harmonized variables silently.
    """

    harmonized_variable: str
    cycle: str | int | NHANESCycle
    source_table: str | None = None
    source_variable: str | None = None
    source_family: str | None = None
    source_variables: tuple[str, ...] = field(default_factory=tuple)
    fallback_variables: tuple[str, ...] = field(default_factory=tuple)
    status: MappingStatus | str = MappingStatus.AVAILABLE
    kind: MappingKind | str = MappingKind.DIRECT
    evidence: MappingEvidence = field(default_factory=MappingEvidence)
    reason: str | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self) -> None:
        """Normalize source table, variables, cycle, status, and kind."""

        harmonized = str(self.harmonized_variable).strip()
        if not harmonized:
            raise ValueError("harmonized_variable is required")

        cycle = normalize_cycle(self.cycle)
        source_table = (
            normalize_table_name(self.source_table) if self.source_table else None
        )
        source_family = (
            _normalize_source_family(self.source_family)
            if self.source_family
            else None
        )
        if source_table and source_family is None:
            source_family = cycle_table_source_family(source_table)
        elif source_family and source_table is None:
            source_table = table_name_for_cycle(source_family, cycle)

        source_variable = (
            _normalize_variable_name(self.source_variable)
            if self.source_variable
            else None
        )
        source_variables = _normalize_variable_tuple(self.source_variables)
        if source_variable:
            source_variables = _dedupe_text((source_variable, *source_variables))
        elif source_variables:
            source_variable = source_variables[0]

        object.__setattr__(self, "harmonized_variable", harmonized)
        object.__setattr__(self, "cycle", cycle)
        object.__setattr__(self, "source_table", source_table)
        object.__setattr__(self, "source_family", source_family)
        object.__setattr__(self, "source_variable", source_variable)
        object.__setattr__(self, "source_variables", source_variables)
        object.__setattr__(
            self,
            "fallback_variables",
            _normalize_variable_tuple(self.fallback_variables),
        )
        object.__setattr__(self, "status", _coerce_status(self.status))
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )


MappingRecord = SourceTableMapping | SourceVariableMapping


def mapping_records_to_dataframe(
    records: Iterable[MappingRecord],
    *,
    include_evidence: bool = True,
) -> pd.DataFrame:
    """Convert source mapping records to an audit DataFrame.

    Parameters
    ----------
    records
        Iterable of :class:`SourceTableMapping` or
        :class:`SourceVariableMapping` records.
    include_evidence
        Include evidence columns such as manifest, codebook, translation,
        table-summary status, source URLs, and evidence notes.

    Returns
    -------
    pandas.DataFrame
        One row per mapping record with stable columns for audit tables,
        notebooks, and paper artifacts. Empty inputs return an empty DataFrame
        with the expected columns.

    Raises
    ------
    TypeError
        If a record is not a supported mapping record.

    Examples
    --------
    >>> from nhanespy.mapping import SourceVariableMapping
    >>> records = [
    ...     SourceVariableMapping(
    ...         "age",
    ...         2017,
    ...         source_family="DEMO",
    ...         source_variable="RIDAGEYR",
    ...     )
    ... ]
    >>> mapping_records_to_dataframe(records)["source_table"].iloc[0]
    'DEMO_J'
    """

    rows = [
        _record_to_row(record, include_evidence=include_evidence)
        for record in records
    ]
    columns = _dataframe_columns(include_evidence=include_evidence)
    return pd.DataFrame(rows, columns=columns)


def validate_mapping_records(
    records: Iterable[MappingRecord],
    *,
    allow_empty: bool = False,
) -> None:
    """Validate source mapping records before they are used by builders.

    Parameters
    ----------
    records
        Iterable of table or variable mapping records.
    allow_empty
        If ``False`` (the default), empty inputs raise ``ValueError``.

    Raises
    ------
    TypeError
        If any item is not a supported mapping record.
    ValueError
        If records are empty, duplicated for the same cycle/output target,
        missing fields required by their status, or pair a source table with a
        cycle its name contradicts (see Notes).

    Warns
    -----
    UserWarning
        If a source table without any cycle marker, such as ``DEMO``, is
        mapped to a cycle other than 1999-2000.

    Notes
    -----
    Validation is intentionally conservative. A cross-cycle recipe should have
    one explicit decision per harmonized variable and cycle; fallback variables
    belong in the record rather than as duplicate rows.

    Table mappings are duplicates when family, cycle, and source table all
    match. One family may name two tables of a cycle (for example ``ALQY_F``
    and ``ALQY_F_R``), through table mappings or variable mappings alike;
    cross-cycle builds load both.

    Builders label rows with the record's ``cycle``, so an available record
    whose ``source_table`` belongs to another cycle would mislabel them.
    ``P_DEMO`` (2017-March 2020) or ``DEMO_I`` (2015-2016) mapped to 2017-2018
    is therefore an error. CDC uses bare names such as ``DEMO`` only for
    1999-2000, but a custom table may have one too, so those only warn. Names
    that match no CDC pattern, such as ``LABS_2017``, are accepted for any
    cycle, as are records with an unavailable, deferred, or other gap status,
    which are never loaded.
    """

    normalized_records = tuple(records)
    if not normalized_records:
        if allow_empty:
            return
        raise ValueError("At least one mapping record is required")

    errors: list[str] = []
    unmarked: list[str] = []
    table_keys: dict[tuple[str, str, str], int] = {}
    variable_keys: dict[tuple[str, str], int] = {}
    for index, record in enumerate(normalized_records, start=1):
        if isinstance(record, SourceTableMapping):
            _validate_table_record(record, index, table_keys, errors)
        elif isinstance(record, SourceVariableMapping):
            _validate_variable_record(record, index, variable_keys, errors)
        else:
            raise TypeError(
                "mapping records must be SourceTableMapping or "
                "SourceVariableMapping instances"
            )
        _check_table_cycle(record, index, errors, unmarked)

    if errors:
        raise ValueError("Invalid mapping records: " + "; ".join(errors))
    if unmarked:
        warnings.warn(
            "Source table name(s) without a cycle suffix are mapped to a later "
            f"cycle: {', '.join(dict.fromkeys(unmarked))}. CDC uses such names "
            "for 1999-2000 tables. Omit source_table and pass source_family to "
            "get the cycle's own table name; ignore this for custom tables.",
            UserWarning,
            stacklevel=2,
        )


AVAILABLE_STATUSES = {
    MappingStatus.AVAILABLE,
    MappingStatus.AVAILABLE_VIA_ALIAS,
    MappingStatus.AVAILABLE_VIA_FALLBACK,
    MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
}

GAP_STATUSES = {
    MappingStatus.TABLE_UNAVAILABLE,
    MappingStatus.VARIABLE_UNAVAILABLE,
    MappingStatus.SOURCE_FAMILY_UNAVAILABLE,
    MappingStatus.DEFERRED,
    MappingStatus.RESTRICTED_OR_LIMITED_ACCESS,
    MappingStatus.WITHDRAWN,
    MappingStatus.ERROR,
}


def _record_to_row(record: MappingRecord, *, include_evidence: bool) -> dict[str, Any]:
    if isinstance(record, SourceTableMapping):
        row = _base_row(
            record_type="table",
            cycle=record.cycle,
            status=record.status,
            kind=record.kind,
            source_family=record.source_family,
            source_table=record.source_table,
            harmonized_variable=None,
            source_variable=None,
            source_variables=(),
            fallback_variables=(),
            required=record.required,
            reason=record.reason,
            caveats=record.caveats,
        )
        evidence = record.evidence
    elif isinstance(record, SourceVariableMapping):
        row = _base_row(
            record_type="variable",
            cycle=record.cycle,
            status=record.status,
            kind=record.kind,
            source_family=record.source_family,
            source_table=record.source_table,
            harmonized_variable=record.harmonized_variable,
            source_variable=record.source_variable,
            source_variables=record.source_variables,
            fallback_variables=record.fallback_variables,
            required=record.required,
            reason=record.reason,
            caveats=record.caveats,
        )
        evidence = record.evidence
    else:
        raise TypeError(
            "mapping records must be SourceTableMapping or "
            "SourceVariableMapping instances"
        )

    if include_evidence:
        row.update(_evidence_row(evidence))
    return row


def _base_row(
    *,
    record_type: str,
    cycle: NHANESCycle,
    status: MappingStatus,
    kind: MappingKind,
    source_family: str | None,
    source_table: str | None,
    harmonized_variable: str | None,
    source_variable: str | None,
    source_variables: tuple[str, ...],
    fallback_variables: tuple[str, ...],
    required: bool,
    reason: str | None,
    caveats: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "record_type": record_type,
        "cycle_id": cycle.cycle_id,
        "cycle_label": cycle.label,
        "cycle_start_year": cycle.start_year,
        "cycle_end_year": cycle.end_year,
        "source_family": source_family,
        "source_table": source_table,
        "harmonized_variable": harmonized_variable,
        "source_variable": source_variable,
        "source_variables": _join_values(source_variables),
        "fallback_variables": _join_values(fallback_variables),
        "status": status.value,
        "kind": kind.value,
        "required": bool(required),
        "reason": reason,
        "caveats": _join_values(caveats),
    }


def _evidence_row(evidence: MappingEvidence) -> dict[str, Any]:
    return {
        "component": evidence.component,
        "table_description": evidence.table_description,
        "variable_description": evidence.variable_description,
        "manifest_status": evidence.manifest_status,
        "variable_manifest_status": evidence.variable_manifest_status,
        "codebook_status": evidence.codebook_status,
        "translation_status": evidence.translation_status,
        "table_summary_status": evidence.table_summary_status,
        "data_url": evidence.data_url,
        "doc_url": evidence.doc_url,
        "evidence_source": evidence.source,
        "search_terms": _join_values(evidence.search_terms),
        "evidence_notes": evidence.notes,
    }


def _dataframe_columns(*, include_evidence: bool) -> list[str]:
    columns = [
        "record_type",
        "cycle_id",
        "cycle_label",
        "cycle_start_year",
        "cycle_end_year",
        "source_family",
        "source_table",
        "harmonized_variable",
        "source_variable",
        "source_variables",
        "fallback_variables",
        "status",
        "kind",
        "required",
        "reason",
        "caveats",
    ]
    if include_evidence:
        columns.extend(
            [
                "component",
                "table_description",
                "variable_description",
                "manifest_status",
                "variable_manifest_status",
                "codebook_status",
                "translation_status",
                "table_summary_status",
                "data_url",
                "doc_url",
                "evidence_source",
                "search_terms",
                "evidence_notes",
            ]
        )
    return columns


def _validate_table_record(
    record: SourceTableMapping,
    index: int,
    seen: dict[tuple[str, str, str], int],
    errors: list[str],
) -> None:
    key = (
        record.source_family.casefold(),
        record.cycle.cycle_id,
        str(record.source_table),
    )
    if key in seen:
        errors.append(
            f"record {index} duplicates table mapping from record {seen[key]} "
            f"for {record.source_family!r} in {record.cycle.label}"
        )
    seen[key] = index

    if record.status in GAP_STATUSES and not _has_explanation(record):
        errors.append(
            f"record {index} has status {record.status.value!r} but no reason or caveat"
        )


def _validate_variable_record(
    record: SourceVariableMapping,
    index: int,
    seen: dict[tuple[str, str], int],
    errors: list[str],
) -> None:
    key = (record.harmonized_variable.casefold(), record.cycle.cycle_id)
    if key in seen:
        errors.append(
            f"record {index} duplicates variable mapping from record {seen[key]} "
            f"for {record.harmonized_variable!r} in {record.cycle.label}"
        )
    seen[key] = index

    if record.status in AVAILABLE_STATUSES:
        if not record.source_table:
            errors.append(
                f"record {index} has available status but no source_table "
                "or source_family"
            )
        if not record.source_variables:
            errors.append(
                f"record {index} has available status but no source variable"
            )

    if record.status in GAP_STATUSES and not _has_explanation(record):
        errors.append(
            f"record {index} has status {record.status.value!r} but no reason or caveat"
        )

    if (
        record.status == MappingStatus.SOURCE_FAMILY_UNAVAILABLE
        or record.kind == MappingKind.SOURCE_FAMILY_GAP
    ) and not record.source_family:
        errors.append(
            f"record {index} describes a source-family gap but has no source_family"
        )

    if (
        record.status == MappingStatus.AVAILABLE_VIA_FALLBACK
        or record.kind == MappingKind.FALLBACK
    ) and not record.fallback_variables:
        errors.append(
            f"record {index} describes a fallback mapping but has no fallback_variables"
        )


def _check_table_cycle(
    record: MappingRecord,
    index: int,
    errors: list[str],
    unmarked: list[str],
) -> None:
    """Compare the cycle in an available record's table name with its cycle."""

    if record.status not in AVAILABLE_STATUSES or not record.source_table:
        return
    try:
        parsed = parse_table_name(record.source_table)
    except ValueError:  # not a CDC-style name, so it says nothing about a cycle
        return
    # Suffixes identify cycles and, unlike cycle_id, also match custom records.
    if parsed.cycle.suffix == record.cycle.suffix:
        return
    if parsed.mapping_kind == "underscore_not_suffix":
        return
    if parsed.mapping_kind == "no_suffix_1999":
        unmarked.append(f"{record.source_table} ({record.cycle.label})")
        return
    errors.append(
        f"record {index} maps {record.source_table} to {record.cycle.label}, but "
        f"that table name belongs to {parsed.cycle.label}; change cycle or "
        "source_table, or rename the table if it is a custom one"
    )


def _has_explanation(record: SourceTableMapping | SourceVariableMapping) -> bool:
    return bool(record.reason or record.caveats)


def _coerce_status(value: MappingStatus | str) -> MappingStatus:
    if isinstance(value, MappingStatus):
        return value
    try:
        return MappingStatus(str(value))
    except ValueError as exc:
        allowed = ", ".join(status.value for status in MappingStatus)
        raise ValueError(
            f"Unknown mapping status {value!r}; expected one of {allowed}"
        ) from exc


def _coerce_kind(value: MappingKind | str) -> MappingKind:
    if isinstance(value, MappingKind):
        return value
    try:
        return MappingKind(str(value))
    except ValueError as exc:
        allowed = ", ".join(kind.value for kind in MappingKind)
        raise ValueError(
            f"Unknown mapping kind {value!r}; expected one of {allowed}"
        ) from exc


def _normalize_source_family(value: str) -> str:
    family = cycle_table_source_family(str(value).strip().upper())
    if not family:
        raise ValueError("source_family is required")
    return family


def _normalize_variable_name(value: str) -> str:
    normalized = str(value).strip().upper()
    if not normalized:
        raise ValueError("source variable names cannot be empty")
    return normalized


def _normalize_variable_tuple(values: Iterable[str]) -> tuple[str, ...]:
    return _dedupe_text(_normalize_variable_name(value) for value in values)


def _normalize_text_tuple(
    values: Iterable[str],
    *,
    uppercase: bool,
) -> tuple[str, ...]:
    normalized: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        normalized.append(text.upper() if uppercase else text)
    return _dedupe_text(normalized)


def _dedupe_text(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(text)
    return tuple(output)


def _join_values(values: tuple[str, ...]) -> str | None:
    if not values:
        return None
    return "; ".join(values)


__all__ = [
    "MappingEvidence",
    "MappingKind",
    "MappingRecord",
    "MappingStatus",
    "SourceTableMapping",
    "SourceVariableMapping",
    "mapping_records_to_dataframe",
    "validate_mapping_records",
]
