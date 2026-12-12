"""Build safe repeated cross-sectional participant tables across NHANES cycles.

The helpers in this module are experimental Phase 6 APIs. They adapt the R
``nhanesA`` workflow of discovering tables with ``nhanesTables``/
``nhanesTableVars`` and loading data with ``nhanes`` by adding stricter Python
join checks. Source tables are loaded per cycle, validated as one-row-per
participant, merged within each cycle, annotated with stable cycle columns, and
then concatenated as repeated cross-sectional slices.

These helpers do not imply longitudinal follow-up across cycles. The same
``SEQN`` value in two cycles should be treated as two cycle-specific records,
not as one participant observed over time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd

from nhanespy.cycles import NHANESCycle, normalize_cycle
from nhanespy.download import table as load_nhanes_table
from nhanespy.mapping import (
    AVAILABLE_STATUSES,
    MappingRecord,
    SourceTableMapping,
    SourceVariableMapping,
    mapping_records_to_dataframe,
    validate_mapping_records,
)
from nhanespy.provenance import source_table_record

from .participant import (
    JOIN_KEY,
    build_participant_table,
    validate_one_row_per_participant,
)

TableLoader = Callable[[str], pd.DataFrame] | Mapping[str, pd.DataFrame]


@dataclass(frozen=True, slots=True)
class CrossCycleDiagnostic:
    """Record one cross-cycle source loading or merge diagnostic.

    Parameters
    ----------
    cycle_id, cycle_label
        Stable cycle identifiers from :mod:`nhanespy.cycles`.
    source_family
        Cycle-neutral source table family, such as ``"DEMO"``.
    source_table
        Actual NHANES table name for the cycle.
    stage
        Processing stage: ``"mapping"``, ``"load"``, or ``"merge"``.
    status
        Diagnostic status such as ``"loaded"``, ``"merged"``,
        ``"deferred"``, ``"load_error"``, or ``"key_error"``.
    action
        Action taken for the table, for example ``"loaded"``, ``"skipped"``,
        or the merge join strategy.
    required
        Whether the mapping was marked required.
    row_count, column_count
        Table shape observed after loading or merge output shape.
    has_key, missing_key_count, duplicate_key_count
        Participant-key diagnostics for the source table or merged output.
    output_rows, output_columns
        Merge output shape when applicable.
    message
        Human-readable detail for skipped mappings or errors.
    """

    cycle_id: str
    cycle_label: str
    source_family: str | None
    source_table: str | None
    stage: str
    status: str
    action: str
    required: bool
    row_count: int | None = None
    column_count: int | None = None
    has_key: bool | None = None
    missing_key_count: int | None = None
    duplicate_key_count: int | None = None
    output_rows: int | None = None
    output_columns: int | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class CrossCycleBuildResult:
    """Result returned by :func:`build_cross_cycle_participant_table`.

    Parameters
    ----------
    data
        Combined repeated cross-sectional participant table. Each loaded cycle
        is annotated with stable cycle columns before concatenation.
    diagnostics
        Loading, skip, key-validation, and merge diagnostics.
    sources
        Source-table provenance rows for successfully loaded source tables.
    mappings
        Mapping audit table produced from the mapping records used by the
        build.

    Notes
    -----
    This object intentionally returns more than a DataFrame. Cross-cycle NHANES
    builds need diagnostics and source provenance to remain auditable.
    """

    data: pd.DataFrame
    diagnostics: pd.DataFrame
    sources: pd.DataFrame
    mappings: pd.DataFrame


def build_cross_cycle_participant_table(
    mappings: Iterable[MappingRecord] | None = None,
    *,
    cycles: Iterable[str | int | NHANESCycle] | None = None,
    source_families: Iterable[str] | None = None,
    table_loader: TableLoader | None = None,
    key: str = JOIN_KEY,
    join: str = "outer",
    cycle_id_column: str = "nhanes_cycle_id",
    cycle_label_column: str = "nhanes_cycle_label",
    cycle_start_year_column: str = "nhanes_cycle_start_year",
    cycle_end_year_column: str = "nhanes_cycle_end_year",
    errors: Literal["raise", "ignore"] = "raise",
) -> CrossCycleBuildResult:
    """Build a safe participant-level table across NHANES cycles.

    Parameters
    ----------
    mappings
        Explicit table or variable mapping records. Table mappings drive source
        table loading directly. Variable mappings are reduced to their distinct
        source tables while the original mapping audit remains in the result.
    cycles
        Cycle-like values used with ``source_families`` when ``mappings`` is
        omitted. Any spelling accepted by
        :func:`nhanespy.cycles.normalize_cycle` works, but the output columns
        always hold the canonical names, not the spelling passed in.
    source_families
        Cycle-neutral table families, such as ``["DEMO", "BMX"]``, used with
        ``cycles`` to create direct table mappings.
    table_loader
        Optional callable or mapping used to load source tables. The default is
        :func:`nhanespy.download.table`, which may access the CDC/cache. Tests
        and notebooks can pass an in-memory mapping to avoid network access.
    key
        Participant key. Defaults to ``"SEQN"``.
    join
        Pandas merge strategy used within each cycle. Defaults to ``"outer"``.
    cycle_id_column, cycle_label_column, cycle_start_year_column,
    cycle_end_year_column
        Stable cycle metadata columns added to each per-cycle participant
        table before concatenation. ``cycle_id_column`` holds the canonical
        machine-readable ID (``"2017-2018"``, ``"prepandemic-2017-2020"``);
        ``cycle_label_column`` holds a human-readable label for display
        (``"2017-2018"``, ``"2017-March 2020 pre-pandemic"``). For continuous
        cycles the two are equal; for the pre-pandemic and NNYFS collections
        they differ. Neither is necessarily the string passed in ``cycles``
        (``"2017-2020"`` and ``"P"`` both yield ``"prepandemic-2017-2020"``).
        To select rows, use :func:`nhanespy.cycles.cycle_mask` or
        :func:`nhanespy.cycles.select_cycles`, which accept any alias.
    errors
        ``"raise"`` raises on load failures or unsafe participant keys.
        ``"ignore"`` records diagnostics and skips failing source tables.

    Returns
    -------
    CrossCycleBuildResult
        Combined data, diagnostics, source provenance, and mapping audit table.

    Raises
    ------
    ValueError
        If no mappings can be constructed, ``errors`` is invalid, or a required
        source table fails to load or validate while ``errors="raise"``.
    TypeError
        If ``mappings`` contains unsupported record types.

    Notes
    -----
    R ``nhanesA::nhanes`` loads one table at a time and returns a data frame.
    This Python builder is intentionally stricter: it rejects missing or
    duplicate participant keys before merging and returns diagnostics/provenance
    alongside the combined DataFrame. The output is a repeated
    cross-sectional table, not a longitudinal panel.
    """

    if errors not in {"raise", "ignore"}:
        raise ValueError("errors must be 'raise' or 'ignore'")

    mapping_records = _resolve_mapping_records(
        mappings,
        cycles=cycles,
        source_families=source_families,
    )
    validate_mapping_records(mapping_records)

    table_mappings = _table_mappings_from_records(mapping_records)
    loader = table_loader if table_loader is not None else load_nhanes_table

    diagnostics: list[CrossCycleDiagnostic] = []
    source_rows: list[dict[str, object]] = []
    combined_frames: list[pd.DataFrame] = []

    for cycle, cycle_mappings in _group_by_cycle(table_mappings).items():
        loaded_tables: dict[str, pd.DataFrame] = {}
        for mapping in cycle_mappings:
            if mapping.status not in AVAILABLE_STATUSES:
                diagnostics.append(_skipped_mapping_diagnostic(mapping))
                continue

            try:
                frame = _load_source_table(mapping.source_table, loader)
            except Exception as exc:
                diagnostics.append(_load_error_diagnostic(mapping, exc))
                if errors == "raise":
                    raise ValueError(
                        f"Could not load table {mapping.source_table} "
                        f"for cycle {mapping.cycle.label}: {exc}"
                    ) from exc
                continue

            diagnostics.append(_loaded_table_diagnostic(mapping, frame, key=key))
            try:
                validate_one_row_per_participant(
                    frame,
                    table=mapping.source_table,
                    key=key,
                )
            except ValueError as exc:
                diagnostics.append(_key_error_diagnostic(mapping, frame, key, exc))
                if errors == "raise":
                    raise
                continue

            loaded_tables[mapping.source_table] = frame.copy()
            source = source_table_record(mapping.source_table, frame, key=key)
            source_rows.append(
                {
                    "cycle_id": mapping.cycle.cycle_id,
                    "cycle_label": mapping.cycle.label,
                    "source_family": mapping.source_family,
                    **source,
                }
            )

        if not loaded_tables:
            continue

        merged, merge_diagnostics = build_participant_table(
            loaded_tables,
            key=key,
            join=join,
        )
        annotated = _annotate_cycle_columns(
            merged,
            cycle=cycle,
            cycle_id_column=cycle_id_column,
            cycle_label_column=cycle_label_column,
            cycle_start_year_column=cycle_start_year_column,
            cycle_end_year_column=cycle_end_year_column,
        )
        combined_frames.append(annotated)
        diagnostics.extend(
            _merge_diagnostics(
                cycle,
                merge_diagnostics,
                table_mappings=cycle_mappings,
            )
        )

    data = (
        pd.concat(combined_frames, ignore_index=True, sort=False)
        if combined_frames
        else pd.DataFrame()
    )
    return CrossCycleBuildResult(
        data=data,
        diagnostics=_diagnostics_to_dataframe(diagnostics),
        sources=pd.DataFrame(source_rows),
        mappings=mapping_records_to_dataframe(mapping_records),
    )


def _resolve_mapping_records(
    mappings: Iterable[MappingRecord] | None,
    *,
    cycles: Iterable[str | int | NHANESCycle] | None,
    source_families: Iterable[str] | None,
) -> tuple[MappingRecord, ...]:
    if mappings is not None:
        records = tuple(mappings)
        if not records:
            raise ValueError("At least one mapping record is required")
        return records

    if cycles is None or source_families is None:
        raise ValueError(
            "Provide mappings or both cycles and source_families"
        )

    normalized_cycles = tuple(normalize_cycle(cycle) for cycle in cycles)
    families = tuple(
        str(family).strip()
        for family in source_families
        if str(family).strip()
    )
    if not normalized_cycles:
        raise ValueError("At least one cycle is required")
    if not families:
        raise ValueError("At least one source family is required")

    return tuple(
        SourceTableMapping(source_family=family, cycle=cycle)
        for cycle in normalized_cycles
        for family in families
    )


def _table_mappings_from_records(
    records: tuple[MappingRecord, ...],
) -> tuple[SourceTableMapping, ...]:
    table_mappings: list[SourceTableMapping] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        if isinstance(record, SourceTableMapping):
            mapping = record
        elif isinstance(record, SourceVariableMapping):
            mapping = _table_mapping_from_variable_mapping(record)
        else:
            raise TypeError(
                "mappings must contain SourceTableMapping or "
                "SourceVariableMapping instances"
            )

        key = (mapping.cycle.cycle_id, mapping.source_table)
        if key in seen:
            if mapping.status in AVAILABLE_STATUSES:
                _promote_available_mapping(table_mappings, mapping)
            continue
        seen.add(key)
        table_mappings.append(mapping)

    if not table_mappings:
        raise ValueError("At least one source table mapping is required")
    return tuple(table_mappings)


def _table_mapping_from_variable_mapping(
    record: SourceVariableMapping,
) -> SourceTableMapping:
    if record.source_family is None and record.source_table is None:
        raise ValueError(
            f"Mapping for {record.harmonized_variable!r} has no source table"
        )
    source_family = record.source_family or record.source_table
    assert source_family is not None
    return SourceTableMapping(
        source_family=source_family,
        cycle=record.cycle,
        source_table=record.source_table,
        status=record.status,
        kind=record.kind,
        evidence=record.evidence,
        reason=record.reason,
        caveats=record.caveats,
        required=record.required,
    )


def _promote_available_mapping(
    table_mappings: list[SourceTableMapping],
    mapping: SourceTableMapping,
) -> None:
    for index, existing in enumerate(table_mappings):
        if (
            existing.cycle.cycle_id == mapping.cycle.cycle_id
            and existing.source_table == mapping.source_table
            and existing.status not in AVAILABLE_STATUSES
        ):
            table_mappings[index] = mapping
            return


def _group_by_cycle(
    table_mappings: tuple[SourceTableMapping, ...],
) -> dict[NHANESCycle, list[SourceTableMapping]]:
    grouped: dict[NHANESCycle, list[SourceTableMapping]] = {}
    for mapping in table_mappings:
        grouped.setdefault(mapping.cycle, []).append(mapping)
    return grouped


def _load_source_table(table_name: str, loader: TableLoader) -> pd.DataFrame:
    if isinstance(loader, Mapping):
        return loader[table_name].copy()
    return loader(table_name)


def _skipped_mapping_diagnostic(mapping: SourceTableMapping) -> CrossCycleDiagnostic:
    return CrossCycleDiagnostic(
        cycle_id=mapping.cycle.cycle_id,
        cycle_label=mapping.cycle.label,
        source_family=mapping.source_family,
        source_table=mapping.source_table,
        stage="mapping",
        status=mapping.status.value,
        action="skipped",
        required=mapping.required,
        message=_mapping_message(mapping),
    )


def _load_error_diagnostic(
    mapping: SourceTableMapping,
    exc: Exception,
) -> CrossCycleDiagnostic:
    return CrossCycleDiagnostic(
        cycle_id=mapping.cycle.cycle_id,
        cycle_label=mapping.cycle.label,
        source_family=mapping.source_family,
        source_table=mapping.source_table,
        stage="load",
        status="load_error",
        action="skipped",
        required=mapping.required,
        message=str(exc),
    )


def _loaded_table_diagnostic(
    mapping: SourceTableMapping,
    frame: pd.DataFrame,
    *,
    key: str,
) -> CrossCycleDiagnostic:
    key_counts = _key_counts(frame, key=key)
    return CrossCycleDiagnostic(
        cycle_id=mapping.cycle.cycle_id,
        cycle_label=mapping.cycle.label,
        source_family=mapping.source_family,
        source_table=mapping.source_table,
        stage="load",
        status="loaded",
        action="loaded",
        required=mapping.required,
        row_count=int(frame.shape[0]),
        column_count=int(frame.shape[1]),
        **key_counts,
    )


def _key_error_diagnostic(
    mapping: SourceTableMapping,
    frame: pd.DataFrame,
    key: str,
    exc: Exception,
) -> CrossCycleDiagnostic:
    key_counts = _key_counts(frame, key=key)
    return CrossCycleDiagnostic(
        cycle_id=mapping.cycle.cycle_id,
        cycle_label=mapping.cycle.label,
        source_family=mapping.source_family,
        source_table=mapping.source_table,
        stage="load",
        status="key_error",
        action="skipped",
        required=mapping.required,
        row_count=int(frame.shape[0]),
        column_count=int(frame.shape[1]),
        message=str(exc),
        **key_counts,
    )


def _merge_diagnostics(
    cycle: NHANESCycle,
    merge_diagnostics: pd.DataFrame,
    *,
    table_mappings: list[SourceTableMapping],
) -> list[CrossCycleDiagnostic]:
    families_by_table = {
        mapping.source_table: mapping.source_family
        for mapping in table_mappings
    }
    output: list[CrossCycleDiagnostic] = []
    for row in merge_diagnostics.to_dict(orient="records"):
        table = str(row["table"])
        output.append(
            CrossCycleDiagnostic(
                cycle_id=cycle.cycle_id,
                cycle_label=cycle.label,
                source_family=families_by_table.get(table),
                source_table=table,
                stage="merge",
                status="merged",
                action=str(row["join"]),
                required=True,
                row_count=int(row["right_rows"]),
                column_count=int(row["right_columns"]),
                duplicate_key_count=int(row["duplicate_key_count"]),
                missing_key_count=int(row["missing_key_count"]),
                output_rows=int(row["output_rows"]),
                output_columns=int(row["output_columns"]),
            )
        )
    return output


def _annotate_cycle_columns(
    frame: pd.DataFrame,
    *,
    cycle: NHANESCycle,
    cycle_id_column: str,
    cycle_label_column: str,
    cycle_start_year_column: str,
    cycle_end_year_column: str,
) -> pd.DataFrame:
    annotated = frame.copy()
    annotated[cycle_id_column] = cycle.cycle_id
    annotated[cycle_label_column] = cycle.label
    annotated[cycle_start_year_column] = cycle.start_year
    annotated[cycle_end_year_column] = cycle.end_year
    return annotated


def _key_counts(frame: pd.DataFrame, *, key: str) -> dict[str, int | bool | None]:
    has_key = key in frame.columns
    return {
        "has_key": has_key,
        "missing_key_count": int(frame[key].isna().sum()) if has_key else None,
        "duplicate_key_count": (
            int(frame[key].duplicated(keep=False).sum()) if has_key else None
        ),
    }


def _mapping_message(mapping: SourceTableMapping) -> str | None:
    caveats = "; ".join(mapping.caveats)
    if mapping.reason and caveats:
        return f"{mapping.reason} {caveats}"
    return mapping.reason or caveats or None


def _diagnostics_to_dataframe(
    diagnostics: list[CrossCycleDiagnostic],
) -> pd.DataFrame:
    columns = list(CrossCycleDiagnostic.__dataclass_fields__)
    return pd.DataFrame(
        [asdict(diagnostic) for diagnostic in diagnostics],
        columns=columns,
    )


__all__ = [
    "CrossCycleBuildResult",
    "CrossCycleDiagnostic",
    "build_cross_cycle_participant_table",
]
