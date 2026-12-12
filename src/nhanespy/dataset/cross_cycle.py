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

import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Literal

import pandas as pd

from nhanespy.cycles import NHANESCycle, cycle_for_table, normalize_cycle
from nhanespy.download import PublicTable, list_public_tables, normalize_table_name
from nhanespy.download import table as load_nhanes_table
from nhanespy.mapping import (
    AVAILABLE_STATUSES,
    MappingRecord,
    MappingStatus,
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
PublishedTables = Iterable[str | PublicTable] | Literal["auto"] | None


class UnpublishedTableWarning(UserWarning):
    """Warn that requested NHANES tables were skipped as never published.

    :func:`build_cross_cycle_participant_table` emits this warning once per
    build, naming every skipped table, when a requested table failed to load
    and the CDC public table manifest shows that it was never published for
    that cycle (or was withdrawn).
    """


class ColumnProvenanceWarning(UserWarning):
    """Warn that some output columns could not be traced to a source table.

    :func:`build_cross_cycle_participant_table` records in
    ``result.sources["columns"]`` which ``data`` columns each table
    contributed. If the within-cycle merge renamed columns in a way the
    builder could not reproduce, the affected columns are left out of
    ``columns``, so
    :func:`nhanespy.cleaning.apply_special_codes_by_source` will not clean
    them. This warning names them.
    """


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
        Source-table provenance rows for successfully loaded source tables,
        one per cycle and table. ``columns`` is a tuple of the ``data``
        columns that table contributed (the participant key excluded), and
        ``source_columns`` gives, in the same order, each one's name in the
        table itself. The two differ only when two tables of one cycle share
        a non-key variable and the within-cycle merge added pandas' ``_x`` /
        ``_y`` suffixes (``RHD018_x`` from ``P_MCQ``, ``RHD018_y`` from
        ``P_RHQ``). :func:`nhanespy.cleaning.apply_special_codes_by_source`
        uses both.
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
    published_tables: PublishedTables = "auto",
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
        In both modes, a table that CDC never published for a cycle is
        skipped as described under ``published_tables``.
    published_tables
        Which tables CDC published, used only after a table fails to load to
        tell an expected gap (for example ``BPXO_I``: the oscillometric blood
        pressure table starts in 2017) from a real failure.

        ``"auto"`` (default) fetches the CDC public table manifest
        (:func:`nhanespy.download.list_public_tables`, cached like other
        manifest pages) the first time a table fails, but only when the
        default CDC loader is used (``table_loader`` omitted or
        :func:`nhanespy.download.table`). Custom loaders, such as the
        in-memory mappings used in tests and notebooks, keep the plain
        load-error behavior. An iterable of table names or
        :class:`nhanespy.download.PublicTable` records (for example the
        output of ``nhanespy.manifest()``) is used as the published list
        with any loader and without network access. ``None`` turns the check
        off so every load failure is handled by ``errors``.

        A failed table is skipped instead of raised when the list contains
        at least one table for the same cycle but not this table, or lists
        it as withdrawn. Its diagnostics row gets status ``"table_unavailable"``
        (or ``"withdrawn"``) and action ``"skipped"``, and one
        :class:`UnpublishedTableWarning` names all skipped tables. If the
        manifest itself cannot be fetched, the original load error is
        handled by ``errors`` exactly as without this check.

    Returns
    -------
    CrossCycleBuildResult
        Combined data, diagnostics, source provenance, and mapping audit table.

    Raises
    ------
    ValueError
        If no mappings can be constructed, ``errors`` is invalid, or a required
        source table fails to load or validate while ``errors="raise"``. Also
        raised with ``errors="raise"`` when a source family was never
        published in any requested cycle, which usually means a misspelled
        family or table name.
    TypeError
        If ``mappings`` contains unsupported record types.

    Notes
    -----
    R ``nhanesA::nhanes`` loads one table at a time and returns a data frame.
    This Python builder is intentionally stricter: it rejects missing or
    duplicate participant keys before merging and returns diagnostics/provenance
    alongside the combined DataFrame. The output is a repeated
    cross-sectional table, not a longitudinal panel.

    Examples
    --------
    Blood pressure moved from ``BPX`` to ``BPXO`` in 2017-March 2020, so
    ``BPXO_I`` and ``P_BPX`` were never published. They are skipped with
    a warning, while any other failure still raises:

    >>> result = build_cross_cycle_participant_table(  # doctest: +SKIP
    ...     cycles=["2015-2016", "2017-2020"],
    ...     source_families=["DEMO", "BPX", "BPXO"],
    ... )
    >>> result.diagnostics.query("status == 'table_unavailable'")  # doctest: +SKIP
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
    publication = _PublicationCheck.from_option(published_tables, loader=loader)

    diagnostics: list[CrossCycleDiagnostic] = []
    unpublished: list[SourceTableMapping] = []
    source_rows: list[dict[str, object]] = []
    combined_frames: list[pd.DataFrame] = []

    for cycle, cycle_mappings in _group_by_cycle(table_mappings).items():
        loaded_tables: dict[str, pd.DataFrame] = {}
        cycle_source_rows: dict[str, dict[str, object]] = {}
        for mapping in cycle_mappings:
            if mapping.status not in AVAILABLE_STATUSES:
                diagnostics.append(_skipped_mapping_diagnostic(mapping))
                continue

            try:
                frame = _load_source_table(mapping.source_table, loader)
            except Exception as exc:
                gap_status, check_note = publication.gap_status(mapping)
                if gap_status is not None:
                    diagnostics.append(
                        _unpublished_table_diagnostic(mapping, gap_status, exc)
                    )
                    unpublished.append(mapping)
                    continue
                diagnostics.append(_load_error_diagnostic(mapping, exc))
                if errors == "raise":
                    raise ValueError(
                        f"Could not load table {mapping.source_table} "
                        f"for cycle {mapping.cycle.label}: {exc}{check_note}"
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
            cycle_source_rows[mapping.source_table] = {
                "cycle_id": mapping.cycle.cycle_id,
                "cycle_label": mapping.cycle.label,
                "source_family": mapping.source_family,
                **source,
            }
            source_rows.append(cycle_source_rows[mapping.source_table])

        if not loaded_tables:
            continue

        merged, merge_diagnostics = build_participant_table(
            loaded_tables,
            key=key,
            join=join,
        )
        contributed, untraced = _contributed_columns(loaded_tables, merged, key=key)
        if untraced:
            warnings.warn(
                f"Could not trace {len(untraced)} column(s) of "
                f"{cycle.label} to a single source table: "
                f"{', '.join(untraced)}. They are missing from "
                "result.sources['columns'], so apply_special_codes_by_source "
                "will not clean them.",
                ColumnProvenanceWarning,
                stacklevel=2,
            )
        for table_name, (columns, table_columns) in contributed.items():
            cycle_source_rows[table_name]["columns"] = columns
            cycle_source_rows[table_name]["source_columns"] = table_columns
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

    _report_unpublished_tables(
        unpublished,
        loaded_families={row["source_family"] for row in source_rows},
        errors=errors,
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


@dataclass(slots=True)
class _PublicationCheck:
    """Lazily decide whether a table that failed to load was never published.

    ``source`` is ``None`` (check disabled), ``"auto"`` (fetch the CDC public
    manifest on first use), or the caller's iterable of names/records.
    """

    source: Iterable[str | PublicTable] | Literal["auto"] | None
    _statuses: dict[str, str] | None = field(default=None, init=False)
    _cycle_ids: frozenset[str] = field(default=frozenset(), init=False)
    _fetch_error: Exception | None = field(default=None, init=False)

    @classmethod
    def from_option(
        cls,
        published_tables: PublishedTables,
        *,
        loader: TableLoader,
    ) -> _PublicationCheck:
        if isinstance(published_tables, str):
            if published_tables != "auto":
                raise ValueError(
                    "published_tables must be 'auto', None, or an iterable "
                    "of table names or PublicTable records"
                )
            if loader is not load_nhanes_table:
                return cls(None)
            return cls("auto")
        if published_tables is None:
            return cls(None)
        check = cls(published_tables)
        check._index(published_tables)
        return check

    def gap_status(
        self,
        mapping: SourceTableMapping,
    ) -> tuple[MappingStatus | None, str]:
        """Return a gap status for an unpublished table and a note for errors."""

        if self.source is None:
            return None, ""
        if self._statuses is None and self._fetch_error is None:
            try:
                self._index(
                    list_public_tables(include_restricted=True, include_withdrawn=True)
                )
            except Exception as exc:  # network, cache, or parse failure
                self._fetch_error = exc
        if self._fetch_error is not None:
            return None, (
                " (could not check the CDC public table manifest: "
                f"{self._fetch_error})"
            )

        assert self._statuses is not None
        status = self._statuses.get(str(mapping.source_table))
        if status == "available":
            return None, ""
        if status == "withdrawn":
            return MappingStatus.WITHDRAWN, ""
        if status == "restricted":
            return MappingStatus.RESTRICTED_OR_LIMITED_ACCESS, ""
        if status is None and mapping.cycle.cycle_id in self._cycle_ids:
            return MappingStatus.TABLE_UNAVAILABLE, ""
        return None, ""

    def _index(self, records: Iterable[str | PublicTable]) -> None:
        statuses: dict[str, str] = {}
        for record in records:
            if isinstance(record, PublicTable):
                name, status = record.table, record.status
            else:
                name, status = str(record), "available"
            statuses[normalize_table_name(name)] = status
        cycle_ids: set[str] = set()
        for name in statuses:
            try:
                cycle_ids.add(cycle_for_table(name).cycle_id)
            except ValueError:
                continue
        self._statuses = statuses
        self._cycle_ids = frozenset(cycle_ids)


def _report_unpublished_tables(
    unpublished: list[SourceTableMapping],
    *,
    loaded_families: set[object],
    errors: str,
) -> None:
    if not unpublished:
        return
    never_published = sorted(
        {
            mapping.source_family
            for mapping in unpublished
            if mapping.source_family not in loaded_families
        }
    )
    if never_published and errors == "raise":
        tried = ", ".join(
            mapping.source_table
            for mapping in unpublished
            if mapping.source_family in never_published
        )
        raise ValueError(
            "No requested cycle has a published table for source "
            f"family {', '.join(never_published)} (tried {tried}). "
            "Check the family name, or pass errors='ignore' to skip it."
        )
    skipped = ", ".join(
        f"{mapping.source_table} ({mapping.cycle.label})" for mapping in unpublished
    )
    warnings.warn(
        f"Skipped {len(unpublished)} NHANES table(s) that CDC did not publish "
        f"for the requested cycle: {skipped}. See result.diagnostics.",
        UnpublishedTableWarning,
        stacklevel=3,
    )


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


def _unpublished_table_diagnostic(
    mapping: SourceTableMapping,
    status: MappingStatus,
    exc: Exception,
) -> CrossCycleDiagnostic:
    reason = (
        "is listed as withdrawn in"
        if status is MappingStatus.WITHDRAWN
        else "is not listed as a public download in"
    )
    return CrossCycleDiagnostic(
        cycle_id=mapping.cycle.cycle_id,
        cycle_label=mapping.cycle.label,
        source_family=mapping.source_family,
        source_table=mapping.source_table,
        stage="load",
        status=status.value,
        action="skipped",
        required=mapping.required,
        message=(
            f"{mapping.source_table} {reason} the CDC public table manifest "
            f"for {mapping.cycle.label}; skipped. Load error: {exc}"
        ),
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


def _contributed_columns(
    tables: Mapping[str, pd.DataFrame],
    merged: pd.DataFrame,
    *,
    key: str,
) -> tuple[dict[str, tuple[tuple[str, ...], tuple[str, ...]]], list[str]]:
    """Return the merged-output columns each source table contributed.

    ``build_participant_table`` merges tables in order with pandas' default
    ``("_x", "_y")`` suffixes, so a non-key column present in two tables of
    one cycle (for example ``RHD018`` in ``P_MCQ`` and ``P_RHQ``) appears as
    ``RHD018_x`` and ``RHD018_y``. This replays that renaming on column names
    only and returns, per table, its output columns (key excluded) and the
    matching column names in the table itself, plus the output columns that
    could not be traced to one table (empty unless the replay disagrees
    with the merged columns).
    """

    owners: list[tuple[str, str, str]] = []  # (output, table, source column)
    for table_name, frame in tables.items():
        incoming = [str(column) for column in frame.columns if column != key]
        overlap = {output for output, _, _ in owners} & set(incoming)
        owners = [
            (f"{output}_x" if output in overlap else output, table, source)
            for output, table, source in owners
        ]
        owners.extend(
            (f"{column}_y" if column in overlap else column, table_name, column)
            for column in incoming
        )

    output_columns = {str(column) for column in merged.columns if column != key}
    if {output for output, _, _ in owners} != output_columns:
        # pandas renamed differently than replayed above: keep only columns
        # that kept their name and come from exactly one table.
        sources = [source for _, _, source in owners]
        owners = [
            (source, table, source)
            for _, table, source in owners
            if source in output_columns and sources.count(source) == 1
        ]

    contributed: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for table_name in tables:
        rows = [
            (output, source)
            for output, table, source in owners
            if table == table_name
        ]
        contributed[table_name] = (
            tuple(output for output, _ in rows),
            tuple(source for _, source in rows),
        )
    traced = {output for output, _, _ in owners}
    untraced = [
        str(column)
        for column in merged.columns
        if column != key and str(column) not in traced
    ]
    return contributed, untraced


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
    "ColumnProvenanceWarning",
    "CrossCycleBuildResult",
    "CrossCycleDiagnostic",
    "UnpublishedTableWarning",
    "build_cross_cycle_participant_table",
]
