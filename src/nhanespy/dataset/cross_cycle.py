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
    SHARED_COLUMN_SEPARATOR,
    SharedColumnWarning,
    _merge_participant_tables,
    _shared_column_renames,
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
    contributed. If the within-cycle merge produced column names other than
    the ones the builder expected, the affected columns are left out of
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
        ``"deferred"``, ``"load_error"``, ``"key_error"``, or
        ``"merge_error"``.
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
        Human-readable detail for skipped mappings or errors. On ``"merged"``
        rows, the columns renamed because another table of the cycle has
        them (``"... RHD018 -> RHD018__MCQ"``).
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
        table itself. The two differ only for a variable that two tables of
        one cycle share, which is kept once per table as ``NAME__FAMILY``
        (``RHD018__MCQ`` from ``P_MCQ``, ``RHD018__RHQ`` from ``P_RHQ``; see
        :func:`build_cross_cycle_participant_table`).
        :func:`nhanespy.cleaning.apply_special_codes_by_source` uses both.
        Tables of a cycle whose merge failed with ``errors="ignore"`` have no
        row.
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
        ``"raise"`` raises on load failures, unsafe participant keys, or a
        failed within-cycle merge. ``"ignore"`` records diagnostics and
        skips failing source tables. If the merge of a cycle's tables fails
        (for example ``SEQN`` is numeric in one table and text in another),
        ``"ignore"`` leaves that whole cycle out of ``data`` and ``sources``
        and adds one diagnostics row per table with stage ``"merge"``,
        status ``"merge_error"``, and action ``"skipped"``. In both modes,
        a table that CDC never published for a cycle is skipped as described
        under ``published_tables``.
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
        family or table name, or when a cycle's tables cannot be merged; the
        message names the cycle and the tables.
    TypeError
        If ``mappings`` contains unsupported record types.

    Warns
    -----
    UnpublishedTableWarning
        If tables CDC never published were skipped.
    SharedColumnWarning
        If a variable is found in more than one table of a cycle.
    ColumnProvenanceWarning
        If some ``data`` columns cannot be traced to one source table.

    Notes
    -----
    Some variables appear in two tables of one cycle, for example ``RHD018``
    in both ``MCQ_J`` and ``RHQ_J``, or a subsample weight such as
    ``WTSAPRP`` in several laboratory tables. Each table's copy is kept
    under ``NAME__FAMILY`` (``RHD018__MCQ`` and ``RHD018__RHQ``), with the
    table name instead of the family if two tables of the cycle share a
    family. The copies are not compared or combined: ``RHD018`` is filled
    in ``MCQ_J`` and ``RHQ_J`` for different participants, so dropping either
    copy would lose data. A variable renamed in one cycle is renamed in every
    cycle of the build, so each table's copy keeps one name across cycles.
    The merge diagnostics ``message`` lists the renames, and one
    :class:`SharedColumnWarning` names them. Combine the copies yourself if
    they mean the same thing, for example
    ``data["RHD018"] = data["RHD018__RHQ"].combine_first(data["RHD018__MCQ"])``.
    NHANESPy 0.2.0 and earlier used pandas' ``_x``/``_y`` suffixes here.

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
    loaded_cycles: list[_LoadedCycle] = []

    for cycle, cycle_mappings in _group_by_cycle(table_mappings).items():
        loaded = _LoadedCycle(cycle, cycle_mappings)
        loaded_cycles.append(loaded)
        for mapping in cycle_mappings:
            if mapping.status not in AVAILABLE_STATUSES:
                loaded.diagnostics.append(_skipped_mapping_diagnostic(mapping))
                continue

            try:
                frame = _load_source_table(mapping.source_table, loader)
            except Exception as exc:
                gap_status, check_note = publication.gap_status(mapping)
                if gap_status is not None:
                    loaded.diagnostics.append(
                        _unpublished_table_diagnostic(mapping, gap_status, exc)
                    )
                    unpublished.append(mapping)
                    continue
                loaded.diagnostics.append(_load_error_diagnostic(mapping, exc))
                if errors == "raise":
                    raise ValueError(
                        f"Could not load table {mapping.source_table} "
                        f"for cycle {mapping.cycle.label}: {exc}{check_note}"
                    ) from exc
                continue

            loaded.diagnostics.append(_loaded_table_diagnostic(mapping, frame, key=key))
            try:
                validate_one_row_per_participant(
                    frame,
                    table=mapping.source_table,
                    key=key,
                )
            except ValueError as exc:
                loaded.diagnostics.append(
                    _key_error_diagnostic(mapping, frame, key, exc)
                )
                if errors == "raise":
                    raise
                continue

            loaded.tables[mapping.source_table] = frame.copy()
            source = source_table_record(mapping.source_table, frame, key=key)
            loaded.source_rows[mapping.source_table] = {
                "cycle_id": mapping.cycle.cycle_id,
                "cycle_label": mapping.cycle.label,
                "source_family": mapping.source_family,
                **source,
            }

    # A variable found in two tables of any one cycle is renamed in every
    # cycle, so each table's copy keeps one name across the whole build.
    shared = _shared_columns(loaded_cycles, key=key)
    renamed_by_column: dict[str, set[str]] = {}
    for loaded in loaded_cycles:
        cycle = loaded.cycle
        diagnostics.extend(loaded.diagnostics)
        if not loaded.tables:
            continue

        labels = _table_labels(loaded.tables, loaded.mappings)
        try:
            renames = _shared_column_renames(
                loaded.tables,
                key=key,
                labels=labels,
                shared=shared,
            )
            merged, merge_diagnostics = _merge_participant_tables(
                loaded.tables,
                key=key,
                join=join,
                renames=renames,
            )
        except Exception as exc:
            diagnostics.extend(_merge_error_diagnostics(loaded, exc))
            if errors == "raise":
                raise ValueError(
                    f"Could not merge tables {', '.join(loaded.tables)} "
                    f"for cycle {cycle.label}: {exc}"
                ) from exc
            continue

        for table_name, table_renames in renames.items():
            for column in table_renames:
                renamed_by_column.setdefault(str(column), set()).add(labels[table_name])
        contributed, untraced = _contributed_columns(
            loaded.tables, merged, key=key, renames=renames
        )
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
            loaded.source_rows[table_name]["columns"] = columns
            loaded.source_rows[table_name]["source_columns"] = table_columns
        source_rows.extend(loaded.source_rows.values())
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
                table_mappings=loaded.mappings,
                renames=renames,
            )
        )

    if renamed_by_column:
        described = "; ".join(
            f"{column} ({', '.join(sorted(families))})"
            for column, families in sorted(renamed_by_column.items())
        )
        warnings.warn(
            "Variable(s) found in more than one table of a cycle were kept "
            f"once per table as NAME{SHARED_COLUMN_SEPARATOR}FAMILY: "
            f"{described}. See result.sources and result.diagnostics.",
            SharedColumnWarning,
            stacklevel=2,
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


@dataclass(slots=True)
class _LoadedCycle:
    """Tables, provenance rows, and diagnostics loaded for one cycle."""

    cycle: NHANESCycle
    mappings: list[SourceTableMapping]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    source_rows: dict[str, dict[str, object]] = field(default_factory=dict)
    diagnostics: list[CrossCycleDiagnostic] = field(default_factory=list)


def _shared_columns(loaded_cycles: list[_LoadedCycle], *, key: str) -> set[str]:
    """Return non-key column names found in two or more tables of a cycle."""

    shared: set[str] = set()
    for loaded in loaded_cycles:
        seen: set[str] = set()
        for frame in loaded.tables.values():
            for column in frame.columns:
                if column == key:
                    continue
                if column in seen:
                    shared.add(column)
                seen.add(column)
    return shared


def _table_labels(
    tables: Mapping[str, pd.DataFrame],
    mappings: list[SourceTableMapping],
) -> dict[str, str]:
    """Label each table by its source family, or its name if not unique."""

    families = {mapping.source_table: mapping.source_family for mapping in mappings}
    labels = {table: str(families.get(table) or table) for table in tables}
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    return {
        table: label if counts[label] == 1 else table
        for table, label in labels.items()
    }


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
    renames: Mapping[str, Mapping[str, str]],
) -> list[CrossCycleDiagnostic]:
    mappings_by_table = {mapping.source_table: mapping for mapping in table_mappings}
    output: list[CrossCycleDiagnostic] = []
    for row in merge_diagnostics.to_dict(orient="records"):
        table = str(row["table"])
        mapping = mappings_by_table.get(table)
        table_renames = renames.get(table)
        output.append(
            CrossCycleDiagnostic(
                cycle_id=cycle.cycle_id,
                cycle_label=cycle.label,
                source_family=mapping.source_family if mapping else None,
                source_table=table,
                stage="merge",
                status="merged",
                action=str(row["join"]),
                required=mapping.required if mapping else True,
                row_count=int(row["right_rows"]),
                column_count=int(row["right_columns"]),
                duplicate_key_count=int(row["duplicate_key_count"]),
                missing_key_count=int(row["missing_key_count"]),
                output_rows=int(row["output_rows"]),
                output_columns=int(row["output_columns"]),
                message=(
                    "Renamed column(s) shared with another table of this "
                    "cycle: "
                    + ", ".join(
                        f"{column} -> {renamed}"
                        for column, renamed in table_renames.items()
                    )
                    if table_renames
                    else None
                ),
            )
        )
    return output


def _merge_error_diagnostics(
    loaded: _LoadedCycle,
    exc: Exception,
) -> list[CrossCycleDiagnostic]:
    mappings_by_table = {mapping.source_table: mapping for mapping in loaded.mappings}
    message = (
        f"Could not merge tables {', '.join(loaded.tables)} for cycle "
        f"{loaded.cycle.label}: {exc}. No rows of this cycle are in "
        "result.data."
    )
    return [
        CrossCycleDiagnostic(
            cycle_id=loaded.cycle.cycle_id,
            cycle_label=loaded.cycle.label,
            source_family=mappings_by_table[table].source_family,
            source_table=table,
            stage="merge",
            status="merge_error",
            action="skipped",
            required=mappings_by_table[table].required,
            row_count=int(frame.shape[0]),
            column_count=int(frame.shape[1]),
            message=message,
        )
        for table, frame in loaded.tables.items()
    ]


def _contributed_columns(
    tables: Mapping[str, pd.DataFrame],
    merged: pd.DataFrame,
    *,
    key: str,
    renames: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, tuple[tuple[str, ...], tuple[str, ...]]], list[str]]:
    """Return the merged-output columns each source table contributed.

    Shared non-key columns are renamed before the merge (``RHD018`` in
    ``P_MCQ`` and ``P_RHQ`` becomes ``RHD018__MCQ`` and ``RHD018__RHQ``);
    ``renames`` gives those new names per table. This returns, per table, its
    output columns (key excluded) and the matching column names in the table
    itself, plus the output columns that could not be traced to one table
    (empty unless the merged columns disagree with ``renames``).
    """

    owners: list[tuple[str, str, str]] = [  # (output, table, source column)
        (
            str(renames.get(table_name, {}).get(column, column)),
            table_name,
            str(column),
        )
        for table_name, frame in tables.items()
        for column in frame.columns
        if column != key
    ]

    output_columns = {str(column) for column in merged.columns if column != key}
    if {output for output, _, _ in owners} != output_columns:
        # The merge did not produce the expected names: keep only columns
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
