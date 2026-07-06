"""JSON metadata bundle loading utilities."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .catalog import MetadataCatalog
from .models import (
    CycleMetadata,
    IngestionStatusMetadata,
    MissingCodeMetadata,
    SourceSnapshotMetadata,
    TableKeyMetadata,
    TableMetadata,
    ValueLabelMetadata,
    VariableMetadata,
)


def _records(data: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    records = data.get(key, [])
    if not isinstance(records, list):
        raise ValueError(f"Expected metadata field {key!r} to be a list")
    return records


def _optional_mapping(value: object, *, field_name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected metadata field {field_name!r} to be an object")
    return value


def _source_snapshots(
    data: Mapping[str, Any],
) -> dict[str, SourceSnapshotMetadata]:
    snapshots: dict[str, SourceSnapshotMetadata] = {}
    for record in _records(data, "source_snapshots"):
        snapshot = SourceSnapshotMetadata(
            snapshot_id=str(record["snapshot_id"]),
            source_kind=str(record["source_kind"]),
            source_url=str(record["source_url"]),
            collection_date=record.get("collection_date"),
            source_version=record.get("source_version"),
            generated_at=record.get("generated_at"),
            description=record.get("description"),
        )
        snapshots[snapshot.snapshot_id] = snapshot
    return snapshots


def _cycles(data: Mapping[str, Any]) -> dict[str, CycleMetadata]:
    cycles: dict[str, CycleMetadata] = {}
    for record in _records(data, "cycles"):
        cycle = CycleMetadata(
            name=str(record["name"]),
            start_year=int(record["start_year"]),
            end_year=int(record["end_year"]),
            suffix=str(record["suffix"]),
            cycle_id=record.get("cycle_id"),
        )
        cycles[cycle.name] = cycle
    return cycles


def _table_key(record: Mapping[str, Any]) -> TableKeyMetadata | None:
    key_record = _optional_mapping(record.get("table_key"), field_name="table_key")
    if key_record is None:
        return None
    return TableKeyMetadata(
        key_columns=tuple(str(column) for column in key_record["key_columns"]),
        is_unique=key_record.get("is_unique"),
        seqn_is_unique=key_record.get("seqn_is_unique"),
        supports_person_join=key_record.get("supports_person_join"),
        notes=key_record.get("notes"),
    )


def _ingestion_status(
    data: Mapping[str, Any],
) -> dict[str, list[IngestionStatusMetadata]]:
    statuses: dict[str, list[IngestionStatusMetadata]] = defaultdict(list)
    for record in _records(data, "ingestion_status"):
        status = IngestionStatusMetadata(
            table_name=str(record["table_name"]),
            stage=str(record["stage"]),
            status=str(record["status"]),
            message=record.get("message"),
            checked_at=record.get("checked_at"),
            source_url=record.get("source_url"),
        )
        statuses[status.table_name.upper()].append(status)
    return statuses


def _tables(
    data: Mapping[str, Any],
    *,
    cycles: Mapping[str, CycleMetadata],
    snapshots: Mapping[str, SourceSnapshotMetadata],
    statuses: Mapping[str, list[IngestionStatusMetadata]],
) -> dict[str, TableMetadata]:
    tables: dict[str, TableMetadata] = {}
    for record in _records(data, "tables"):
        cycle = cycles[str(record["cycle"])]
        snapshot_id = record.get("source_snapshot_id")
        snapshot = snapshots.get(str(snapshot_id)) if snapshot_id else None
        table = TableMetadata(
            name=str(record["name"]),
            description=str(record["description"]),
            component=str(record["component"]),
            cycle=cycle,
            file_url=str(record["file_url"]),
            table_id=record.get("table_id"),
            doc_url=record.get("doc_url"),
            use_constraints=record.get("use_constraints"),
            source_snapshot=snapshot,
            table_key=_table_key(record),
            ingestion_status=tuple(statuses.get(str(record["name"]).upper(), ())),
        )
        tables[table.name.upper()] = table
    return tables


def _value_labels(record: Mapping[str, Any]) -> tuple[ValueLabelMetadata, ...]:
    return tuple(
        ValueLabelMetadata(code=item["code"], label=str(item["label"]))
        for item in record.get("value_labels", [])
    )


def _missing_codes(record: Mapping[str, Any]) -> tuple[MissingCodeMetadata, ...]:
    return tuple(
        MissingCodeMetadata(
            code=item["code"],
            meaning=str(item["meaning"]),
            source_label=item.get("source_label"),
            action=str(item.get("action", "missing")),
        )
        for item in record.get("missing_codes", [])
    )


def catalog_from_json(data: Mapping[str, Any]) -> MetadataCatalog:
    """Build a :class:`MetadataCatalog` from a JSON-compatible mapping.

    Parameters
    ----------
    data
        JSON-compatible metadata bundle. The initial Phase 2 bundle format
        contains ``source_snapshots``, ``cycles``, ``tables``, ``variables``,
        and optional ``ingestion_status`` records.

    Returns
    -------
    MetadataCatalog
        In-memory catalog using the same public lookup API as the hand-curated
        Phase 1 sample.
    """

    snapshots = _source_snapshots(data)
    cycles = _cycles(data)
    statuses = _ingestion_status(data)
    tables = _tables(data, cycles=cycles, snapshots=snapshots, statuses=statuses)

    variables: list[VariableMetadata] = []
    for record in _records(data, "variables"):
        table = tables[str(record["table"]).upper()]
        variables.append(
            VariableMetadata(
                name=str(record["name"]),
                description=str(record["description"]),
                table=table,
                data_type=str(record.get("data_type", record.get("type", ""))),
                unit=record.get("unit"),
                variable_id=record.get("variable_id"),
                sas_label=record.get("sas_label"),
                english_text=record.get("english_text"),
                target=record.get("target"),
                source_variable_order=record.get("source_variable_order"),
                value_labels=_value_labels(record),
                missing_code_actions=_missing_codes(record),
            )
        )
    return MetadataCatalog(variables)


def load_catalog_json(path: str | Path) -> MetadataCatalog:
    """Load a JSON metadata bundle from disk.

    Parameters
    ----------
    path
        Path to a UTF-8 encoded JSON metadata bundle.

    Returns
    -------
    MetadataCatalog
        Catalog built from the JSON bundle.
    """

    with Path(path).open("r", encoding="utf-8") as source:
        return catalog_from_json(json.load(source))


__all__ = ["catalog_from_json", "load_catalog_json"]
