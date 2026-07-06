"""Join-safety diagnostics for NHANES dataset building."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nhanespy.metadata import TableMetadata

JOIN_KEY = "SEQN"


@dataclass(frozen=True, slots=True)
class TableJoinDiagnostic:
    """Describe table-level join safety for dataset building."""

    table_name: str
    severity: str
    code: str
    message: str
    key_columns: tuple[str, ...] = ()


def table_key_diagnostic(table: TableMetadata) -> TableJoinDiagnostic | None:
    """Return a metadata-driven diagnostic when a table is unsafe to join.

    Parameters
    ----------
    table
        Table metadata containing optional table-key information.

    Returns
    -------
    TableJoinDiagnostic or None
        Diagnostic when key metadata is missing or indicates that a
        person-level ``SEQN`` join is unsafe. ``None`` means metadata says the
        table is safe for one-row-per-``SEQN`` joins.
    """

    table_key = table.table_key
    if table_key is None:
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="unknown_table_key",
            message=(
                f"Table {table.name} has no table-key metadata. "
                "NHANESPy cannot confirm that joining on SEQN is safe."
            ),
        )

    if table_key.key_columns != (JOIN_KEY,):
        keys = ", ".join(table_key.key_columns)
        notes = f" Notes: {table_key.notes}" if table_key.notes else ""
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="unsupported_table_key",
            message=(
                f"Table {table.name} uses key columns [{keys}], not SEQN alone. "
                "Person-level dataset building does not support this table yet."
                f"{notes}"
            ),
            key_columns=table_key.key_columns,
        )

    if table_key.is_unique is False or table_key.seqn_is_unique is False:
        notes = f" Notes: {table_key.notes}" if table_key.notes else ""
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="non_unique_seqn_key",
            message=(
                f"Table {table.name} metadata says SEQN is not a verified "
                f"unique key.{notes}"
            ),
            key_columns=table_key.key_columns,
        )

    if table_key.supports_person_join is False:
        notes = f" Notes: {table_key.notes}" if table_key.notes else ""
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="person_join_not_supported",
            message=(
                f"Table {table.name} metadata says person-level joins are not "
                f"supported.{notes}"
            ),
            key_columns=table_key.key_columns,
        )

    return None


def frame_key_diagnostic(
    frame: pd.DataFrame,
    *,
    table: TableMetadata,
    key_column: str = JOIN_KEY,
) -> TableJoinDiagnostic | None:
    """Return a diagnostic for loaded table key-column problems.

    Parameters
    ----------
    frame
        Loaded NHANES source table.
    table
        Table metadata for diagnostics.
    key_column
        Join key to validate. Defaults to ``"SEQN"``.

    Returns
    -------
    TableJoinDiagnostic or None
        Diagnostic for missing or duplicated key values, or ``None`` when the
        loaded frame is one-row-per-key.
    """

    if key_column not in frame.columns:
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="missing_join_key",
            message=(
                f"Table {table.name} is missing join key {key_column}. "
                "It cannot be merged into a person-level dataset."
            ),
            key_columns=(key_column,),
        )

    duplicates = int(frame[key_column].duplicated().sum())
    if duplicates:
        return TableJoinDiagnostic(
            table_name=table.name,
            severity="error",
            code="duplicate_join_key",
            message=(
                f"Table {table.name} has duplicate {key_column} values "
                f"({duplicates} duplicate rows). Joining would multiply rows."
            ),
            key_columns=(key_column,),
        )

    return None


__all__ = [
    "JOIN_KEY",
    "TableJoinDiagnostic",
    "frame_key_diagnostic",
    "table_key_diagnostic",
]
