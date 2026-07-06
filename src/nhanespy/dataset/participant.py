"""Build participant-level NHANES tables from one-row-per-person sources.

The helpers in this module are stable public APIs for merging NHANES tables
that already have one row per participant key, usually ``SEQN``. They are not
intended for long-format files such as dietary recalls or medication records
unless those files have first been aggregated to participant level.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

JOIN_KEY = "SEQN"


@dataclass(frozen=True, slots=True)
class MergeDiagnostic:
    """Record one participant-table merge operation.

    Attributes
    ----------
    step
        Zero-based merge step. Step ``0`` records the seed table.
    table
        Source table name used at this step.
    join
        Join strategy, or ``"seed"`` for the first table.
    left_rows, right_rows, output_rows
        Row counts before and after the merge.
    left_columns, right_columns, output_columns
        Column counts before and after the merge.
    duplicate_key_count, missing_key_count
        Key diagnostics observed in the merged output.
    """

    step: int
    table: str
    join: str
    left_rows: int
    right_rows: int
    output_rows: int
    left_columns: int
    right_columns: int
    output_columns: int
    duplicate_key_count: int
    missing_key_count: int


def validate_one_row_per_participant(
    frame: pd.DataFrame,
    *,
    table: str,
    key: str = JOIN_KEY,
) -> None:
    """Validate that a table can be joined one-to-one on a participant key.

    Parameters
    ----------
    frame
        Source table to validate.
    table
        Human-readable table name used in error messages.
    key
        Participant key column. Defaults to ``"SEQN"``.

    Raises
    ------
    ValueError
        If the key is missing, contains missing values, or contains duplicate
        rows.
    """

    if key not in frame.columns:
        raise ValueError(f"Table {table} is missing participant key {key}")

    missing = int(frame[key].isna().sum())
    if missing:
        raise ValueError(f"Table {table} has {missing} missing {key} values")

    duplicates = int(frame[key].duplicated(keep=False).sum())
    if duplicates:
        raise ValueError(f"Table {table} has {duplicates} duplicate {key} rows")


def build_participant_table(
    tables: dict[str, pd.DataFrame],
    *,
    key: str = JOIN_KEY,
    join: str = "outer",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge one-row-per-participant tables and return diagnostics.

    Parameters
    ----------
    tables
        Mapping from table name to source frame. Each frame must contain one
        row per ``key``.
    key
        Participant key. Defaults to ``"SEQN"``.
    join
        Pandas merge strategy. Defaults to ``"outer"``.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        The merged participant table and a diagnostics table with one row per
        seed/merge step.

    Raises
    ------
    ValueError
        If no tables are supplied or if any table fails one-row-per-participant
        validation.

    Notes
    -----
    This helper validates one-row-per-``SEQN`` inputs but does not aggregate
    long-format NHANES tables.
    """

    if not tables:
        raise ValueError("At least one table is required")

    items = list(tables.items())
    for table_name, frame in items:
        validate_one_row_per_participant(frame, table=table_name, key=key)

    merged = items[0][1].copy()
    diagnostics: list[MergeDiagnostic] = [
        MergeDiagnostic(
            step=0,
            table=items[0][0],
            join="seed",
            left_rows=0,
            right_rows=int(merged.shape[0]),
            output_rows=int(merged.shape[0]),
            left_columns=0,
            right_columns=int(merged.shape[1]),
            output_columns=int(merged.shape[1]),
            duplicate_key_count=0,
            missing_key_count=0,
        )
    ]

    for step, (table_name, frame) in enumerate(items[1:], start=1):
        left_shape = merged.shape
        right_shape = frame.shape
        merged = pd.merge(merged, frame, on=key, how=join, validate="one_to_one")
        diagnostics.append(
            MergeDiagnostic(
                step=step,
                table=table_name,
                join=join,
                left_rows=int(left_shape[0]),
                right_rows=int(right_shape[0]),
                output_rows=int(merged.shape[0]),
                left_columns=int(left_shape[1]),
                right_columns=int(right_shape[1]),
                output_columns=int(merged.shape[1]),
                duplicate_key_count=int(merged[key].duplicated(keep=False).sum()),
                missing_key_count=int(merged[key].isna().sum()),
            )
        )

    return merged, pd.DataFrame([asdict(diagnostic) for diagnostic in diagnostics])


__all__ = [
    "JOIN_KEY",
    "MergeDiagnostic",
    "build_participant_table",
    "validate_one_row_per_participant",
]
