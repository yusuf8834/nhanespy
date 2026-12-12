"""Build participant-level NHANES tables from one-row-per-person sources.

The helpers in this module are stable public APIs for merging NHANES tables
that already have one row per participant key, usually ``SEQN``. They are not
intended for long-format files such as dietary recalls or medication records
unless those files have first been aggregated to participant level.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass

import pandas as pd

JOIN_KEY = "SEQN"
SHARED_COLUMN_SEPARATOR = "__"


class SharedColumnWarning(UserWarning):
    """Warn that a variable found in several merged tables was renamed.

    When two or more tables merged into one participant table have a non-key
    column with the same name (for example ``RHD018`` in both ``P_MCQ`` and
    ``P_RHQ``), each copy is kept under ``NAME__LABEL``, where ``LABEL`` is
    the table name (:func:`build_participant_table`) or the source family
    (:func:`nhanespy.dataset.build_cross_cycle_participant_table`). This
    warning names the renamed variables.
    """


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
    renamed_columns
        Output names of this table's columns that were renamed because
        another merged table has a column with the same name, for example
        ``("RHD018__P_MCQ",)``. Empty when nothing was renamed.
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
    renamed_columns: tuple[str, ...] = ()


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
        seed/merge step. The ``renamed_columns`` diagnostics column lists the
        columns of each table that were renamed (see Notes).

    Raises
    ------
    ValueError
        If no tables are supplied, if any table fails one-row-per-participant
        validation, or if a renamed shared column would take the name of an
        existing column.

    Warns
    -----
    SharedColumnWarning
        If two or more tables have a non-key column with the same name.

    Notes
    -----
    This helper validates one-row-per-``SEQN`` inputs but does not aggregate
    long-format NHANES tables.

    A non-key column present in more than one table (for example ``RHD018``
    in both ``P_MCQ`` and ``P_RHQ``) is kept once per table, named
    ``NAME__TABLE`` (``RHD018__P_MCQ`` and ``RHD018__P_RHQ``). The copies are
    not compared or combined: they can hold different values (``RHD018`` is
    filled in ``P_MCQ`` and ``P_RHQ`` for different participants). Columns
    found in only one table keep their name. In NHANESPy 0.2.0 and earlier
    the copies got pandas' ``_x``/``_y`` suffixes, which did not say which
    table each came from, left a third copy unsuffixed, and failed with four
    copies.
    """

    renames = _shared_column_renames(tables, key=key)
    merged, diagnostics = _merge_participant_tables(
        tables, key=key, join=join, renames=renames
    )
    if renames:
        shared = sorted({column for mapping in renames.values() for column in mapping})
        warnings.warn(
            f"Column(s) found in more than one table were kept once per "
            f"table as NAME{SHARED_COLUMN_SEPARATOR}TABLE: "
            f"{_describe_renames(renames, shared)}.",
            SharedColumnWarning,
            stacklevel=2,
        )
    return merged, diagnostics


def _shared_column_renames(
    tables: Mapping[str, pd.DataFrame],
    *,
    key: str,
    labels: Mapping[str, str] | None = None,
    shared: Collection[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Return, per table, the new names of its shared non-key columns.

    ``shared`` defaults to the non-key column names found in two or more of
    ``tables``; callers may pass a larger set so that a column is renamed
    even in a group of tables where it is not shared (the cross-cycle builder
    does this to keep names stable across cycles). Each copy is renamed
    ``NAME__LABEL``, with ``labels`` defaulting to the table names.

    Raises
    ------
    ValueError
        If a new name already exists in one of the tables or two copies would
        get the same new name.
    """

    if shared is None:
        counts: dict[str, int] = {}
        for frame in tables.values():
            for column in frame.columns:
                if column != key:
                    counts[column] = counts.get(column, 0) + 1
        shared = {column for column, count in counts.items() if count > 1}
    shared = set(shared)
    if not shared:
        return {}

    renames: dict[str, dict[str, str]] = {}
    for table_name, frame in tables.items():
        label = labels.get(table_name, table_name) if labels else table_name
        table_renames = {
            column: f"{column}{SHARED_COLUMN_SEPARATOR}{label}"
            for column in frame.columns
            if column != key and column in shared
        }
        if table_renames:
            renames[table_name] = table_renames

    seen: dict[str, tuple[str, str]] = {}
    for table_name, frame in tables.items():
        table_renames = renames.get(table_name, {})
        for column in frame.columns:
            if column == key:
                continue
            output = table_renames.get(column, column)
            if output == key or output in seen:
                other_table, other_column = (
                    (table_name, key) if output == key else seen[output]
                )
                raise ValueError(
                    f"Cannot name column {column!r} of table {table_name} "
                    f"{output!r} in the merged table: column {other_column!r} "
                    f"of table {other_table} already has that name"
                )
            seen[output] = (table_name, column)
    return renames


def _merge_participant_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    key: str,
    join: str,
    renames: Mapping[str, Mapping[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate, rename shared columns, and merge ``tables`` in order."""

    if not tables:
        raise ValueError("At least one table is required")

    items = list(tables.items())
    for table_name, frame in items:
        validate_one_row_per_participant(frame, table=table_name, key=key)

    def renamed(table_name: str, frame: pd.DataFrame) -> pd.DataFrame:
        table_renames = renames.get(table_name)
        return frame.rename(columns=dict(table_renames)) if table_renames else frame

    def renamed_columns(table_name: str) -> tuple[str, ...]:
        return tuple(renames.get(table_name, {}).values())

    merged = renamed(*items[0]).copy()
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
            renamed_columns=renamed_columns(items[0][0]),
        )
    ]

    for step, (table_name, frame) in enumerate(items[1:], start=1):
        left_shape = merged.shape
        right_shape = frame.shape
        merged = pd.merge(
            merged,
            renamed(table_name, frame),
            on=key,
            how=join,
            validate="one_to_one",
        )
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
                renamed_columns=renamed_columns(table_name),
            )
        )

    return merged, pd.DataFrame([asdict(diagnostic) for diagnostic in diagnostics])


def _describe_renames(
    renames: Mapping[str, Mapping[str, str]],
    columns: Collection[str],
) -> str:
    """Describe shared columns as ``NAME (TABLE_A, TABLE_B)``."""

    parts = []
    for column in columns:
        tables = [table for table, mapping in renames.items() if column in mapping]
        parts.append(f"{column} ({', '.join(tables)})")
    return "; ".join(parts)


__all__ = [
    "JOIN_KEY",
    "MergeDiagnostic",
    "SharedColumnWarning",
    "build_participant_table",
    "validate_one_row_per_participant",
]
