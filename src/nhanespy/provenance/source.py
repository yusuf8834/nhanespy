"""Build source provenance records for downloaded NHANES tables.

These experimental public helpers create dictionary records suitable for CSV or
JSON manifests. They are intentionally lightweight: they summarize table and
variable source metadata without owning a full study workflow.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from nhanespy.cache import cached_xpt_path
from nhanespy.download import (
    PublicTable,
    PublicVariable,
    normalize_table_name,
    table_document_url,
    table_file_url,
)


def audit_participant_table(
    frame: pd.DataFrame,
    *,
    key: str = "SEQN",
) -> dict[str, Any]:
    """Return row, column, and participant-key diagnostics for a table.

    Parameters
    ----------
    frame
        DataFrame to audit.
    key
        Participant key to inspect. Defaults to ``"SEQN"``.

    Returns
    -------
    dict
        Row/column counts plus key-presence, missing-key, duplicate-key, and
        likely key-behavior fields.
    """

    has_key = key in frame.columns
    missing_key_count = (
        int(frame[key].isna().sum()) if has_key else None
    )
    duplicate_key_count = (
        int(frame[key].duplicated(keep=False).sum()) if has_key else None
    )
    unique_key_count = (
        int(frame[key].nunique(dropna=True)) if has_key else None
    )
    likely_key_behavior = "missing_key"
    if has_key:
        if missing_key_count:
            likely_key_behavior = "has_missing_keys"
        elif duplicate_key_count:
            likely_key_behavior = "duplicate_seqn_rows"
        else:
            likely_key_behavior = "unique_seqn"

    return {
        "row_count": int(frame.shape[0]),
        "column_count": int(frame.shape[1]),
        "key": key,
        "has_key": bool(has_key),
        "missing_key_count": missing_key_count,
        "duplicate_key_count": duplicate_key_count,
        "unique_key_count": unique_key_count,
        "likely_key_behavior": likely_key_behavior,
    }


def source_table_record(
    table_name: str,
    frame: pd.DataFrame,
    *,
    public_table: PublicTable | None = None,
    cache_dir: str | Path | None = None,
    key: str = "SEQN",
) -> dict[str, Any]:
    """Build one table-level source manifest row.

    Parameters
    ----------
    table_name
        NHANES table name, with or without case normalization.
    frame
        Loaded table data used for row, column, and key diagnostics.
    public_table
        Optional manifest metadata from ``list_public_tables``.
    cache_dir
        Optional cache root used to report the expected cached XPT path.
    key
        Participant key to audit. Defaults to ``"SEQN"``.

    Returns
    -------
    dict
        Table provenance fields, source/documentation URLs, cache path, status,
        and participant-key audit fields.
    """

    table = normalize_table_name(table_name)
    data_url = public_table.data_url if public_table and public_table.data_url else (
        table_file_url(table)
    )
    doc_url = public_table.doc_url if public_table and public_table.doc_url else (
        table_document_url(table)
    )
    audit = audit_participant_table(frame, key=key)
    return {
        "table": table,
        "description": public_table.description if public_table else None,
        "component": public_table.component if public_table else None,
        "years": public_table.years if public_table else None,
        "source_url": data_url,
        "documentation_url": doc_url,
        "cache_path": str(cached_xpt_path(data_url, cache_dir=cache_dir)),
        "date_published": public_table.date_published if public_table else None,
        "use_constraints": public_table.use_constraints if public_table else None,
        "status": public_table.status if public_table else "available",
        **audit,
    }


def source_variable_record(
    variable: PublicVariable,
    *,
    table_metadata: Mapping[str, PublicTable] | None = None,
) -> dict[str, Any]:
    """Build one variable-level source manifest row.

    Parameters
    ----------
    variable
        Public variable manifest record.
    table_metadata
        Optional mapping from table name to public table metadata used to fill
        missing table-level fields.

    Returns
    -------
    dict
        Variable provenance fields suitable for a source-variable manifest.
    """

    table = normalize_table_name(variable.table)
    table_record = (table_metadata or {}).get(table)
    return {
        "table": table,
        "variable": variable.name,
        "description": variable.description,
        "table_description": variable.table_description
        or (table_record.description if table_record else None),
        "component": variable.component
        or (table_record.component if table_record else None),
        "begin_year": variable.begin_year,
        "end_year": variable.end_year,
        "use_constraints": variable.use_constraints
        or (table_record.use_constraints if table_record else None),
    }


__all__ = [
    "audit_participant_table",
    "source_table_record",
    "source_variable_record",
]
