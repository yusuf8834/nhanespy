"""Cycle-comparison and mapping-readiness summaries for NHANES workflows."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd

from nhanespy.dataset import (
    CrossSectionalRecipe,
    RecipeBuildResult,
    recipe_to_dataframe,
)
from nhanespy.mapping import MappingRecord, mapping_records_to_dataframe

_AVAILABLE_STATUSES = {
    "available",
    "available_via_alias",
    "available_via_fallback",
    "available_requires_derivation_rebuild",
}
_MISSING_STATUSES = {
    "table_unavailable",
    "variable_unavailable",
    "source_family_unavailable",
}
_DEFERRED_STATUSES = {"deferred"}
_RESTRICTED_STATUSES = {"restricted_or_limited_access"}
_WITHDRAWN_STATUSES = {"withdrawn"}
_ERROR_STATUSES = {"error", "load_error", "key_error"}
_FALLBACK_STATUSES = {"available_via_fallback"}
_ALIAS_STATUSES = {"available_via_alias"}
_DERIVED_REBUILD_STATUSES = {"available_requires_derivation_rebuild"}
_BLOCKING_STATUSES = (
    _MISSING_STATUSES
    | _DEFERRED_STATUSES
    | _RESTRICTED_STATUSES
    | _WITHDRAWN_STATUSES
    | _ERROR_STATUSES
)
_REVIEW_STATUSES = (
    _FALLBACK_STATUSES
    | _ALIAS_STATUSES
    | _DERIVED_REBUILD_STATUSES
)
_DEFAULT_MAPPING_GROUPS = ("cycle_id", "source_family", "harmonized_variable")
_MAPPING_GAP_COLUMNS = [
    "status",
    "count",
    "available_count",
    "missing_count",
    "deferred_count",
    "fallback_count",
    "alias_count",
    "derived_rebuild_count",
    "restricted_count",
    "withdrawn_count",
    "error_count",
    "readiness_status",
]
_CYCLE_COMPARISON_COLUMNS = [
    "cycle_id",
    "row_count",
    "variable_count",
    "available_variable_count",
    "missing_variable_count",
    "diagnostic_count",
    "readiness_status",
]
_RECIPE_READINESS_COLUMNS = [
    "section",
    "status",
    "count",
    "blocking",
    "message",
]


def mapping_gap_summary(
    records_or_frame: Iterable[MappingRecord] | pd.DataFrame,
    *,
    by: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize mapping statuses and readiness counts.

    Parameters
    ----------
    records_or_frame
        Mapping records or a DataFrame returned by
        :func:`nhanespy.mapping.mapping_records_to_dataframe`.
    by
        Optional grouping column or columns. Defaults to cycle, source family,
        and harmonized variable when those columns exist.

    Returns
    -------
    pandas.DataFrame
        One row per group/status with status counts, aggregate readiness
        counts, and a group-level ``readiness_status``.
    """

    frame = _mapping_frame(records_or_frame)
    group_columns = _mapping_group_columns(frame, by=by)
    result_columns = [*group_columns, *_MAPPING_GAP_COLUMNS]
    if frame.empty:
        return pd.DataFrame(columns=result_columns)
    _ensure_columns(frame, ("status",), parameter="records_or_frame")

    rows: list[dict[str, Any]] = []
    for group_values, group_frame in _iter_groups(frame, group_columns):
        group_row = dict(zip(group_columns, group_values, strict=True))
        counts = _status_counts(group_frame["status"])
        readiness = _readiness_status(counts)
        for status in sorted(counts, key=str):
            rows.append(
                {
                    **group_row,
                    "status": status,
                    "count": counts[status],
                    "available_count": _sum_statuses(counts, _AVAILABLE_STATUSES),
                    "missing_count": _sum_statuses(counts, _MISSING_STATUSES),
                    "deferred_count": _sum_statuses(counts, _DEFERRED_STATUSES),
                    "fallback_count": _sum_statuses(counts, _FALLBACK_STATUSES),
                    "alias_count": _sum_statuses(counts, _ALIAS_STATUSES),
                    "derived_rebuild_count": _sum_statuses(
                        counts,
                        _DERIVED_REBUILD_STATUSES,
                    ),
                    "restricted_count": _sum_statuses(counts, _RESTRICTED_STATUSES),
                    "withdrawn_count": _sum_statuses(counts, _WITHDRAWN_STATUSES),
                    "error_count": _sum_statuses(counts, _ERROR_STATUSES),
                    "readiness_status": readiness,
                }
            )
    return pd.DataFrame(rows, columns=result_columns)


def cycle_comparison_summary(
    data_or_mappings: pd.DataFrame | RecipeBuildResult,
    *,
    cycle_column: str = "nhanes_cycle_id",
) -> pd.DataFrame:
    """Summarize cycle-level data or mapping readiness.

    Parameters
    ----------
    data_or_mappings
        A data DataFrame with a cycle column, a mapping DataFrame with
        ``cycle_id`` and ``status`` columns, or a
        :class:`nhanespy.dataset.RecipeBuildResult`.
    cycle_column
        Cycle column to use for data DataFrames.

    Returns
    -------
    pandas.DataFrame
        Cycle rows with row/record counts, variable coverage, diagnostic
        counts, and a compact readiness status.
    """

    if isinstance(data_or_mappings, RecipeBuildResult):
        return _cycle_summary_from_recipe_result(
            data_or_mappings,
            cycle_column=cycle_column,
        )
    if _looks_like_mapping_frame(data_or_mappings):
        return _cycle_summary_from_mappings(data_or_mappings)
    return _cycle_summary_from_data(data_or_mappings, cycle_column=cycle_column)


def recipe_readiness_summary(
    recipe_or_result: CrossSectionalRecipe | RecipeBuildResult | pd.DataFrame,
) -> pd.DataFrame:
    """Summarize recipe inspection and build-result readiness rows.

    Parameters
    ----------
    recipe_or_result
        A :class:`nhanespy.dataset.CrossSectionalRecipe`,
        :class:`nhanespy.dataset.RecipeBuildResult`, or recipe inspection
        DataFrame returned by :func:`nhanespy.dataset.recipe_to_dataframe`.

    Returns
    -------
    pandas.DataFrame
        Rows with ``section``, ``status``, ``count``, ``blocking``, and
        ``message`` columns.
    """

    inspection, diagnostics, mappings = _recipe_inputs(recipe_or_result)
    frames = [
        _status_summary_frame(
            inspection,
            section_column="section",
            message_prefix="Recipe inspection",
        )
    ]
    if diagnostics is not None:
        frames.append(
            _status_summary_frame(
                diagnostics.assign(section="diagnostic"),
                section_column="section",
                message_prefix="Build diagnostics",
            )
        )
    if mappings is not None:
        frames.append(
            _status_summary_frame(
                mappings.assign(section="mapping"),
                section_column="section",
                message_prefix="Mapping audit",
            )
        )
    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return pd.DataFrame(columns=_RECIPE_READINESS_COLUMNS)
    return pd.concat(non_empty, ignore_index=True).loc[:, _RECIPE_READINESS_COLUMNS]


def _mapping_frame(
    records_or_frame: Iterable[MappingRecord] | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(records_or_frame, pd.DataFrame):
        return records_or_frame.copy()
    return mapping_records_to_dataframe(records_or_frame)


def _mapping_group_columns(
    frame: pd.DataFrame,
    *,
    by: str | Sequence[str] | None,
) -> tuple[str, ...]:
    if by is None:
        return tuple(column for column in _DEFAULT_MAPPING_GROUPS if column in frame)
    group_columns = _normalize_columns(by, parameter="by")
    _ensure_columns(frame, group_columns, parameter="by")
    return group_columns


def _normalize_columns(
    columns: str | Sequence[str],
    *,
    parameter: str,
) -> tuple[str, ...]:
    raw_columns = (columns,) if isinstance(columns, str) else tuple(columns)
    cleaned = tuple(
        str(column).strip()
        for column in raw_columns
        if str(column).strip()
    )
    if not cleaned:
        raise ValueError(f"At least one {parameter} column is required")
    return tuple(dict.fromkeys(cleaned))


def _ensure_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    parameter: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        formatted = ", ".join(missing)
        raise KeyError(f"{parameter} missing required columns: {formatted}")


def _iter_groups(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> list[tuple[tuple[Any, ...], pd.DataFrame]]:
    if not group_columns:
        return [((), frame)]
    groups: list[tuple[tuple[Any, ...], pd.DataFrame]] = []
    for key, group_frame in frame.groupby(
        list(group_columns),
        dropna=False,
        sort=False,
    ):
        key_tuple = key if isinstance(key, tuple) else (key,)
        groups.append((key_tuple, group_frame))
    return groups


def _status_counts(series: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for status in series.dropna().astype(str):
        counts[status] = counts.get(status, 0) + 1
    return counts


def _sum_statuses(counts: dict[str, int], statuses: set[str]) -> int:
    return sum(count for status, count in counts.items() if status in statuses)


def _readiness_status(counts: dict[str, int]) -> str:
    if _sum_statuses(counts, _BLOCKING_STATUSES):
        return "blocked"
    if _sum_statuses(counts, _REVIEW_STATUSES):
        return "review"
    if _sum_statuses(counts, _AVAILABLE_STATUSES):
        return "ready"
    return "unknown"


def _looks_like_mapping_frame(frame: pd.DataFrame) -> bool:
    return {"cycle_id", "status"}.issubset(frame.columns)


def _cycle_summary_from_mappings(frame: pd.DataFrame) -> pd.DataFrame:
    _ensure_columns(frame, ("cycle_id", "status"), parameter="data_or_mappings")
    if frame.empty:
        return pd.DataFrame(columns=_CYCLE_COMPARISON_COLUMNS)
    rows: list[dict[str, Any]] = []
    for cycle_id, group in frame.groupby("cycle_id", dropna=False, sort=False):
        variable_rows = group[
            group.get("record_type", pd.Series(index=group.index, dtype=object)).eq(
                "variable"
            )
        ]
        variable_names = _non_missing_unique(variable_rows.get("harmonized_variable"))
        counts = _status_counts(group["status"])
        available_names = _status_variable_names(variable_rows, _AVAILABLE_STATUSES)
        missing_names = _status_variable_names(variable_rows, _BLOCKING_STATUSES)
        rows.append(
            {
                "cycle_id": cycle_id,
                "row_count": int(len(group)),
                "variable_count": len(variable_names),
                "available_variable_count": len(available_names),
                "missing_variable_count": len(missing_names),
                "diagnostic_count": _sum_statuses(counts, _BLOCKING_STATUSES),
                "readiness_status": _readiness_status(counts),
            }
        )
    return pd.DataFrame(rows, columns=_CYCLE_COMPARISON_COLUMNS)


def _cycle_summary_from_data(
    frame: pd.DataFrame,
    *,
    cycle_column: str,
) -> pd.DataFrame:
    _ensure_columns(frame, (cycle_column,), parameter="data_or_mappings")
    if frame.empty:
        return pd.DataFrame(columns=_CYCLE_COMPARISON_COLUMNS)
    metadata_columns = _cycle_metadata_columns(cycle_column)
    variable_columns = [
        column for column in frame.columns if column not in metadata_columns
    ]
    rows: list[dict[str, Any]] = []
    for cycle_id, group in frame.groupby(cycle_column, dropna=False, sort=False):
        available = [
            column for column in variable_columns if group[column].notna().any()
        ]
        missing = [column for column in variable_columns if group[column].isna().all()]
        rows.append(
            {
                "cycle_id": cycle_id,
                "row_count": int(len(group)),
                "variable_count": len(variable_columns),
                "available_variable_count": len(available),
                "missing_variable_count": len(missing),
                "diagnostic_count": 0,
                "readiness_status": "ready" if available else "review",
            }
        )
    return pd.DataFrame(rows, columns=_CYCLE_COMPARISON_COLUMNS)


def _cycle_summary_from_recipe_result(
    result: RecipeBuildResult,
    *,
    cycle_column: str,
) -> pd.DataFrame:
    summary = _cycle_summary_from_data(result.data, cycle_column=cycle_column)
    if result.diagnostics.empty or "cycle_id" not in result.diagnostics.columns:
        return summary
    diagnostics = result.diagnostics.groupby("cycle_id", dropna=False).size()
    blocking = result.diagnostics[
        result.diagnostics["status"].astype(str).isin(_BLOCKING_STATUSES)
    ]
    blocking_counts = blocking.groupby("cycle_id", dropna=False).size()
    for index, row in summary.iterrows():
        cycle_id = row["cycle_id"]
        diagnostic_count = int(diagnostics.get(cycle_id, 0))
        blocking_count = int(blocking_counts.get(cycle_id, 0))
        summary.loc[index, "diagnostic_count"] = diagnostic_count
        if blocking_count:
            summary.loc[index, "readiness_status"] = "blocked"
    return summary


def _cycle_metadata_columns(cycle_column: str) -> set[str]:
    return {
        cycle_column,
        "nhanes_cycle_label",
        "nhanes_cycle_start_year",
        "nhanes_cycle_end_year",
    }


def _non_missing_unique(series: pd.Series | None) -> set[str]:
    if series is None:
        return set()
    return {str(value) for value in series.dropna() if str(value).strip()}


def _status_variable_names(frame: pd.DataFrame, statuses: set[str]) -> set[str]:
    if (
        frame.empty
        or "status" not in frame.columns
        or "harmonized_variable" not in frame
    ):
        return set()
    selected = frame[frame["status"].astype(str).isin(statuses)]
    return _non_missing_unique(selected["harmonized_variable"])


def _recipe_inputs(
    recipe_or_result: CrossSectionalRecipe | RecipeBuildResult | pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    if isinstance(recipe_or_result, RecipeBuildResult):
        return (
            recipe_or_result.recipe,
            recipe_or_result.diagnostics,
            recipe_or_result.mappings,
        )
    if isinstance(recipe_or_result, CrossSectionalRecipe):
        return recipe_to_dataframe(recipe_or_result), None, None
    if isinstance(recipe_or_result, pd.DataFrame):
        return recipe_or_result, None, None
    raise TypeError(
        "recipe_or_result must be a CrossSectionalRecipe, RecipeBuildResult, "
        "or pandas DataFrame"
    )


def _status_summary_frame(
    frame: pd.DataFrame,
    *,
    section_column: str,
    message_prefix: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=_RECIPE_READINESS_COLUMNS)
    _ensure_columns(frame, (section_column, "status"), parameter=message_prefix)
    rows: list[dict[str, Any]] = []
    for (section, status), group in frame.groupby(
        [section_column, "status"],
        dropna=False,
        sort=False,
    ):
        status_text = str(status)
        blocking = status_text in _BLOCKING_STATUSES
        rows.append(
            {
                "section": section,
                "status": status_text,
                "count": int(len(group)),
                "blocking": blocking,
                "message": (
                    f"{message_prefix}: {section} has {len(group)} "
                    f"{status_text} row(s)."
                ),
            }
        )
    return pd.DataFrame(rows, columns=_RECIPE_READINESS_COLUMNS)


__all__ = [
    "cycle_comparison_summary",
    "mapping_gap_summary",
    "recipe_readiness_summary",
]
