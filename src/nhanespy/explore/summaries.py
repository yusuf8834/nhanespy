"""Summary tables for exploring NHANES dataframes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from nhanespy.cleaning import SpecialCodeRule, translation_lookup
from nhanespy.metadata.codebook import ParsedCodebookTable, ParsedCodebookVariable

_MISSINGNESS_COLUMNS = [
    "variable",
    "row_count",
    "missing_count",
    "non_missing_count",
    "missing_percent",
    "dtype",
]
_SPECIAL_CODE_COLUMNS = [
    "variable",
    "code",
    "meaning",
    "action",
    "match_count",
    "match_percent",
    "source",
]
_VALUE_COUNTS_COLUMNS = [
    "variable",
    "value",
    "label",
    "count",
    "percent",
    "rank",
    "is_missing",
    "truncated",
]
_NUMERIC_BASE_COLUMNS = [
    "variable",
    "count",
    "missing_count",
    "mean",
    "std",
    "min",
]
_NUMERIC_END_COLUMNS = [
    "max",
    "dtype",
]
_CODEBOOK_SPECIAL_MEANINGS = {
    "missing",
    "refused",
    "refuse",
    "dont know",
    "do not know",
    "not applicable",
    "not ascertained",
}

SpecialCodeSource = (
    Sequence[SpecialCodeRule]
    | Mapping[str, Sequence[Any] | Any]
    | pd.DataFrame
    | ParsedCodebookTable
    | ParsedCodebookVariable
)
LabelSource = Mapping[Any, Any] | pd.DataFrame


def missingness_summary(
    frame: pd.DataFrame,
    *,
    columns: str | Sequence[str] | None = None,
    groupby: str | Sequence[str] | None = None,
    include_empty: bool = True,
) -> pd.DataFrame:
    """Summarize pandas missingness by variable and optional groups.

    Parameters
    ----------
    frame
        DataFrame to inspect. The input is not modified.
    columns
        Optional column name or names to summarize. When omitted, all columns
        except grouping columns are summarized.
    groupby
        Optional column name or names used to compute grouped summaries, such
        as an NHANES cycle identifier.
    include_empty
        If ``True``, an empty ungrouped DataFrame with known columns still
        returns one zero-count row per requested variable.

    Returns
    -------
    pandas.DataFrame
        Summary with ``variable``, ``row_count``, ``missing_count``,
        ``non_missing_count``, ``missing_percent``, and ``dtype`` columns, plus
        grouping columns when requested.
    """

    group_names = _normalize_names(groupby, parameter="groupby") or ()
    _ensure_columns(frame, group_names, parameter="groupby")
    target_columns = _summary_columns(frame, columns=columns, group_names=group_names)
    result_columns = [*group_names, *_MISSINGNESS_COLUMNS]

    if frame.empty and group_names:
        return pd.DataFrame(columns=result_columns)
    if frame.empty and not include_empty:
        return pd.DataFrame(columns=result_columns)

    rows: list[dict[str, Any]] = []
    for group_values, group_frame in _iter_groups(frame, group_names=group_names):
        group_row = dict(zip(group_names, group_values, strict=True))
        for column in target_columns:
            missing_count = int(group_frame[column].isna().sum())
            row_count = int(len(group_frame))
            non_missing_count = row_count - missing_count
            rows.append(
                {
                    **group_row,
                    "variable": column,
                    "row_count": row_count,
                    "missing_count": missing_count,
                    "non_missing_count": non_missing_count,
                    "missing_percent": _percent(missing_count, row_count),
                    "dtype": str(frame[column].dtype),
                }
            )

    return pd.DataFrame(rows, columns=result_columns)


def special_code_summary(
    frame: pd.DataFrame,
    rules_or_codebook: SpecialCodeSource,
    *,
    columns: str | Sequence[str] | None = None,
    groupby: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize configured special-code matches without changing raw values.

    Parameters
    ----------
    frame
        DataFrame to inspect. The input is not modified.
    rules_or_codebook
        Special-code evidence. Supported inputs are ``SpecialCodeRule``
        sequences, ``{variable: codes}`` mappings, parsed codebook objects,
        translation lookup DataFrames, and codebook DataFrames with
        ``variable`` and code columns.
    columns
        Optional variable name or names to audit. Unknown requested columns
        raise ``KeyError``.
    groupby
        Optional group columns used to compute grouped match counts.

    Returns
    -------
    pandas.DataFrame
        Summary with ``variable``, ``code``, ``meaning``, ``action``,
        ``match_count``, ``match_percent``, and ``source`` columns, plus
        grouping columns when requested.

    Notes
    -----
    This is an audit helper. Use :func:`nhanespy.apply_special_codes` when you
    intentionally want to clean values.
    """

    group_names = _normalize_names(groupby, parameter="groupby") or ()
    _ensure_columns(frame, group_names, parameter="groupby")
    requested_columns = _normalize_names(columns, parameter="columns")
    if requested_columns is not None:
        _ensure_columns(frame, requested_columns, parameter="columns")

    rules = _normalize_special_code_rules(rules_or_codebook)
    if requested_columns is not None:
        requested_set = set(requested_columns)
        rules = tuple(rule for rule in rules if rule["variable"] in requested_set)

    result_columns = [*group_names, *_SPECIAL_CODE_COLUMNS]
    if frame.empty and group_names:
        return pd.DataFrame(columns=result_columns)

    rows: list[dict[str, Any]] = []
    for group_values, group_frame in _iter_groups(frame, group_names=group_names):
        group_row = dict(zip(group_names, group_values, strict=True))
        for rule in rules:
            variable = rule["variable"]
            if variable not in group_frame.columns:
                continue
            denominator = int(len(group_frame))
            match_count = int(
                _special_code_mask(group_frame[variable], rule["code"]).sum()
            )
            rows.append(
                {
                    **group_row,
                    "variable": variable,
                    "code": rule["code"],
                    "meaning": rule["meaning"],
                    "action": rule["action"],
                    "match_count": match_count,
                    "match_percent": _percent(match_count, denominator),
                    "source": rule["source"],
                }
            )

    return pd.DataFrame(rows, columns=result_columns)


def value_counts_summary(
    frame: pd.DataFrame,
    *,
    columns: str | Sequence[str] | None = None,
    groupby: str | Sequence[str] | None = None,
    max_values: int = 20,
    include_missing: bool = True,
    labels: LabelSource | None = None,
) -> pd.DataFrame:
    """Summarize categorical or discrete values by variable and group.

    Parameters
    ----------
    frame
        DataFrame to inspect. The input is not modified.
    columns
        Optional column name or names to summarize. When omitted, all columns
        except grouping columns are summarized.
    groupby
        Optional column name or names used to compute grouped summaries.
    max_values
        Maximum number of non-missing values to return per variable/group.
        Missing rows are reported separately when ``include_missing=True``.
    include_missing
        If ``True``, include an explicit missing row when pandas missing values
        are present.
    labels
        Optional explicit label context. A mapping can be either
        ``{value: label}`` or ``{variable: {value: label}}``. A DataFrame must
        contain a code-like column and a label-like column, with an optional
        ``variable`` column.

    Returns
    -------
    pandas.DataFrame
        Summary with ``variable``, ``value``, ``label``, ``count``,
        ``percent``, ``rank``, ``is_missing``, and ``truncated`` columns, plus
        grouping columns when requested.
    """

    if max_values < 1:
        raise ValueError("max_values must be at least 1")

    group_names = _normalize_names(groupby, parameter="groupby") or ()
    _ensure_columns(frame, group_names, parameter="groupby")
    target_columns = _summary_columns(frame, columns=columns, group_names=group_names)
    result_columns = [*group_names, *_VALUE_COUNTS_COLUMNS]
    if frame.empty and group_names:
        return pd.DataFrame(columns=result_columns)

    rows: list[dict[str, Any]] = []
    for group_values, group_frame in _iter_groups(frame, group_names=group_names):
        group_row = dict(zip(group_names, group_values, strict=True))
        denominator = int(len(group_frame))
        for column in target_columns:
            value_counts = _value_counts(group_frame[column])
            truncated = len(value_counts) > max_values
            selected_counts = value_counts[:max_values]
            for rank, (value, count) in enumerate(selected_counts, start=1):
                rows.append(
                    {
                        **group_row,
                        "variable": column,
                        "value": value,
                        "label": _label_for_value(labels, column, value),
                        "count": count,
                        "percent": _percent(count, denominator),
                        "rank": rank,
                        "is_missing": False,
                        "truncated": truncated,
                    }
                )
            if include_missing:
                missing_count = int(group_frame[column].isna().sum())
                if missing_count:
                    rows.append(
                        {
                            **group_row,
                            "variable": column,
                            "value": pd.NA,
                            "label": None,
                            "count": missing_count,
                            "percent": _percent(missing_count, denominator),
                            "rank": pd.NA,
                            "is_missing": True,
                            "truncated": truncated,
                        }
                    )

    return pd.DataFrame(rows, columns=result_columns)


def numeric_distribution_summary(
    frame: pd.DataFrame,
    *,
    columns: str | Sequence[str] | None = None,
    groupby: str | Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
) -> pd.DataFrame:
    """Summarize numeric distributions by variable and optional groups.

    Parameters
    ----------
    frame
        DataFrame to inspect. The input is not modified.
    columns
        Optional numeric column name or names to summarize. When omitted,
        numeric columns are selected automatically, excluding grouping columns.
    groupby
        Optional column name or names used to compute grouped summaries.
    quantiles
        Quantiles to include. Values must be between 0 and 1, inclusive.

    Returns
    -------
    pandas.DataFrame
        Summary with count, missing count, mean, standard deviation, min,
        requested quantiles, max, dtype, and optional grouping columns.
    """

    group_names = _normalize_names(groupby, parameter="groupby") or ()
    _ensure_columns(frame, group_names, parameter="groupby")
    quantile_values = _normalize_quantiles(quantiles)
    quantile_columns = [_quantile_column_name(value) for value in quantile_values]
    target_columns = _numeric_summary_columns(
        frame,
        columns=columns,
        group_names=group_names,
    )
    result_columns = [
        *group_names,
        *_NUMERIC_BASE_COLUMNS,
        *quantile_columns,
        *_NUMERIC_END_COLUMNS,
    ]
    if frame.empty and group_names:
        return pd.DataFrame(columns=result_columns)

    rows: list[dict[str, Any]] = []
    for group_values, group_frame in _iter_groups(frame, group_names=group_names):
        group_row = dict(zip(group_names, group_values, strict=True))
        for column in target_columns:
            series = group_frame[column]
            non_missing = series.dropna()
            stats: dict[str, Any] = {
                **group_row,
                "variable": column,
                "count": int(non_missing.count()),
                "missing_count": int(series.isna().sum()),
                "mean": _series_stat(non_missing, "mean"),
                "std": _series_stat(non_missing, "std"),
                "min": _series_stat(non_missing, "min"),
                "max": _series_stat(non_missing, "max"),
                "dtype": str(frame[column].dtype),
            }
            for value, name in zip(quantile_values, quantile_columns, strict=True):
                stats[name] = _series_quantile(non_missing, value)
            rows.append(stats)

    return pd.DataFrame(rows, columns=result_columns)


def _normalize_names(
    names: str | Sequence[str] | None,
    *,
    parameter: str,
) -> tuple[str, ...] | None:
    if names is None:
        return None
    if isinstance(names, str):
        raw_names = (names,)
    else:
        raw_names = tuple(names)
    cleaned = tuple(name.strip() for name in raw_names if name.strip())
    if not cleaned:
        raise ValueError(f"At least one {parameter} column is required")
    return tuple(dict.fromkeys(cleaned))


def _ensure_columns(
    frame: pd.DataFrame,
    names: Sequence[str],
    *,
    parameter: str,
) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        formatted = ", ".join(missing)
        raise KeyError(f"{parameter} not present in DataFrame: {formatted}")


def _summary_columns(
    frame: pd.DataFrame,
    *,
    columns: str | Sequence[str] | None,
    group_names: Sequence[str],
) -> tuple[str, ...]:
    requested = _normalize_names(columns, parameter="columns")
    if requested is not None:
        _ensure_columns(frame, requested, parameter="columns")
        return requested
    group_set = set(group_names)
    return tuple(str(column) for column in frame.columns if column not in group_set)


def _numeric_summary_columns(
    frame: pd.DataFrame,
    *,
    columns: str | Sequence[str] | None,
    group_names: Sequence[str],
) -> tuple[str, ...]:
    requested = _normalize_names(columns, parameter="columns")
    if requested is None:
        group_set = set(group_names)
        return tuple(
            str(column)
            for column in frame.columns
            if column not in group_set and pd.api.types.is_numeric_dtype(frame[column])
        )
    _ensure_columns(frame, requested, parameter="columns")
    non_numeric = [
        column
        for column in requested
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        formatted = ", ".join(non_numeric)
        raise TypeError(f"columns must be numeric: {formatted}")
    return requested


def _iter_groups(
    frame: pd.DataFrame,
    *,
    group_names: Sequence[str],
) -> Sequence[tuple[tuple[Any, ...], pd.DataFrame]]:
    if not group_names:
        return [((), frame)]
    groups: list[tuple[tuple[Any, ...], pd.DataFrame]] = []
    for key, group_frame in frame.groupby(
        list(group_names),
        dropna=False,
        sort=False,
    ):
        key_tuple = key if isinstance(key, tuple) else (key,)
        groups.append((key_tuple, group_frame))
    return groups


def _percent(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator * 100)


def _value_counts(series: pd.Series) -> list[tuple[Any, int]]:
    counts: dict[str, dict[str, Any]] = {}
    for value in series.dropna():
        key = _value_key(value)
        if key not in counts:
            counts[key] = {"value": value, "count": 0}
        counts[key]["count"] += 1
    ordered = sorted(
        counts.values(),
        key=lambda item: (-int(item["count"]), _value_key(item["value"])),
    )
    return [(item["value"], int(item["count"])) for item in ordered]


def _label_for_value(
    labels: LabelSource | None,
    variable: str,
    value: Any,
) -> Any:
    if labels is None:
        return None
    if isinstance(labels, pd.DataFrame):
        return _label_from_dataframe(labels, variable, value)
    if isinstance(labels, Mapping):
        if variable in labels and isinstance(labels[variable], Mapping):
            nested = labels[variable]
            return _label_from_mapping(nested, value)
        return _label_from_mapping(labels, value)
    raise TypeError("labels must be a mapping or pandas DataFrame")


def _label_from_mapping(labels: Mapping[Any, Any], value: Any) -> Any:
    if value in labels:
        return labels[value]
    value_key = _value_key(value)
    for key, label in labels.items():
        if _value_key(key) == value_key:
            return label
    return None


def _label_from_dataframe(labels: pd.DataFrame, variable: str, value: Any) -> Any:
    code_column = _first_existing_column(labels, ("code", "code_or_value", "value"))
    label_column = _first_existing_column(
        labels,
        ("label", "meaning", "value_description", "description"),
    )
    if code_column is None or label_column is None:
        raise ValueError(
            "labels DataFrame must include a code-like and label-like column"
        )
    subset = labels
    if "variable" in labels.columns:
        subset = labels[labels["variable"].astype(str) == variable]
    value_key = _value_key(value)
    for _, row in subset.iterrows():
        if _is_missing_scalar(row[code_column]):
            continue
        if _value_key(row[code_column]) == value_key:
            label = row[label_column]
            return None if _is_missing_scalar(label) else label
    return None


def _normalize_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in quantiles)
    if not values:
        raise ValueError("At least one quantile is required")
    invalid = [value for value in values if value < 0 or value > 1]
    if invalid:
        formatted = ", ".join(str(value) for value in invalid)
        raise ValueError(f"Quantiles must be between 0 and 1: {formatted}")
    return tuple(dict.fromkeys(values))


def _quantile_column_name(value: float) -> str:
    percent = value * 100
    if percent.is_integer():
        return f"q{int(percent)}"
    text = f"{percent:g}".replace(".", "_")
    return f"q{text}"


def _series_stat(series: pd.Series, method: str) -> Any:
    if series.empty:
        return float("nan")
    return getattr(series, method)()


def _series_quantile(series: pd.Series, quantile: float) -> Any:
    if series.empty:
        return float("nan")
    return series.quantile(quantile)


def _normalize_special_code_rules(
    rules_or_codebook: SpecialCodeSource,
) -> tuple[dict[str, Any], ...]:
    if isinstance(rules_or_codebook, pd.DataFrame):
        return _rules_from_dataframe(rules_or_codebook)
    if isinstance(rules_or_codebook, ParsedCodebookTable | ParsedCodebookVariable):
        return _rules_from_dataframe(translation_lookup(rules_or_codebook))
    if isinstance(rules_or_codebook, Mapping):
        rows: list[dict[str, Any]] = []
        for variable, codes in rules_or_codebook.items():
            for code in _as_codes(codes):
                rows.append(
                    {
                        "variable": str(variable).strip(),
                        "code": code,
                        "meaning": None,
                        "action": "missing",
                        "source": "explicit",
                    }
                )
        return tuple(row for row in rows if row["variable"])

    rows = []
    try:
        rules = tuple(rules_or_codebook)
    except TypeError as exc:
        raise TypeError(
            "rules_or_codebook must be rules, a mapping, a codebook, or a DataFrame"
        ) from exc
    for rule in rules:
        if not isinstance(rule, SpecialCodeRule):
            raise TypeError(
                "Rule sequences must contain nhanespy.cleaning.SpecialCodeRule "
                "instances"
            )
        for code in rule.codes:
            rows.append(
                {
                    "variable": rule.variable,
                    "code": code,
                    "meaning": rule.meaning,
                    "action": rule.action,
                    "source": rule.source,
                }
            )
    return tuple(rows)


def _rules_from_dataframe(frame: pd.DataFrame) -> tuple[dict[str, Any], ...]:
    if "variable" not in frame.columns:
        raise ValueError("Special-code DataFrame must include a 'variable' column")
    code_column = _first_existing_column(frame, ("code", "code_or_value", "value"))
    if code_column is None:
        raise ValueError(
            "Special-code DataFrame must include a code, code_or_value, or value column"
        )
    meaning_column = _first_existing_column(
        frame,
        ("meaning", "label", "value_description", "description"),
    )
    action_column = "action" if "action" in frame.columns else None
    source_column = "source" if "source" in frame.columns else None

    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        variable = row["variable"]
        code = row[code_column]
        if _is_missing_scalar(variable) or _is_missing_scalar(code):
            continue
        meaning = row[meaning_column] if meaning_column is not None else None
        action = row[action_column] if action_column is not None else None
        if not _include_codebook_row(row, meaning=meaning, action=action):
            continue
        rows.append(
            {
                "variable": str(variable).strip(),
                "code": code,
                "meaning": None if _is_missing_scalar(meaning) else meaning,
                "action": _clean_action(action),
                "source": (
                    str(row[source_column])
                    if (
                        source_column is not None
                        and not _is_missing_scalar(row[source_column])
                    )
                    else "codebook"
                ),
            }
        )
    return tuple(row for row in rows if row["variable"])


def _first_existing_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def _include_codebook_row(row: pd.Series, *, meaning: Any, action: Any) -> bool:
    if "is_missing" in row.index:
        return _truthy(row["is_missing"])
    if not _is_missing_scalar(action):
        return bool(str(action).strip())
    return _is_special_meaning(meaning)


def _clean_action(action: Any) -> str:
    if _is_missing_scalar(action) or not str(action).strip():
        return "missing"
    return str(action).strip()


def _truthy(value: Any) -> bool:
    if _is_missing_scalar(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def _is_special_meaning(value: Any) -> bool:
    if _is_missing_scalar(value):
        return False
    normalized = str(value).strip().casefold().replace("'", "")
    return normalized in _CODEBOOK_SPECIAL_MEANINGS


def _as_codes(codes: Sequence[Any] | Any) -> tuple[Any, ...]:
    if isinstance(codes, str):
        return (codes,)
    if isinstance(codes, Sequence):
        return tuple(codes)
    return (codes,)


def _special_code_mask(series: pd.Series, code: Any) -> pd.Series:
    code_key = _value_key(code)
    value_keys = series.map(_value_key)
    return series.notna() & value_keys.eq(code_key)


def _value_key(value: Any) -> str:
    if _is_missing_scalar(value):
        return "<NA>"
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


def _is_missing_scalar(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, bool):
        return result
    return False


__all__ = [
    "missingness_summary",
    "numeric_distribution_summary",
    "special_code_summary",
    "value_counts_summary",
]
