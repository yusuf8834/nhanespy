"""Metadata-driven DataFrame cleaning helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from nhanespy.metadata import MetadataCatalog, get_default_catalog
from nhanespy.metadata.catalog import MetadataNotFoundError
from nhanespy.metadata.codebook import ParsedCodebookTable, ParsedCodebookVariable
from nhanespy.metadata.models import VariableMetadata

UnknownVariableAction = str
UNKNOWN_ACTIONS = frozenset({"ignore", "raise"})
CodebookSource = ParsedCodebookTable | ParsedCodebookVariable


@dataclass(frozen=True, slots=True)
class SpecialCodeRule:
    """Describe one variable-specific special-code cleaning rule.

    Parameters
    ----------
    variable
        DataFrame column to clean.
    codes
        Special values to treat according to ``action``.
    action
        Cleaning action. Currently ``"missing"`` is applied by
        :func:`apply_special_codes`.
    source
        Rule source, such as ``"metadata"`` or ``"explicit"``.
    meaning
        Optional human-readable meaning from codebook metadata.
    """

    variable: str
    codes: tuple[Any, ...]
    action: str = "missing"
    source: str = "explicit"
    meaning: str | None = None

    def __init__(
        self,
        variable: str,
        codes: Sequence[Any],
        *,
        action: str = "missing",
        source: str = "explicit",
        meaning: str | None = None,
    ) -> None:
        cleaned_variable = variable.strip()
        if not cleaned_variable:
            raise ValueError("Special-code rule variable is required")
        cleaned_codes = tuple(codes)
        if not cleaned_codes:
            raise ValueError(f"Special-code rule for {variable!r} has no codes")
        object.__setattr__(self, "variable", cleaned_variable)
        object.__setattr__(self, "codes", cleaned_codes)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "meaning", meaning)


def _normalize_variables(
    variables: str | Sequence[str] | None,
) -> tuple[str, ...] | None:
    if variables is None:
        return None
    if isinstance(variables, str):
        names = (variables,)
    else:
        names = tuple(variables)
    cleaned = tuple(name.strip() for name in names if name.strip())
    if not cleaned:
        raise ValueError("At least one variable name is required")
    return tuple(dict.fromkeys(cleaned))


def _validate_unknown_action(action: UnknownVariableAction) -> None:
    if action not in UNKNOWN_ACTIONS:
        supported = ", ".join(sorted(UNKNOWN_ACTIONS))
        raise ValueError(f"Unsupported unknown action {action!r}; expected {supported}")


def _variables_for_frame(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None,
    catalog: MetadataCatalog,
    unknown: UnknownVariableAction,
) -> tuple[VariableMetadata, ...]:
    _validate_unknown_action(unknown)
    requested = _normalize_variables(variables)
    names = requested or tuple(str(column) for column in frame.columns)

    resolved: list[VariableMetadata] = []
    for name in names:
        if name not in frame.columns:
            if unknown == "raise":
                raise KeyError(f"Column is not present in DataFrame: {name}")
            continue
        try:
            resolved.append(catalog.get_variable(name))
        except MetadataNotFoundError:
            if unknown == "raise":
                raise
    return tuple(resolved)


def _target_frame(frame: pd.DataFrame, *, inplace: bool) -> pd.DataFrame:
    if inplace:
        return frame
    return frame.copy()


def _coerce_explicit_rules(
    rules: (
        Sequence[SpecialCodeRule]
        | Mapping[str, Sequence[Any]]
        | None
    ),
) -> tuple[SpecialCodeRule, ...]:
    if rules is None:
        return ()
    if isinstance(rules, Mapping):
        return tuple(
            SpecialCodeRule(variable, codes, source="explicit")
            for variable, codes in rules.items()
        )
    return tuple(rules)


def _metadata_special_code_rules(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None,
    catalog: MetadataCatalog,
    unknown: UnknownVariableAction,
    actions: Sequence[str],
) -> tuple[SpecialCodeRule, ...]:
    action_set = set(actions)
    rules: list[SpecialCodeRule] = []
    for variable in _variables_for_frame(
        frame,
        variables=variables,
        catalog=catalog,
        unknown=unknown,
    ):
        by_action: dict[str, list[Any]] = {}
        meanings: dict[str, list[str]] = {}
        for record in variable.missing_code_actions:
            if record.action not in action_set:
                continue
            by_action.setdefault(record.action, []).append(record.code)
            meanings.setdefault(record.action, []).append(record.meaning)
        for action, codes in by_action.items():
            rules.append(
                SpecialCodeRule(
                    variable.name,
                    codes,
                    action=action,
                    source="metadata",
                    meaning="; ".join(dict.fromkeys(meanings[action])),
                )
            )
    return tuple(rules)


def _selected_rules(
    rules: tuple[SpecialCodeRule, ...],
    *,
    variables: str | Sequence[str] | None,
) -> tuple[SpecialCodeRule, ...]:
    requested = _normalize_variables(variables)
    if requested is None:
        return rules
    requested_set = set(requested)
    return tuple(rule for rule in rules if rule.variable in requested_set)


def apply_special_codes(
    frame: pd.DataFrame,
    *,
    rules: Sequence[SpecialCodeRule] | Mapping[str, Sequence[Any]] | None = None,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    actions: Sequence[str] = ("missing",),
    normalize_tiny_zeroes: bool = False,
    tiny_zero_tolerance: float = 1e-70,
    inplace: bool = False,
    unknown: UnknownVariableAction = "ignore",
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Apply per-variable special-code rules to an NHANES DataFrame.

    Parameters
    ----------
    frame
        DataFrame containing NHANES variables.
    rules
        Explicit per-variable rules. A mapping is interpreted as
        ``{variable: codes}`` with action ``"missing"``.
    variables
        Optional subset of columns to clean.
    catalog
        Optional metadata catalog used to discover variable-specific
        ``missing_code_actions``.
    actions
        Metadata actions to apply. Explicit rules are always considered after
        filtering by ``variables``.
    normalize_tiny_zeroes
        If ``True``, convert very small numeric values created by SAS XPT zero
        encodings to literal zero.
    tiny_zero_tolerance
        Absolute-value threshold for tiny-zero normalization.
    inplace
        If ``True``, modify ``frame`` in place. Otherwise a copy is returned.
    unknown
        How to handle requested variables missing from the frame or catalog.
        Supported values are ``"ignore"`` and ``"raise"``.
    return_report
        If ``True``, return ``(cleaned_frame, report)``.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame]
        Cleaned frame, optionally with a report containing ``variable``,
        ``action``, ``source``, ``codes``, ``meaning``, ``converted_count``, and
        ``missing_after`` columns.

    Notes
    -----
    Explicit ``rules`` are useful for study-specific curation. Metadata rules
    are used when a catalog contains variable ``missing_code_actions``. This is
    a general NHANES cleaning helper, not diabetes-paper-specific behavior.
    """

    _validate_unknown_action(unknown)
    active_catalog = catalog or get_default_catalog()
    target = _target_frame(frame, inplace=inplace)
    explicit_rules = _selected_rules(
        _coerce_explicit_rules(rules),
        variables=variables,
    )
    metadata_rules = _metadata_special_code_rules(
        target,
        variables=variables,
        catalog=active_catalog,
        unknown=unknown,
        actions=actions,
    )
    all_rules = (*metadata_rules, *explicit_rules)
    report_rows: list[dict[str, Any]] = []

    for rule in all_rules:
        if rule.variable not in target.columns:
            if unknown == "raise":
                raise KeyError(f"Column is not present in DataFrame: {rule.variable}")
            continue
        before = int(target[rule.variable].isna().sum())
        if rule.action == "missing":
            target[rule.variable] = target[rule.variable].mask(
                target[rule.variable].isin(rule.codes)
            )
        else:
            continue
        after = int(target[rule.variable].isna().sum())
        report_rows.append(
            {
                "variable": rule.variable,
                "action": rule.action,
                "source": rule.source,
                "codes": list(rule.codes),
                "meaning": rule.meaning,
                "converted_count": after - before,
                "missing_after": after,
            }
        )

    if normalize_tiny_zeroes:
        numeric_columns = target.select_dtypes(include="number").columns
        for column in numeric_columns:
            absolute = target[column].abs()
            mask = target[column].notna() & absolute.gt(0) & absolute.lt(
                tiny_zero_tolerance
            )
            count = int(mask.sum())
            if count == 0:
                continue
            target.loc[mask, column] = 0
            report_rows.append(
                {
                    "variable": column,
                    "action": "normalize_tiny_zero",
                    "source": "xpt",
                    "codes": [],
                    "meaning": "Tiny numeric XPT zero encoding normalized to 0",
                    "converted_count": count,
                    "missing_after": int(target[column].isna().sum()),
                }
            )

    report = pd.DataFrame(
        report_rows,
        columns=[
            "variable",
            "action",
            "source",
            "codes",
            "meaning",
            "converted_count",
            "missing_after",
        ],
    )
    if return_report:
        return target, report
    return target


def apply_missing_codes(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    inplace: bool = False,
    unknown: UnknownVariableAction = "ignore",
) -> pd.DataFrame:
    """Convert metadata-defined missing codes to pandas missing values.

    Parameters
    ----------
    frame
        DataFrame containing NHANES variables.
    variables
        Optional variable name or names to clean. When omitted, all DataFrame
        columns with known metadata are considered.
    catalog
        Optional metadata catalog. When omitted, the default prototype catalog
        is used.
    inplace
        If ``True``, modify ``frame`` in place. The default returns a copy so
        raw data remains available.
    unknown
        How to handle requested variables without metadata or missing DataFrame
        columns. Supported values are ``"ignore"`` and ``"raise"``.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame.

    Raises
    ------
    MetadataNotFoundError
        If ``unknown="raise"`` and a requested variable is not in the catalog.
    KeyError
        If ``unknown="raise"`` and a requested variable is not in ``frame``.
    """

    active_catalog = catalog or get_default_catalog()
    target = _target_frame(frame, inplace=inplace)
    for variable in _variables_for_frame(
        target,
        variables=variables,
        catalog=active_catalog,
        unknown=unknown,
    ):
        if variable.missing_codes:
            target[variable.name] = target[variable.name].replace(
                list(variable.missing_codes),
                pd.NA,
            )
    return target


def decode_labels(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    inplace: bool = False,
    unknown: UnknownVariableAction = "ignore",
) -> pd.DataFrame:
    """Decode metadata-defined categorical labels.

    Parameters
    ----------
    frame
        DataFrame containing NHANES variables.
    variables
        Optional variable name or names to decode. When omitted, all DataFrame
        columns with known metadata are considered.
    catalog
        Optional metadata catalog. When omitted, the default prototype catalog
        is used.
    inplace
        If ``True``, modify ``frame`` in place. The default returns a copy so
        raw data remains available.
    unknown
        How to handle requested variables without metadata or missing DataFrame
        columns. Supported values are ``"ignore"`` and ``"raise"``.

    Returns
    -------
    pandas.DataFrame
        DataFrame with known encoded values replaced by labels. Values not
        listed in metadata are left unchanged.
    """

    active_catalog = catalog or get_default_catalog()
    target = _target_frame(frame, inplace=inplace)
    for variable in _variables_for_frame(
        target,
        variables=variables,
        catalog=active_catalog,
        unknown=unknown,
    ):
        if variable.labels:
            target[variable.name] = target[variable.name].replace(dict(variable.labels))
    return target


def translation_lookup(
    source: CodebookSource,
    *,
    variables: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return codebook-derived translation rows without applying them to data.

    Parameters
    ----------
    source
        Parsed table or variable codebook returned by
        :func:`nhanespy.codebook` or :func:`nhanespy.codebook_from_url`.
    variables
        Optional variable name or names to include.

    Returns
    -------
    pandas.DataFrame
        Rows with ``variable``, ``code``, ``label``, ``is_missing``, and
        ``action`` columns.

    Notes
    -----
    This is the lookup-only counterpart to R ``nhanesA::nhanesTranslate``.
    """

    return pd.DataFrame(
        _translation_rows(source, variables=variables),
        columns=["variable", "code", "label", "is_missing", "action"],
    )


def translate(
    frame: pd.DataFrame | None = None,
    *,
    table_name: str | None = None,
    codebook_source: CodebookSource | None = None,
    variable: str | None = None,
    columns: str | Sequence[str] | None = None,
    preserve_raw: bool = True,
    raw_suffix: str = "_raw",
    cleanse_numeric: bool = False,
    inplace: bool = False,
    unknown: UnknownVariableAction = "ignore",
    return_report: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: object | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Apply codebook-derived translations to an NHANES DataFrame.

    Parameters
    ----------
    frame
        Optional DataFrame to translate. When omitted, return the translation
        lookup table.
    table_name
        Optional NHANES table name used to fetch a codebook when
        ``codebook_source`` is not supplied.
    codebook_source
        Parsed table or variable codebook. Supplying this avoids an additional
        documentation fetch.
    variable
        Optional single variable to translate or inspect.
    columns
        Optional DataFrame columns to translate. Defaults to codebook variables
        that are present in ``frame``.
    preserve_raw
        If ``True``, copy each translated column to ``<column><raw_suffix>``
        before replacing values.
    raw_suffix
        Suffix for raw-value backup columns.
    cleanse_numeric
        If ``True``, convert codebook-defined missing values to ``pd.NA`` after
        preserving raw values and before label replacement.
    inplace
        If ``True``, modify ``frame`` in place.
    unknown
        How to handle requested columns with no codebook translation. Supported
        values are ``"ignore"`` and ``"raise"``.
    return_report
        If ``True``, return ``(translated_frame, report)``.
    cache_dir, overwrite, source_base_url, timeout, retries, opener
        Cache and network controls used only when ``table_name`` is supplied.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame]
        Translation lookup table when ``frame`` is omitted, otherwise the
        translated DataFrame and optional report.

    Notes
    -----
    This is the Python counterpart to R ``nhanesA::nhanesTranslate``.
    NHANESPy preserves raw values by default and makes missing-code cleansing
    explicit through ``cleanse_numeric=True``.
    """

    _validate_unknown_action(unknown)
    source = _resolve_codebook_source(
        table_name=table_name,
        codebook_source=codebook_source,
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )
    variable_filter = columns if columns is not None else variable
    lookup = translation_lookup(source, variables=variable_filter)
    if frame is None:
        return lookup

    target = _target_frame(frame, inplace=inplace)
    selected = _normalize_variables(columns or variable)
    if selected is None:
        selected = tuple(
            name for name in lookup["variable"].drop_duplicates().tolist()
            if name in target.columns
        )
    report_rows: list[dict[str, Any]] = []
    for column in selected:
        if column not in target.columns:
            if unknown == "raise":
                raise KeyError(f"Column is not present in DataFrame: {column}")
            continue
        column_lookup = lookup[lookup["variable"] == column]
        if column_lookup.empty:
            if unknown == "raise":
                raise ValueError(f"No codebook translation found for {column!r}")
            continue

        labels = {
            row.code: row.label
            for row in column_lookup.itertuples(index=False)
            if not row.is_missing
        }
        missing_codes = [
            row.code for row in column_lookup.itertuples(index=False)
            if row.is_missing
        ]
        raw = target[column].copy()
        if preserve_raw:
            target[f"{column}{raw_suffix}"] = raw
        if cleanse_numeric and missing_codes:
            target[column] = target[column].mask(target[column].isin(missing_codes))
        before = target[column].copy()
        target[column] = target[column].replace(labels)
        translated_mask = before.notna() & before.isin(labels)
        translated_count = int(translated_mask.sum())
        report_rows.append(
            {
                "variable": column,
                "translated_count": translated_count,
                "missing_count": int(target[column].isna().sum() - raw.isna().sum()),
                "unknown_count": int(
                    (raw.notna() & ~raw.isin(list(labels) + missing_codes)).sum()
                ),
                "preserved_raw": preserve_raw,
                "cleansed_missing": cleanse_numeric,
            }
        )

    report = pd.DataFrame(
        report_rows,
        columns=[
            "variable",
            "translated_count",
            "missing_count",
            "unknown_count",
            "preserved_raw",
            "cleansed_missing",
        ],
    )
    if return_report:
        return target, report
    return target


def _resolve_codebook_source(
    *,
    table_name: str | None,
    codebook_source: CodebookSource | None,
    cache_dir: str | Path | None,
    overwrite: bool,
    source_base_url: str | None,
    timeout: float | None,
    retries: int | None,
    opener: object | None,
) -> CodebookSource:
    if codebook_source is not None:
        return codebook_source
    if table_name is None:
        raise ValueError("Either table_name or codebook_source is required")
    from nhanespy.metadata.codebook import codebook as fetch_codebook

    return fetch_codebook(
        table_name,
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )


def _translation_rows(
    source: CodebookSource,
    *,
    variables: str | Sequence[str] | None,
) -> list[dict[str, Any]]:
    requested = _normalize_variables(variables)
    requested_set = set(requested) if requested is not None else None
    source_variables = (
        source.variables
        if isinstance(source, ParsedCodebookTable)
        else (source,)
    )
    rows: list[dict[str, Any]] = []
    for item in source_variables:
        if requested_set is not None and item.name not in requested_set:
            continue
        for code_row in item.code_rows:
            code = _codebook_row_value(code_row)
            label = _codebook_row_description(code_row)
            if code is None or label is None:
                continue
            action = _missing_action(label)
            rows.append(
                {
                    "variable": item.name,
                    "code": _coerce_translation_code(code),
                    "label": label,
                    "is_missing": action is not None,
                    "action": action,
                }
            )
    return rows


def _codebook_row_value(row: Mapping[str, str]) -> str | None:
    return row.get("Code or Value") or row.get("Code.or.Value") or row.get("Code")


def _codebook_row_description(row: Mapping[str, str]) -> str | None:
    return (
        row.get("Value Description")
        or row.get("Value.Description")
        or row.get("Description")
    )


def _coerce_translation_code(value: str) -> object:
    stripped = value.strip()
    try:
        numeric = float(stripped)
    except ValueError:
        return stripped
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _missing_action(label: str) -> str | None:
    normalized = label.strip().casefold().replace("'", "")
    if normalized in {"missing", "refused", "refuse", "dont know"}:
        return "missing"
    return None


def clean(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    labels: bool = True,
    missing: bool = True,
    inplace: bool = False,
    unknown: UnknownVariableAction = "ignore",
) -> pd.DataFrame:
    """Apply Phase 1 metadata-driven cleaning to an NHANES DataFrame.

    Parameters
    ----------
    frame
        DataFrame containing NHANES variables.
    variables
        Optional variable name or names to clean. When omitted, all known
        DataFrame columns are considered.
    catalog
        Optional metadata catalog. When omitted, the default prototype catalog
        is used.
    labels
        Whether to decode metadata-defined categorical labels.
    missing
        Whether to convert metadata-defined missing codes to pandas missing
        values.
    inplace
        If ``True``, modify ``frame`` in place. The default returns a copy.
    unknown
        How to handle requested variables without metadata or missing DataFrame
        columns. Supported values are ``"ignore"`` and ``"raise"``.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame.

    Notes
    -----
    This function is intentionally metadata-only. It does not apply universal
    NHANES missing-value rules because those codes vary by variable.
    """

    active_catalog = catalog or get_default_catalog()
    target = _target_frame(frame, inplace=inplace)
    if missing:
        target = apply_missing_codes(
            target,
            variables=variables,
            catalog=active_catalog,
            inplace=True,
            unknown=unknown,
        )
    if labels:
        target = decode_labels(
            target,
            variables=variables,
            catalog=active_catalog,
            inplace=True,
            unknown=unknown,
        )
    return target


__all__ = [
    "SpecialCodeRule",
    "apply_missing_codes",
    "apply_special_codes",
    "clean",
    "decode_labels",
    "translate",
    "translation_lookup",
]
