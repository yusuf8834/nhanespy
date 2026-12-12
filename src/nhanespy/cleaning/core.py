"""Metadata-driven DataFrame cleaning helpers."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nhanespy.metadata import MetadataCatalog, get_default_catalog
from nhanespy.metadata.catalog import MetadataNotFoundError
from nhanespy.metadata.codebook import (
    ParsedCodebookTable,
    ParsedCodebookVariable,
    _has_range_of_values,
    _special_code_action,
)
from nhanespy.metadata.models import VariableMetadata

UnknownVariableAction = str
UNKNOWN_ACTIONS = frozenset({"ignore", "raise", "warn"})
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
        Rule source, such as ``"metadata"``, ``"codebook"``, or ``"explicit"``.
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


def _warn_unknown(
    absent: Sequence[str],
    uncovered: Sequence[str],
    *,
    function: str,
    source: str,
    hint: str,
    stacklevel: int,
) -> None:
    parts: list[str] = []
    if uncovered:
        parts.append(
            f"{function} has no {source} for {len(uncovered)} column(s) and left "
            f"them unchanged: {_preview(uncovered)}."
        )
    if absent:
        parts.append(
            f"{len(absent)} requested column(s) are not in the DataFrame: "
            f"{_preview(absent)}."
        )
    if not parts:
        return
    parts.append(hint)
    parts.append("Pass unknown='ignore' to silence this warning.")
    warnings.warn(" ".join(parts), UserWarning, stacklevel=stacklevel + 1)


def _preview(names: Sequence[str], limit: int = 8) -> str:
    shown = ", ".join(names[:limit])
    if len(names) > limit:
        shown += f", ... (+{len(names) - limit} more)"
    return shown


def _variables_for_frame(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None,
    catalog: MetadataCatalog,
    unknown: UnknownVariableAction,
    function: str = "This function",
    stacklevel: int = 3,
) -> tuple[tuple[str, VariableMetadata], ...]:
    """Return ``(column, metadata)`` pairs for frame columns in ``catalog``.

    Catalog lookup ignores case, so the frame's own column label is returned
    alongside the metadata record for indexing.
    """

    _validate_unknown_action(unknown)
    requested = _normalize_variables(variables)
    names = requested or tuple(str(column) for column in frame.columns)

    resolved: list[tuple[str, VariableMetadata]] = []
    absent: list[str] = []
    uncovered: list[str] = []
    for name in names:
        if name not in frame.columns:
            if unknown == "raise":
                raise KeyError(f"Column is not present in DataFrame: {name}")
            absent.append(name)
            continue
        try:
            resolved.append((name, catalog.get_variable(name)))
        except MetadataNotFoundError:
            if unknown == "raise":
                raise
            uncovered.append(name)
    if unknown == "warn":
        _warn_unknown(
            absent,
            uncovered,
            function=function,
            source="catalog metadata",
            hint=_catalog_hint(),
            stacklevel=stacklevel,
        )
    return tuple(resolved)


def _catalog_hint() -> str:
    default_names = ", ".join(
        variable.name for variable in get_default_catalog().variables
    )
    return (
        f"The default catalog is a small prototype that only knows {default_names}. "
        "To set codebook-defined refused/don't-know codes to missing for any "
        "table, use nhanespy.apply_special_codes(df, table_name=...), or "
        "nhanespy.apply_special_codes_by_source(result) for a cross-cycle "
        "build."
    )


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
    for column, variable in _variables_for_frame(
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
                    column,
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


def _codebook_special_code_rules(
    source: CodebookSource,
    *,
    names: Sequence[str],
    actions: Sequence[str],
) -> tuple[tuple[SpecialCodeRule, ...], set[str]]:
    """Build codebook rules for frame columns and report which were covered."""

    action_set = set(actions)
    columns_by_key = _columns_by_key(names)
    covered = {
        columns_by_key[item.name.upper()]
        for item in _codebook_variables(source)
        if item.name.upper() in columns_by_key
    }
    codes: dict[str, dict[str, list[Any]]] = {}
    meanings: dict[str, dict[str, list[str]]] = {}
    for row in _translation_rows(source, variables=None):
        column = columns_by_key.get(row["variable"])
        if column is None:
            continue
        action = row["action"]
        if action is None or action not in action_set:
            continue
        # "." is the SAS missing value; it is already NaN in a loaded frame.
        if row["code"] == ".":
            continue
        codes.setdefault(column, {}).setdefault(action, []).append(row["code"])
        meanings.setdefault(column, {}).setdefault(action, []).append(row["label"])

    rules = tuple(
        SpecialCodeRule(
            column,
            list(dict.fromkeys(action_codes)),
            action=action,
            source="codebook",
            meaning="; ".join(dict.fromkeys(meanings[column][action])),
        )
        for column in names
        if column in codes
        for action, action_codes in codes[column].items()
    )
    return rules, covered


def _columns_by_key(columns: Sequence[str]) -> dict[str, str]:
    """Map upper-cased names to frame column names (first match wins)."""

    mapping: dict[str, str] = {}
    for column in columns:
        mapping.setdefault(str(column).upper(), column)
    return mapping


def apply_special_codes(
    frame: pd.DataFrame,
    *,
    rules: Sequence[SpecialCodeRule] | Mapping[str, Sequence[Any]] | None = None,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    table_name: str | None = None,
    codebook_source: CodebookSource | None = None,
    actions: Sequence[str] = ("missing",),
    normalize_tiny_zeroes: bool = False,
    tiny_zero_tolerance: float = 1e-70,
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
    """Set per-variable special codes, such as refused or don't know, to missing.

    Values stay numeric: matching codes become ``NaN`` and nothing else in the
    column changes. No labels are decoded and no ``_raw`` columns are added.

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
        ``missing_code_actions``. When omitted, the default prototype catalog
        is used, unless ``table_name`` or ``codebook_source`` is given.
    table_name
        NHANES table the frame's columns come from, such as ``"P_MCQ"``. The
        table's CDC codebook is fetched (and cached) and every column found in
        it gets a rule for the codes the codebook describes as "Refused",
        "Don't know", "Missing" and similar. Variable names are matched
        without regard to case, because CDC documentation sometimes writes
        them in lower case (``MCQ300c``) while XPT columns are upper case.
    codebook_source
        Parsed table or variable codebook to use instead of fetching
        ``table_name``.
    actions
        Metadata and codebook actions to apply. Explicit rules are always
        considered after filtering by ``variables``.
    normalize_tiny_zeroes
        If ``True``, convert very small numeric values created by SAS XPT zero
        encodings to literal zero.
    tiny_zero_tolerance
        Absolute-value threshold for tiny-zero normalization.
    inplace
        If ``True``, modify ``frame`` in place. Otherwise a copy is returned.
    unknown
        How to handle columns that no rule source knows about, and requested
        ``variables`` that are not in the frame: ``"ignore"`` (default),
        ``"warn"``, or ``"raise"``.
    return_report
        If ``True``, return ``(cleaned_frame, report)``.
    cache_dir, overwrite, source_base_url, timeout, retries, opener
        Cache and network controls, used only when ``table_name`` is given
        without ``codebook_source``.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame]
        Cleaned frame, optionally with a report containing ``variable``,
        ``action``, ``source``, ``codes``, ``meaning``, ``converted_count``, and
        ``missing_after`` columns. ``source`` is ``"explicit"``,
        ``"metadata"``, ``"codebook"``, or ``"xpt"``.

    Raises
    ------
    KeyError
        If ``unknown="raise"`` and a requested variable is not in ``frame``.
    MetadataNotFoundError
        If ``unknown="raise"`` and a column has no rule from any source.

    See Also
    --------
    apply_special_codes_by_source : Per-cycle, per-table codebook cleaning of
        a cross-cycle build result.
    clean : Prototype-catalog cleaning that also decodes labels.
    translate : Replace codes with codebook labels.
    translation_lookup : Show which codes the codebook marks as missing.

    Notes
    -----
    Codebook rules are per variable, so ``7`` and ``9`` become missing in
    ``MCQ300C`` (where they mean "Refused" and "Don't know") but ``7`` stays in
    ``RIDRETH3`` (where it means "Other Race - Including Multi-Racial").
    Descriptions treated as missing in every variable are "Refused",
    "Don't know" (any case or apostrophe), "Don't know/not sure",
    "SP refused", and "Missing". Descriptions such as "Could not obtain" or
    "Cannot be assessed" are treated as missing only in numeric variables,
    that is, variables whose codebook has a "Range of Values" row. Top codes
    such as "80 years or older" and answers such as "Since birth" are kept.
    Use :func:`translation_lookup` to see the classification of every code.

    A codebook describes one table. For a frame whose columns come from
    several tables, call this function once per table with ``variables``
    limited to that table's columns. For the output of
    :func:`nhanespy.dataset.build_cross_cycle_participant_table`, use
    :func:`apply_special_codes_by_source`, which does this per cycle.

    Examples
    --------
    >>> import nhanespy as nh
    >>> mcq = nh.table("P_MCQ")  # doctest: +SKIP
    >>> cleaned, report = nh.apply_special_codes(
    ...     mcq, table_name="P_MCQ", return_report=True
    ... )  # doctest: +SKIP
    """

    _validate_unknown_action(unknown)
    codebook = None
    if table_name is not None or codebook_source is not None:
        codebook = _resolve_codebook_source(
            table_name=table_name,
            codebook_source=codebook_source,
            cache_dir=cache_dir,
            overwrite=overwrite,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
    if catalog is not None:
        active_catalog: MetadataCatalog | None = catalog
    elif codebook is None:
        active_catalog = get_default_catalog()
    else:
        active_catalog = None

    target = _target_frame(frame, inplace=inplace)
    requested = _normalize_variables(variables)
    names = requested or tuple(str(column) for column in target.columns)
    absent = [name for name in names if name not in target.columns]
    if absent and unknown == "raise":
        raise KeyError(f"Column is not present in DataFrame: {absent[0]}")
    present = tuple(name for name in names if name in target.columns)

    explicit_rules = _selected_rules(
        _coerce_explicit_rules(rules),
        variables=variables,
    )
    covered = {rule.variable for rule in explicit_rules}
    metadata_rules: tuple[SpecialCodeRule, ...] = ()
    if active_catalog is not None and present:
        metadata_rules = _metadata_special_code_rules(
            target,
            variables=present,
            catalog=active_catalog,
            unknown="ignore",
            actions=actions,
        )
        for name in present:
            try:
                active_catalog.get_variable(name)
            except MetadataNotFoundError:
                continue
            covered.add(name)
    codebook_rules: tuple[SpecialCodeRule, ...] = ()
    if codebook is not None and present:
        codebook_rules, codebook_covered = _codebook_special_code_rules(
            codebook,
            names=present,
            actions=actions,
        )
        covered |= codebook_covered

    uncovered = [name for name in present if name not in covered]
    if uncovered and unknown == "raise":
        raise MetadataNotFoundError(
            f"No special-code metadata for column(s): {_preview(uncovered)}"
        )
    if unknown == "warn":
        source_name = "codebook entry" if codebook is not None else "special-code rule"
        _warn_unknown(
            absent,
            uncovered,
            function="apply_special_codes()",
            source=source_name,
            hint=(
                "Check that table_name matches the table these columns come from."
                if codebook is not None
                else "Pass table_name=... to use the table's CDC codebook."
            ),
            stacklevel=2,
        )

    all_rules = (*metadata_rules, *codebook_rules, *explicit_rules)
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


SOURCE_REPORT_COLUMNS = (
    "cycle_id",
    "table",
    "variable",
    "source_variable",
    "action",
    "source",
    "codes",
    "meaning",
    "converted_count",
    "missing_after",
)
SOURCE_ERROR_ACTIONS = frozenset({"raise", "warn"})


def apply_special_codes_by_source(
    data: pd.DataFrame | Any,
    sources: pd.DataFrame | None = None,
    *,
    codebooks: Mapping[str, CodebookSource] | None = None,
    cycle_column: str = "nhanes_cycle_id",
    actions: Sequence[str] = ("missing",),
    errors: str = "raise",
    unknown: UnknownVariableAction = "warn",
    return_report: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: object | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Set codebook special codes to missing in a frame built from many tables.

    This is :func:`apply_special_codes` for the output of
    :func:`nhanespy.dataset.build_cross_cycle_participant_table`, where one
    column can come from a different table in each cycle (``BPQ020`` from
    ``BPQ_H`` in 2013-2014 and ``P_BPQ`` in 2017-March 2020) and the codes
    can differ between them (``MCQ206`` uses 777/999 in ``MCQ_H`` but
    77777/99999 in ``MCQ_I``). For every cycle and source table recorded in
    ``sources``, the table's CDC codebook is fetched once and applied only to
    that cycle's rows and only to the columns that table contributed.

    Values stay numeric: matching codes become ``NaN`` and nothing else
    changes. The participant key, the cycle columns, and any column that no
    source row lists are never touched.

    Parameters
    ----------
    data
        A :class:`~nhanespy.dataset.CrossCycleBuildResult`, or its ``data``
        frame (pass ``sources`` too). Rows may be filtered or reordered and
        columns dropped after the build; rows of cycles absent from ``data``
        and listed columns absent from ``data`` are skipped.
    sources
        Source provenance table with ``cycle_id``, ``table``, ``columns``,
        and optionally ``source_columns``, as in
        ``CrossCycleBuildResult.sources``. Defaults to ``data.sources`` when
        ``data`` is a build result.
    codebooks
        Optional mapping of table name to parsed codebook (from
        :func:`nhanespy.codebook` or
        :func:`nhanespy.metadata.parse_codebook_html`). Tables not in the
        mapping are fetched through the cached documentation path.
    cycle_column
        Column of ``data`` that identifies each row's cycle. Defaults to the
        builder's ``"nhanes_cycle_id"``; the label column also works.
    actions
        Codebook actions to apply, as in :func:`apply_special_codes`.
    errors
        What to do when a table's codebook cannot be fetched or parsed, or
        parses to no variables. ``"raise"`` (default) raises ``ValueError``
        and returns nothing. ``"warn"`` leaves that table's columns unchanged
        in its cycle, emits one ``UserWarning`` naming every such table, and
        adds an ``action="skipped"`` row per table to the report.
    unknown
        How to handle contributed columns that are not in their table's
        codebook: ``"warn"`` (default) emits one warning listing them,
        ``"ignore"`` leaves them silently, ``"raise"`` raises
        :class:`~nhanespy.metadata.MetadataNotFoundError`. Such columns are
        left unchanged.
    return_report
        If ``True``, return ``(cleaned_frame, report)``.
    cache_dir, overwrite, source_base_url, timeout, retries, opener
        Cache and network controls passed to :func:`nhanespy.codebook` for
        tables not in ``codebooks``.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame]
        A cleaned copy of the data, optionally with a report holding one row
        per cycle, table, variable, and action: ``cycle_id``, ``table``,
        ``variable`` (the column in ``data``), ``source_variable`` (its name
        in the table, which differs only for a variable shared by two tables
        of a cycle, such as ``RHD018__MCQ``), and the
        :func:`apply_special_codes` report columns ``action``, ``source``,
        ``codes``, ``meaning``, ``converted_count``, and ``missing_after``
        (counted within that cycle's rows).

    Raises
    ------
    TypeError
        If ``data`` is a DataFrame and ``sources`` is omitted.
    ValueError
        If ``sources`` lacks required columns (for example a ``sources``
        table saved before ``columns`` was recorded), ``cycle_column`` is not
        in ``data``, ``errors``/``unknown`` is invalid, or a codebook fails
        while ``errors="raise"``.
    MetadataNotFoundError
        If ``unknown="raise"`` and a contributed column is not in its
        table's codebook.

    See Also
    --------
    apply_special_codes : Clean a frame whose columns come from one table.
    nhanespy.dataset.build_cross_cycle_participant_table : Build the input.

    Notes
    -----
    Rows are matched to cycles with :func:`nhanespy.cycles.cycle_mask`.
    Tables skipped by the builder as never published (``table_unavailable``
    in ``result.diagnostics``) have no ``sources`` row and contributed no
    values, so there is nothing to clean for them. A column whose values are
    set to missing in only some cycles keeps one dtype across all rows:
    ``float64`` stays ``float64``, an integer column becomes ``float64``,
    and nullable dtypes such as ``Int64`` keep their dtype.

    Examples
    --------
    >>> from nhanespy.dataset import build_cross_cycle_participant_table
    >>> from nhanespy.cleaning import apply_special_codes_by_source
    >>> result = build_cross_cycle_participant_table(  # doctest: +SKIP
    ...     cycles=["2015-2016", "2017-2020"],
    ...     source_families=["DEMO", "MCQ", "BPQ"],
    ... )
    >>> cleaned, report = apply_special_codes_by_source(  # doctest: +SKIP
    ...     result, return_report=True
    ... )
    >>> report.groupby(["cycle_id", "table"])["converted_count"].sum()  # doctest: +SKIP
    """

    _validate_unknown_action(unknown)
    if errors not in SOURCE_ERROR_ACTIONS:
        raise ValueError("errors must be 'raise' or 'warn'")
    frame, source_table = _frame_and_sources(data, sources)
    if source_table.empty:
        target = frame.copy()
        report = pd.DataFrame(columns=list(SOURCE_REPORT_COLUMNS))
        return (target, report) if return_report else target
    missing_fields = [
        name for name in ("cycle_id", "table", "columns")
        if name not in source_table.columns
    ]
    if missing_fields:
        raise ValueError(
            f"sources is missing column(s) {', '.join(missing_fields)}. "
            "Rebuild it with build_cross_cycle_participant_table, which "
            "records the columns each table contributed."
        )
    if cycle_column not in frame.columns:
        raise ValueError(f"Cycle column {cycle_column!r} is not in the data")

    from nhanespy.cycles import cycle_mask
    from nhanespy.download.tables import normalize_table_name

    injected = {
        normalize_table_name(name): parsed
        for name, parsed in (codebooks or {}).items()
    }
    fetched: dict[str, CodebookSource | Exception] = {}

    def load_codebook(table: str) -> CodebookSource | Exception:
        if table not in fetched:
            try:
                parsed = _resolve_codebook_source(
                    table_name=table,
                    codebook_source=injected.get(table),
                    cache_dir=cache_dir,
                    overwrite=overwrite,
                    source_base_url=source_base_url,
                    timeout=timeout,
                    retries=retries,
                    opener=opener,
                )
                if not _codebook_variables(parsed):
                    raise ValueError("the codebook page has no variable sections")
            except Exception as exc:  # network, cache, or parse failure
                if errors == "raise":
                    raise ValueError(
                        f"Could not load the codebook for table {table}: {exc}. "
                        "Pass errors='warn' to clean the other tables and "
                        "leave this one unchanged."
                    ) from exc
                parsed = exc
            fetched[table] = parsed
        return fetched[table]

    target = frame.copy()
    protected = {cycle_column}
    cycle_values = frame[cycle_column]
    report_rows: list[dict[str, Any]] = []
    failed: list[str] = []
    uncovered: list[str] = []

    for record in source_table.to_dict(orient="records"):
        cycle_id = str(record["cycle_id"])
        table = normalize_table_name(str(record["table"]))
        positions = np.flatnonzero(cycle_mask(cycle_values, cycle_id).to_numpy())
        listed = _source_columns(record["columns"], table=table)
        table_names = record.get("source_columns")
        renamed: dict[str, str] = {}
        if not _is_missing_scalar(table_names):
            table_names = _source_columns(table_names, table=table)
            renamed = dict(zip(listed, table_names, strict=True))
        columns = [
            column
            for column in listed
            if column in target.columns and column not in protected
        ]
        if positions.size == 0 or not columns:
            continue

        codebook = load_codebook(table)
        if isinstance(codebook, Exception):
            failed.append(f"{table} ({cycle_id}): {codebook}")
            report_rows.append(
                {
                    "cycle_id": cycle_id,
                    "table": table,
                    "variable": None,
                    "source_variable": None,
                    "action": "skipped",
                    "source": "codebook",
                    "codes": [],
                    "meaning": f"Codebook unavailable: {codebook}",
                    "converted_count": 0,
                    "missing_after": None,
                }
            )
            continue

        output_by_source = {renamed.get(column, column): column for column in columns}
        subset = target[columns].iloc[positions].rename(columns=renamed)
        cleaned, table_report = apply_special_codes(
            subset,
            codebook_source=codebook,
            variables=list(subset.columns),
            actions=actions,
            unknown="ignore",
            return_report=True,
        )
        known = {item.name.upper() for item in _codebook_variables(codebook)}
        uncovered.extend(
            f"{table}.{source}"
            for source in subset.columns
            if str(source).upper() not in known
        )

        for source, column in output_by_source.items():
            newly_missing = (cleaned[source].isna() & subset[source].notna()).to_numpy()
            if not newly_missing.any():
                continue
            mask = np.zeros(len(target), dtype=bool)
            mask[positions[newly_missing]] = True
            target[column] = target[column].mask(mask)

        for row in table_report.to_dict(orient="records"):
            report_rows.append(
                {
                    "cycle_id": cycle_id,
                    "table": table,
                    "variable": output_by_source[row["variable"]],
                    "source_variable": row["variable"],
                    **{
                        name: row[name]
                        for name in SOURCE_REPORT_COLUMNS[4:]
                    },
                }
            )

    if uncovered and unknown == "raise":
        raise MetadataNotFoundError(
            f"No codebook entry for column(s): {_preview(uncovered)}"
        )
    if uncovered and unknown == "warn":
        warnings.warn(
            "apply_special_codes_by_source() found no codebook entry for "
            f"{len(uncovered)} column(s) and left them unchanged: "
            f"{_preview(uncovered)}. Pass unknown='ignore' to silence this "
            "warning.",
            UserWarning,
            stacklevel=2,
        )
    if failed:
        warnings.warn(
            f"Could not load the codebook for {len(failed)} table(s); their "
            f"columns were left unchanged in that cycle: {'; '.join(failed)}",
            UserWarning,
            stacklevel=2,
        )

    report = pd.DataFrame(report_rows, columns=list(SOURCE_REPORT_COLUMNS))
    if return_report:
        return target, report
    return target


def _frame_and_sources(
    data: pd.DataFrame | Any,
    sources: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(data, pd.DataFrame):
        if sources is None:
            raise TypeError(
                "Pass sources=result.sources with a DataFrame, or pass the "
                "CrossCycleBuildResult itself."
            )
        return data, sources
    frame = getattr(data, "data", None)
    result_sources = getattr(data, "sources", None)
    if not isinstance(frame, pd.DataFrame) or not isinstance(
        result_sources, pd.DataFrame
    ):
        raise TypeError(
            "data must be a CrossCycleBuildResult or a DataFrame, "
            f"not {type(data).__name__}"
        )
    return frame, result_sources if sources is None else sources


def _is_missing_scalar(value: Any) -> bool:
    return not isinstance(value, (list, tuple, np.ndarray, pd.Index)) and bool(
        pd.isna(value)
    )


def _source_columns(value: Any, *, table: str) -> tuple[str, ...]:
    if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
        return tuple(str(column) for column in value)
    raise ValueError(
        f"sources row for table {table} has no list of contributed columns "
        f"(got {value!r})"
    )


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
        columns. Supported values are ``"ignore"``, ``"warn"``, and
        ``"raise"``.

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
    for column, variable in _variables_for_frame(
        target,
        variables=variables,
        catalog=active_catalog,
        unknown=unknown,
        function="apply_missing_codes()",
    ):
        if variable.missing_codes:
            target[column] = target[column].replace(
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
        columns. Supported values are ``"ignore"``, ``"warn"``, and
        ``"raise"``.

    Returns
    -------
    pandas.DataFrame
        DataFrame with known encoded values replaced by labels. Values not
        listed in metadata are left unchanged.
    """

    active_catalog = catalog or get_default_catalog()
    target = _target_frame(frame, inplace=inplace)
    for column, variable in _variables_for_frame(
        target,
        variables=variables,
        catalog=active_catalog,
        unknown=unknown,
        function="decode_labels()",
    ):
        if variable.labels:
            target[column] = target[column].replace(dict(variable.labels))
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
        ``action`` columns. ``variable`` is upper case, matching XPT column
        names, even when the CDC page writes it in lower case.

    Notes
    -----
    This is the lookup-only counterpart to R ``nhanesA::nhanesTranslate``.
    ``variables`` is matched without regard to case. ``is_missing`` marks the
    codes :func:`apply_special_codes` sets to missing; see its Notes for the
    descriptions that count.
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
        values are ``"ignore"``, ``"warn"``, and ``"raise"``.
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

    Codebook variable names are matched to DataFrame columns without regard to
    case (CDC pages write some names in lower case, such as ``MCQ300c``); the
    lookup reports names in upper case, as in XPT files. ``columns`` and
    ``variable`` must match the DataFrame's column labels exactly.

    To set refused/don't-know codes to missing while keeping numeric values
    and without label replacement or ``_raw`` columns, use
    :func:`apply_special_codes` with ``table_name`` instead.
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
        columns_by_key = _columns_by_key(
            [column for column in target.columns if isinstance(column, str)]
        )
        selected = tuple(
            columns_by_key[name]
            for name in lookup["variable"].drop_duplicates().tolist()
            if name in columns_by_key
        )
    report_rows: list[dict[str, Any]] = []
    absent: list[str] = []
    uncovered: list[str] = []
    for column in selected:
        if column not in target.columns:
            if unknown == "raise":
                raise KeyError(f"Column is not present in DataFrame: {column}")
            absent.append(column)
            continue
        column_lookup = lookup[lookup["variable"] == column.upper()]
        if column_lookup.empty:
            if unknown == "raise":
                raise ValueError(f"No codebook translation found for {column!r}")
            uncovered.append(column)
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
    if unknown == "warn":
        _warn_unknown(
            absent,
            uncovered,
            function="translate()",
            source="codebook translation",
            hint="Check that table_name matches the table these columns come from.",
            stacklevel=2,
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
    requested_keys = (
        {name.upper() for name in requested} if requested is not None else None
    )
    rows: list[dict[str, Any]] = []
    for item in _codebook_variables(source):
        # CDC pages sometimes write names in lower case (``MCQ300c``) while
        # XPT columns are upper case (``MCQ300C``); match and report upper case.
        name = item.name.upper()
        if requested_keys is not None and name not in requested_keys:
            continue
        numeric = _has_range_of_values(item.code_rows)
        for code_row in item.code_rows:
            code = _codebook_row_value(code_row)
            label = _codebook_row_description(code_row)
            if code is None or label is None:
                continue
            action = _special_code_action(label, numeric=numeric)
            rows.append(
                {
                    "variable": name,
                    "code": _coerce_translation_code(code),
                    "label": label,
                    "is_missing": action is not None,
                    "action": action,
                }
            )
    return rows


def _codebook_variables(
    source: CodebookSource,
) -> tuple[ParsedCodebookVariable, ...]:
    if isinstance(source, ParsedCodebookTable):
        return source.variables
    return (source,)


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


def clean(
    frame: pd.DataFrame,
    *,
    variables: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    labels: bool = True,
    missing: bool = True,
    inplace: bool = False,
    unknown: UnknownVariableAction = "warn",
) -> pd.DataFrame:
    """Apply metadata-catalog cleaning to an NHANES DataFrame.

    Only columns described in the metadata catalog are changed. The default
    catalog is a small built-in prototype that covers five variables:
    ``SEQN``, ``RIDAGEYR``, ``RIAGENDR`` (DEMO_J), ``BMXBMI`` (BMX_J), and
    ``LBXTC`` (TCHOL_J). Every other column is returned unchanged, and by
    default a warning names those columns.

    To set refused, don't-know, and similar codes to missing for any NHANES
    table, use :func:`apply_special_codes` with ``table_name``. It reads the
    table's CDC codebook and keeps values numeric::

        cleaned = nhanespy.apply_special_codes(df, table_name="P_MCQ")

    For a cross-cycle build result, use :func:`apply_special_codes_by_source`.

    Parameters
    ----------
    frame
        DataFrame containing NHANES variables.
    variables
        Optional variable name or names to clean. When omitted, all DataFrame
        columns are considered and those with catalog metadata are cleaned.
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
        How to handle columns without catalog metadata and requested variables
        missing from the DataFrame. ``"warn"`` (default) issues one
        ``UserWarning`` listing them, ``"ignore"`` skips them silently, and
        ``"raise"`` raises :class:`~nhanespy.metadata.MetadataNotFoundError`
        or ``KeyError``.

    Returns
    -------
    pandas.DataFrame
        Cleaned DataFrame.

    See Also
    --------
    apply_special_codes : Codebook-driven refused/don't-know cleaning for any
        table, without label decoding.
    apply_special_codes_by_source : The same for a cross-cycle build result.
    translate : Codebook-driven label decoding for any table.

    Notes
    -----
    This function does not apply universal NHANES missing-value rules because
    the codes vary by variable: ``7`` means "Refused" in ``MCQ300C`` but
    "Other Race - Including Multi-Racial" in ``RIDRETH3``.
    """

    _validate_unknown_action(unknown)
    active_catalog = catalog or get_default_catalog()
    step_unknown = unknown
    if unknown == "warn":
        _variables_for_frame(
            frame,
            variables=variables,
            catalog=active_catalog,
            unknown="warn",
            function="clean()",
            stacklevel=3,
        )
        step_unknown = "ignore"
    target = _target_frame(frame, inplace=inplace)
    if missing:
        target = apply_missing_codes(
            target,
            variables=variables,
            catalog=active_catalog,
            inplace=True,
            unknown=step_unknown,
        )
    if labels:
        target = decode_labels(
            target,
            variables=variables,
            catalog=active_catalog,
            inplace=True,
            unknown=step_unknown,
        )
    return target


__all__ = [
    "SpecialCodeRule",
    "apply_missing_codes",
    "apply_special_codes",
    "apply_special_codes_by_source",
    "clean",
    "decode_labels",
    "translate",
    "translation_lookup",
]
