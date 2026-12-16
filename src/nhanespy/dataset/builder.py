"""Build pandas datasets from NHANES metadata and source tables."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from nhanespy.download import load_table
from nhanespy.metadata import (
    MetadataCatalog,
    MetadataNotFoundError,
    TableMetadata,
    get_default_catalog,
)
from nhanespy.metadata.models import VariableMetadata

from .diagnostics import frame_key_diagnostic, table_key_diagnostic
from .participant import (
    SHARED_COLUMN_SEPARATOR,
    SharedColumnWarning,
    _describe_renames,
    _shared_column_renames,
)

JOIN_KEY = "SEQN"
SUPPORTED_JOINS = frozenset({"outer", "inner", "left"})


class DatasetBuildError(RuntimeError):
    """Raised when requested NHANES variables cannot be built into a dataset."""


TableLoader = Callable[..., pd.DataFrame]


def _as_variable_names(variables: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(variables, str):
        names = (variables,)
    else:
        names = tuple(variables)

    cleaned = tuple(name.strip() for name in names if name.strip())
    if not cleaned:
        raise ValueError("At least one NHANES variable is required")
    # Catalog lookup ignores case, so "MCQ1" and "mcq1" are one request.
    unique: dict[str, str] = {}
    for name in cleaned:
        unique.setdefault(name.upper(), name)
    # Every table has the join key. Looking it up as well would load the table
    # the catalog lists it under and add that table's rows to the join.
    if len(unique) > 1:
        unique.pop(JOIN_KEY, None)
    return tuple(unique.values())


def _normalize_cycle(cycles: str | Sequence[str] | None) -> str | None:
    if cycles is None:
        return None
    if isinstance(cycles, str):
        cycle = cycles.strip()
        return cycle or None

    cleaned = tuple(cycle.strip() for cycle in cycles if cycle.strip())
    if not cleaned:
        return None
    if len(cleaned) > 1:
        raise DatasetBuildError(
            "Phase 1 dataset building supports one survey cycle at a time"
        )
    return cleaned[0]


def _resolve_variables(
    variables: str | Sequence[str],
    *,
    catalog: MetadataCatalog,
    cycle: str | None,
) -> tuple[VariableMetadata, ...]:
    known = tuple(catalog.get_variable(name) for name in _as_variable_names(variables))
    if cycle is None:
        return known

    resolved: list[VariableMetadata] = []
    unavailable: list[str] = []
    for variable in known:
        try:
            resolved.append(catalog.get_variable(variable.name, cycle=cycle))
        except MetadataNotFoundError:
            unavailable.append(variable.name)
    if unavailable:
        joined = ", ".join(unavailable)
        raise DatasetBuildError(f"Variables are not available in {cycle}: {joined}")
    return tuple(resolved)


def _with_shared_copies(
    variables: Sequence[VariableMetadata],
    *,
    catalog: MetadataCatalog,
) -> tuple[VariableMetadata, ...]:
    """Return every copy of each variable within its cycle, in catalog order.

    ``MetadataCatalog.get_variable`` returns one record per name, so a
    variable that the catalog lists in several tables would otherwise be read
    from only one of them.
    """

    expanded: list[VariableMetadata] = []
    for variable in variables:
        if variable.name == JOIN_KEY:
            expanded.append(variable)
            continue
        copies = {
            other.table.name: other
            for other in catalog.variables
            if other.name.upper() == variable.name.upper()
            and other.table.cycle.name == variable.table.cycle.name
        }
        expanded.extend(copies.values())
    return tuple(expanded)


def _group_variables_by_table(
    variables: Sequence[VariableMetadata],
) -> dict[TableMetadata, list[str]]:
    grouped: dict[TableMetadata, list[str]] = {}
    for variable in variables:
        grouped.setdefault(variable.table, [])
        if variable.name != JOIN_KEY and variable.name not in grouped[variable.table]:
            grouped[variable.table].append(variable.name)
    return grouped


def _select_table_columns(
    frame: pd.DataFrame,
    *,
    table: TableMetadata,
    variables: Sequence[str],
) -> pd.DataFrame:
    frame_diagnostic = frame_key_diagnostic(frame, table=table, key_column=JOIN_KEY)
    if frame_diagnostic is not None:
        raise DatasetBuildError(frame_diagnostic.message)

    required = tuple(dict.fromkeys((JOIN_KEY, *variables)))
    missing = [column for column in required if column not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise DatasetBuildError(
            f"Table {table.name} is missing required columns: {joined}"
        )

    return frame.loc[:, list(required)].copy()


def _validate_table_join_metadata(table: TableMetadata) -> None:
    diagnostic = table_key_diagnostic(table)
    if diagnostic is not None:
        raise DatasetBuildError(diagnostic.message)


def build_dataset(
    variables: str | Sequence[str],
    *,
    cycles: str | Sequence[str] | None = None,
    catalog: MetadataCatalog | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
    join: str = "outer",
    table_loader: TableLoader | None = None,
) -> pd.DataFrame:
    """Build a small NHANES dataset for requested variables.

    Parameters
    ----------
    variables
        Variable name or names to include in the output. Case is ignored, and
        a name given twice is returned once. ``SEQN`` is always in the output;
        naming it next to other variables has no effect, and naming it alone
        returns the participants of the table the catalog lists it under.
    cycles
        Optional survey cycle. Phase 1 supports one cycle at a time. When
        omitted, each variable comes from the last cycle the catalog lists for
        it.
    catalog
        Optional metadata catalog. When omitted, the default prototype catalog
        is used.
    cache_dir
        Optional cache root passed to the table loader.
    overwrite
        Whether cached source files should be refreshed.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used.
    join
        Pandas merge strategy for multiple tables. Supported values are
        ``"outer"``, ``"inner"``, and ``"left"``.
    table_loader
        Injectable table loader used by tests. Defaults to loading CDC XPT
        source files through the cache-backed download layer.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing ``SEQN`` plus requested variables.

    Raises
    ------
    DatasetBuildError
        If a requested table cannot be safely merged on ``SEQN``.
    MetadataNotFoundError
        If a requested variable is not present in the metadata catalog.

    Warns
    -----
    SharedColumnWarning
        If the catalog lists a requested variable in more than one table of
        the cycle.

    Notes
    -----
    A requested variable that the catalog lists in more than one table of the
    cycle (for example ``RHD018`` in ``MCQ_J`` and ``RHQ_J``) is returned once
    per table as ``NAME__TABLE``, as in
    :func:`nhanespy.dataset.build_participant_table`. The copies are not
    compared or combined.
    """

    if join not in SUPPORTED_JOINS:
        supported = ", ".join(sorted(SUPPORTED_JOINS))
        raise ValueError(
            f"Unsupported join strategy {join!r}; expected one of {supported}"
        )

    active_catalog = catalog or get_default_catalog()
    active_loader = table_loader or load_table
    cycle = _normalize_cycle(cycles)
    resolved = _resolve_variables(variables, catalog=active_catalog, cycle=cycle)
    resolved = _with_shared_copies(resolved, catalog=active_catalog)
    grouped = _group_variables_by_table(resolved)

    table_frames: list[pd.DataFrame] = []
    for table, table_variables in grouped.items():
        _validate_table_join_metadata(table)
        raw = active_loader(
            table,
            cache_dir=cache_dir,
            overwrite=overwrite,
            timeout=timeout,
            retries=retries,
        )
        table_frames.append(
            _select_table_columns(raw, table=table, variables=table_variables)
        )

    if not table_frames:
        raise ValueError("At least one NHANES variable is required")

    try:
        renames = _shared_column_renames(
            {
                table.name: frame
                for table, frame in zip(grouped, table_frames, strict=True)
            },
            key=JOIN_KEY,
        )
    except ValueError as exc:
        raise DatasetBuildError(str(exc)) from exc
    table_frames = [
        frame.rename(columns=renames.get(table.name, {}))
        for table, frame in zip(grouped, table_frames, strict=True)
    ]

    merged = table_frames[0]
    for table_frame in table_frames[1:]:
        merged = pd.merge(
            merged,
            table_frame,
            on=JOIN_KEY,
            how=join,
            validate="one_to_one",
        )

    if renames:
        shared = sorted({column for mapping in renames.values() for column in mapping})
        warnings.warn(
            f"Variable(s) found in more than one table were kept once per "
            f"table as NAME{SHARED_COLUMN_SEPARATOR}TABLE: "
            f"{_describe_renames(renames, shared)}.",
            SharedColumnWarning,
            stacklevel=2,
        )

    requested_columns = [
        renames.get(variable.table.name, {}).get(variable.name, variable.name)
        for variable in resolved
        if variable.name != JOIN_KEY
    ]
    output_columns = [JOIN_KEY, *requested_columns]
    return merged.loc[:, output_columns]


def get(
    variables: str | Sequence[str],
    *,
    cycles: str | Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
    join: str = "outer",
) -> pd.DataFrame:
    """Public convenience wrapper for :func:`build_dataset`.

    Parameters
    ----------
    variables
        Variable name or names to include in the output.
    cycles
        Optional survey cycle. Phase 1 supports one cycle at a time.
    cache_dir
        Optional cache root passed to the cache-backed download layer.
    overwrite
        Whether cached source files should be refreshed.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used.
    join
        Merge strategy for multiple tables. Supported values are ``"outer"``,
        ``"inner"``, and ``"left"``.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing ``SEQN`` plus requested variables.
    """

    return build_dataset(
        variables,
        cycles=cycles,
        cache_dir=cache_dir,
        overwrite=overwrite,
        timeout=timeout,
        retries=retries,
        join=join,
    )


__all__ = ["DatasetBuildError", "JOIN_KEY", "build_dataset", "get"]
