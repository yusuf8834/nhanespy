"""Selected NHANES public-table cache warm-up planning helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from nhanespy.cache import cached_xpt_path
from nhanespy.cycles import normalize_cycle, table_name_for_cycle

from .client import _reject_unloadable_url, download_xpt_file
from .tables import (
    PublicTable,
    cycle_for_table,
    normalize_table_name,
    table_file_url,
)

CachePlanResolver = Callable[[str], PublicTable | Mapping[str, Any] | None]
CachePlanDownloader = Callable[[str, Path], str | Path | None]

_CACHE_WARMUP_COLUMNS = [
    "table",
    "cycle_id",
    "component",
    "url",
    "cache_path",
    "status",
    "action",
    "error",
    "dry_run",
]


def cache_warmup_plan(
    tables: str | Sequence[str] | None = None,
    *,
    source_families: str | Sequence[str] | None = None,
    cycles: str | int | Sequence[str | int] | None = None,
    recipe: object | None = None,
    cache_dir: str | Path | None = None,
    base_url: str | None = None,
    resolver: CachePlanResolver | None = None,
) -> pd.DataFrame:
    """Create a dry-run cache warm-up plan for selected public tables.

    Parameters
    ----------
    tables
        Explicit NHANES table name or names, such as ``"DEMO_J"``.
    source_families, cycles
        Optional source-family plus cycle selection. Each family/cycle pair is
        expanded to a concrete table name.
    recipe
        Optional cross-sectional recipe or recipe build result. Declared
        ``source_table`` values are added to the selection.
    cache_dir
        Optional cache root used to compute deterministic XPT cache paths.
    base_url
        Optional CDC/mirror base URL for generated public table URLs.
    resolver
        Optional manifest/evidence resolver. It receives a normalized table
        name and can return a :class:`PublicTable` or mapping with ``data_url``,
        ``component``, and ``status`` fields.

    Returns
    -------
    pandas.DataFrame
        Dry-run plan with ``table``, ``cycle_id``, ``component``, ``url``,
        ``cache_path``, ``status``, ``action``, ``error``, and ``dry_run``.

    Notes
    -----
    This helper is intentionally selected-table only. It does not provide an
    unbounded "download all public NHANES" default.
    """

    selected_tables = _selected_tables(
        tables=tables,
        source_families=source_families,
        cycles=cycles,
        recipe=recipe,
    )
    if not selected_tables:
        raise ValueError(
            "Select tables, source_families plus cycles, or a recipe to warm"
        )

    rows = [
        _plan_row(
            table_name,
            cache_dir=cache_dir,
            base_url=base_url,
            resolver=resolver,
        )
        for table_name in selected_tables
    ]
    return pd.DataFrame(rows, columns=_CACHE_WARMUP_COLUMNS)


def cache_warmup_execute(
    plan: pd.DataFrame,
    *,
    downloader: CachePlanDownloader | None = None,
    overwrite: bool = False,
    errors: str = "ignore",
) -> pd.DataFrame:
    """Execute a selected-table cache warm-up plan.

    Parameters
    ----------
    plan
        DataFrame returned by :func:`cache_warmup_plan`.
    downloader
        Optional injectable downloader used by tests. It receives ``url`` and
        ``cache_path`` and should return the cached path. When omitted,
        NHANESPy downloads the XPT file with the normal download client.
    overwrite
        Re-download files that already exist.
    errors
        ``"ignore"`` records failed downloads in result rows. ``"raise"``
        propagates downloader errors.

    Returns
    -------
    pandas.DataFrame
        Result rows using the same schema as the plan with ``dry_run=False``.
    """

    if errors not in {"ignore", "raise"}:
        raise ValueError("errors must be 'ignore' or 'raise'")
    _ensure_plan_columns(plan)

    rows: list[dict[str, Any]] = []
    for row in plan.to_dict(orient="records"):
        result = dict(row)
        result["dry_run"] = False
        url = result.get("url")
        cache_path = Path(str(result.get("cache_path")))
        if result.get("status") == "error" or not url:
            result["action"] = "skipped"
            rows.append(result)
            continue
        if cache_path.exists() and not overwrite:
            result.update({"status": "cached", "action": "skipped", "error": None})
            rows.append(result)
            continue
        try:
            cached = _download(
                url,
                cache_path,
                downloader=downloader,
                overwrite=overwrite,
            )
            result.update(
                {
                    "cache_path": str(cached),
                    "status": "cached",
                    "action": "downloaded",
                    "error": None,
                }
            )
        except Exception as exc:
            if errors == "raise":
                raise
            result.update({"status": "error", "action": "failed", "error": str(exc)})
        rows.append(result)

    return pd.DataFrame(rows, columns=_CACHE_WARMUP_COLUMNS)


def _selected_tables(
    *,
    tables: str | Sequence[str] | None,
    source_families: str | Sequence[str] | None,
    cycles: str | int | Sequence[str | int] | None,
    recipe: object | None,
) -> tuple[str, ...]:
    selected: list[str] = []
    selected.extend(_normalize_table_names(tables))
    selected.extend(_tables_from_families(source_families, cycles))
    selected.extend(_tables_from_recipe(recipe))
    return tuple(dict.fromkeys(selected))


def _normalize_table_names(tables: str | Sequence[str] | None) -> tuple[str, ...]:
    if tables is None:
        return ()
    raw_tables = (tables,) if isinstance(tables, str) else tuple(tables)
    return tuple(normalize_table_name(table) for table in raw_tables)


def _tables_from_families(
    source_families: str | Sequence[str] | None,
    cycles: str | int | Sequence[str | int] | None,
) -> tuple[str, ...]:
    if source_families is None:
        return ()
    if cycles is None:
        raise ValueError("cycles are required when source_families are provided")
    families = (
        (source_families,)
        if isinstance(source_families, str)
        else tuple(source_families)
    )
    cycle_values = (cycles,) if isinstance(cycles, str | int) else tuple(cycles)
    normalized_cycles = tuple(normalize_cycle(cycle) for cycle in cycle_values)
    return tuple(
        table_name_for_cycle(str(family).strip().upper(), cycle)
        for family in families
        for cycle in normalized_cycles
    )


def _tables_from_recipe(recipe: object | None) -> tuple[str, ...]:
    if recipe is None:
        return ()
    frame = _recipe_source_table_frame(recipe)
    if frame.empty or "source_table" not in frame.columns:
        return ()
    return tuple(
        normalize_table_name(table)
        for table in frame["source_table"].dropna().tolist()
        if str(table).strip()
    )


def _recipe_source_table_frame(recipe: object) -> pd.DataFrame:
    from nhanespy.dataset import (
        CrossSectionalRecipe,
        RecipeBuildResult,
        recipe_to_dataframe,
    )

    if isinstance(recipe, RecipeBuildResult):
        if not recipe.mappings.empty:
            return recipe.mappings
        return recipe.recipe
    if isinstance(recipe, CrossSectionalRecipe):
        return recipe_to_dataframe(recipe)
    if isinstance(recipe, pd.DataFrame):
        return recipe
    raise TypeError(
        "recipe must be a CrossSectionalRecipe, RecipeBuildResult, or DataFrame"
    )


def _plan_row(
    table_name: str,
    *,
    cache_dir: str | Path | None,
    base_url: str | None,
    resolver: CachePlanResolver | None,
) -> dict[str, Any]:
    evidence = _resolve_evidence(table_name, resolver)
    try:
        url = evidence.get("data_url") or table_file_url(table_name, base_url=base_url)
        cache_path = cached_xpt_path(str(url), cache_dir=cache_dir)
        cycle_id = _cycle_id_for_table(table_name)
        evidence_status = evidence.get("status")
        if evidence_status and evidence_status != "available":
            status = str(evidence_status)
            action = "none"
        else:
            _reject_unloadable_url(str(url))
            status = "cached" if cache_path.exists() else "planned"
            action = "skipped" if status == "cached" else "download"
        return {
            "table": table_name,
            "cycle_id": cycle_id,
            "component": evidence.get("component"),
            "url": str(url),
            "cache_path": str(cache_path),
            "status": status,
            "action": action,
            "error": None,
            "dry_run": True,
        }
    except Exception as exc:
        return {
            "table": table_name,
            "cycle_id": None,
            "component": evidence.get("component"),
            "url": evidence.get("data_url"),
            "cache_path": None,
            "status": "error",
            "action": "none",
            "error": str(exc),
            "dry_run": True,
        }


def _resolve_evidence(
    table_name: str,
    resolver: CachePlanResolver | None,
) -> dict[str, Any]:
    if resolver is None:
        return {}
    evidence = resolver(table_name)
    if evidence is None:
        return {}
    if isinstance(evidence, PublicTable):
        return {
            "data_url": evidence.data_url,
            "component": evidence.component,
            "status": evidence.status,
        }
    if isinstance(evidence, Mapping):
        return dict(evidence)
    raise TypeError("resolver must return PublicTable, mapping, or None")


def _cycle_id_for_table(table_name: str) -> str | None:
    try:
        return cycle_for_table(table_name).cycle_id
    except ValueError:
        return None


def _ensure_plan_columns(plan: pd.DataFrame) -> None:
    missing = [column for column in _CACHE_WARMUP_COLUMNS if column not in plan.columns]
    if missing:
        formatted = ", ".join(missing)
        raise KeyError(f"plan missing required columns: {formatted}")


def _download(
    url: str,
    cache_path: Path,
    *,
    downloader: CachePlanDownloader | None,
    overwrite: bool,
) -> Path:
    if downloader is not None:
        result = downloader(url, cache_path)
        return Path(result) if result is not None else cache_path
    cache_root = cache_path.parent.parent
    return download_xpt_file(url, cache_dir=cache_root, overwrite=overwrite)


__all__ = ["cache_warmup_execute", "cache_warmup_plan"]
