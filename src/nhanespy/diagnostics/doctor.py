"""Environment, source, cache, and metadata diagnostics."""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from nhanespy._version import get_version
from nhanespy.cache import CACHE_STAGES, DEFAULT_CACHE_ENV, default_cache_dir
from nhanespy.download import DEFAULT_NHANES_BASE_URL
from nhanespy.metadata import MetadataCatalog, get_default_catalog
from nhanespy.options import NHANES_TABLE_BASE_ENV, get_options, resolve_source_base_url


def _cache_root(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return default_cache_dir()


def _stage_counts(root: Path) -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = {}
    for stage in sorted(CACHE_STAGES):
        path = root / stage
        if path.exists():
            file_count = sum(1 for item in path.iterdir() if item.is_file())
        else:
            file_count = 0
        stages[stage] = {
            "path": str(path),
            "exists": path.exists(),
            "file_count": file_count,
        }
    return stages


def _source_report() -> dict[str, Any]:
    configured_table_base = os.environ.get(NHANES_TABLE_BASE_ENV)
    options = get_options()
    return {
        "default_base_url": DEFAULT_NHANES_BASE_URL,
        "nhanes_table_base_env": NHANES_TABLE_BASE_ENV,
        "configured_table_base": configured_table_base,
        "configured_options_source_base": options.source_base_url,
        "active_table_base": resolve_source_base_url() or DEFAULT_NHANES_BASE_URL,
    }


def _source_snapshots(catalog: MetadataCatalog) -> list[dict[str, Any]]:
    snapshots: dict[str, dict[str, Any]] = {}
    for table in catalog.tables:
        snapshot = table.source_snapshot
        if snapshot is None:
            continue
        snapshots[snapshot.snapshot_id] = {
            "snapshot_id": snapshot.snapshot_id,
            "source_kind": snapshot.source_kind,
            "source_url": snapshot.source_url,
            "collection_date": snapshot.collection_date,
            "source_version": snapshot.source_version,
            "generated_at": snapshot.generated_at,
            "description": snapshot.description,
        }
    return list(snapshots.values())


def _ingestion_failures(catalog: MetadataCatalog) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for table in catalog.tables:
        for status in table.ingestion_status:
            if status.status.casefold() in {"failed", "error"}:
                failures.append(
                    {
                        "table_name": status.table_name,
                        "stage": status.stage,
                        "status": status.status,
                        "message": status.message,
                        "checked_at": status.checked_at,
                        "source_url": status.source_url,
                    }
                )
    return failures


def _metadata_report(catalog: MetadataCatalog) -> dict[str, Any]:
    return {
        "catalog_type": type(catalog).__name__,
        "table_count": len(catalog.tables),
        "variable_count": len(catalog.variables),
        "source_snapshots": _source_snapshots(catalog),
        "ingestion_failure_count": len(_ingestion_failures(catalog)),
        "ingestion_failures": _ingestion_failures(catalog),
    }


def doctor(
    *,
    cache_dir: str | Path | None = None,
    catalog: MetadataCatalog | None = None,
    include_cache_counts: bool = True,
    print_report: bool = False,
) -> dict[str, Any]:
    """Return NHANESPy environment, source, cache, and metadata diagnostics.

    Parameters
    ----------
    cache_dir
        Optional cache root to inspect. When omitted, NHANESPy's default cache
        root is reported without creating it.
    catalog
        Optional metadata catalog. When omitted, the default catalog is used.
    include_cache_counts
        Whether to count files in each cache stage. Counts only inspect direct
        stage children and avoid recursive scans.
    print_report
        If ``True``, print a stable human-readable summary in addition to
        returning structured data.

    Returns
    -------
    dict
        Structured diagnostic report with ``package``, ``python``, ``pandas``,
        ``cache``, ``sources``, and ``metadata`` sections.

    Examples
    --------
    >>> import nhanespy as nh
    >>> report = nh.doctor(include_cache_counts=False)
    >>> sorted(report)
    ['cache', 'metadata', 'package', 'pandas', 'python', 'sources']
    """

    active_catalog = catalog or get_default_catalog()
    root = _cache_root(cache_dir)
    report: dict[str, Any] = {
        "package": {
            "name": "nhanespy",
            "version": get_version(),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "pandas": {
            "version": pd.__version__,
        },
        "cache": {
            "root": str(root),
            "exists": root.exists(),
            "env_var": DEFAULT_CACHE_ENV,
            "env_value": os.environ.get(DEFAULT_CACHE_ENV),
            "stages": _stage_counts(root) if include_cache_counts else {},
        },
        "sources": _source_report(),
        "metadata": _metadata_report(active_catalog),
    }

    if print_report:
        print(format_doctor_report(report))

    return report


def format_doctor_report(report: Mapping[str, Any]) -> str:
    """Format a structured doctor report for notebook or console display.

    Parameters
    ----------
    report
        Structured report returned by :func:`doctor`.

    Returns
    -------
    str
        Stable human-readable summary.
    """

    package = report["package"]
    python = report["python"]
    pandas = report["pandas"]
    cache = report["cache"]
    sources = report["sources"]
    metadata = report["metadata"]

    lines = [
        "NHANESPy Doctor",
        f"package: {package['name']} {package['version']}",
        f"python: {python['version']}",
        f"pandas: {pandas['version']}",
        f"cache root: {cache['root']} (exists={cache['exists']})",
        f"source base: {sources['active_table_base']}",
        (
            "metadata: "
            f"{metadata['table_count']} tables, "
            f"{metadata['variable_count']} variables, "
            f"{len(metadata['source_snapshots'])} source snapshots"
        ),
        f"ingestion failures: {metadata['ingestion_failure_count']}",
    ]

    stages = cache.get("stages", {})
    if stages:
        lines.append("cache stages:")
        for stage, detail in stages.items():
            lines.append(
                f"  {stage}: {detail['file_count']} files "
                f"(exists={detail['exists']})"
            )

    return "\n".join(lines)


__all__ = ["doctor", "format_doctor_report"]
