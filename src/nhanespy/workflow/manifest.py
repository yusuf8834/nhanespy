"""Run manifest helpers for auditable NHANESPy workflows.

The run manifest schema is experimental but intended to make expensive
workflows reproducible by recording sources, cache paths, configs, outputs,
parameters, metrics, software versions, and a workflow fingerprint.
"""

from __future__ import annotations

import json
import platform
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from nhanespy import __version__

from .fingerprint import stable_json

RUN_MANIFEST_SCHEMA_VERSION = 1


def build_run_manifest(
    *,
    run_id: str | None = None,
    name: str,
    status: str,
    fingerprint: str | None = None,
    sources: Sequence[Mapping[str, Any]] = (),
    cache_paths: Sequence[str | Path] = (),
    config_paths: Sequence[str | Path] = (),
    output_paths: Sequence[str | Path] = (),
    parameters: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    dependencies: Sequence[str] = ("pandas", "scikit-learn"),
) -> dict[str, Any]:
    """Build a JSON-serializable run manifest dictionary.

    Parameters
    ----------
    run_id
        Optional run identifier. A timestamp/UUID identifier is generated when
        omitted.
    name, status
        Human-readable workflow name and status.
    fingerprint
        Optional deterministic workflow fingerprint.
    sources, cache_paths, config_paths, output_paths
        Provenance paths and source records to include.
    parameters, metrics, metadata
        Optional structured run details.
    dependencies
        Distribution names whose installed versions should be recorded.

    Returns
    -------
    dict
        JSON-serializable run manifest.
    """

    created = datetime.now(timezone.utc)
    created_at = created.isoformat(timespec="seconds")
    timestamp_id = created.strftime("%Y%m%dT%H%M%SZ")
    generated_run_id = (
        run_id
        or f"{timestamp_id}-{uuid.uuid4().hex[:8]}"
    )
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": generated_run_id,
        "name": name,
        "status": status,
        "created_at": created_at,
        "fingerprint": fingerprint,
        "sources": list(sources),
        "cache_paths": [str(path) for path in cache_paths],
        "config_paths": [str(path) for path in config_paths],
        "output_paths": [str(path) for path in output_paths],
        "parameters": dict(parameters or {}),
        "metrics": dict(metrics or {}),
        "metadata": dict(metadata or {}),
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "nhanespy": __version__,
            "dependencies": _dependency_versions(dependencies),
        },
    }


def write_run_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    """Write a run manifest as stable, pretty JSON and return the path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    normalized = json.loads(stable_json(manifest))
    destination.write_text(
        json.dumps(normalized, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def _dependency_versions(names: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


__all__ = [
    "build_run_manifest",
    "write_run_manifest",
]
