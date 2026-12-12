"""File-backed checkpoints for reusable NHANESPy workflow steps.

The checkpoint API is experimental. It is useful for avoiding repeated
expensive data and modeling steps, but record schemas may still evolve before a
stable public release.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nhanespy.cache import ensure_cache_stage_dir

from .fingerprint import stable_json

CHECKPOINT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """JSON-serializable metadata for a workflow checkpoint."""

    name: str
    fingerprint: str
    status: str
    created_at: str
    completed_at: str | None = None
    output_paths: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = CHECKPOINT_SCHEMA_VERSION

    @classmethod
    def completed(
        cls,
        name: str,
        fingerprint: str,
        *,
        output_paths: tuple[str, ...] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> CheckpointRecord:
        """Create a completed checkpoint record with current UTC timestamps."""

        timestamp = _utc_now()
        return cls(
            name=name,
            fingerprint=fingerprint,
            status="completed",
            created_at=timestamp,
            completed_at=timestamp,
            output_paths=output_paths,
            metadata=metadata or {},
        )


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    """Result returned by :meth:`CheckpointStore.run`."""

    record: CheckpointRecord
    reused: bool


class CheckpointStore:
    """File-backed checkpoint store under the NHANESPy workflow cache stage.

    Parameters
    ----------
    root
        Optional cache root. When omitted, NHANESPy cache settings are used.
    namespace
        Logical namespace used to isolate checkpoint files.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        namespace: str = "default",
    ) -> None:
        cache_root = ensure_cache_stage_dir("workflow", root)
        self.root = cache_root / _safe_name(namespace)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, name: str) -> Path:
        """Return the checkpoint JSON path for a workflow step."""

        return self.root / f"{_safe_name(name)}.checkpoint.json"

    def load(self, name: str) -> CheckpointRecord | None:
        """Load a checkpoint record if it exists."""

        path = self.path_for(name)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CheckpointRecord(
            name=payload["name"],
            fingerprint=payload["fingerprint"],
            status=payload["status"],
            created_at=payload["created_at"],
            completed_at=payload.get("completed_at"),
            output_paths=tuple(payload.get("output_paths", ())),
            metadata=payload.get("metadata", {}),
            schema_version=payload.get("schema_version", CHECKPOINT_SCHEMA_VERSION),
        )

    def save(self, record: CheckpointRecord) -> Path:
        """Write a checkpoint record and return its path."""

        path = self.path_for(record.name)
        payload = stable_json(asdict(record))
        path.write_text(f"{payload}\n", encoding="utf-8")
        return path

    def reusable(self, name: str, fingerprint: str) -> bool:
        """Return whether an existing completed checkpoint matches a fingerprint."""

        record = self.load(name)
        return (
            record is not None
            and record.status == "completed"
            and record.fingerprint == fingerprint
        )

    def run(
        self,
        name: str,
        fingerprint: str,
        build: Callable[[], Mapping[str, Any] | None],
        *,
        force: bool = False,
        output_paths: tuple[str, ...] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> CheckpointResult:
        """Reuse or rebuild a checkpointed workflow step.

        ``build`` is called only when no completed matching checkpoint exists or
        when ``force=True``. Values returned from ``build`` are merged into the
        checkpoint metadata under stable JSON serialization.
        """

        if not force:
            existing = self.load(name)
            if (
                existing is not None
                and existing.status == "completed"
                and existing.fingerprint == fingerprint
            ):
                return CheckpointResult(record=existing, reused=True)

        build_metadata = build() or {}
        combined_metadata = dict(metadata or {})
        combined_metadata.update(build_metadata)
        record = CheckpointRecord.completed(
            name,
            fingerprint,
            output_paths=output_paths,
            metadata=combined_metadata,
        )
        self.save(record)
        return CheckpointResult(record=record, reused=False)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(value: str) -> str:
    safe = "".join(
        char if char.isalnum() or char in {"-", "_"} else "-" for char in value
    )
    safe = safe.strip("-_")
    if not safe:
        raise ValueError("Checkpoint name or namespace cannot be empty")
    return safe


__all__ = [
    "CheckpointRecord",
    "CheckpointResult",
    "CheckpointStore",
]
