"""Stable fingerprint helpers for reproducible workflow steps."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any


def stable_json(value: Any) -> str:
    """Return a deterministic JSON representation of a workflow value.

    The normalizer handles common Python objects used in manifests and configs:
    dataclasses, mappings, sequences, sets, paths, dates, and primitive values.
    Dictionary keys are sorted and sets are sorted by their normalized JSON
    representation so equivalent inputs produce the same byte stream.
    """

    normalized = _normalize(value)
    return json.dumps(
        normalized,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def stable_fingerprint(*values: Any, algorithm: str = "sha256") -> str:
    """Hash one or more workflow values with deterministic JSON serialization.

    Parameters
    ----------
    *values
        Values to normalize and hash.
    algorithm
        Hash algorithm. Only ``"sha256"`` is currently supported.

    Returns
    -------
    str
        Hex digest of the deterministic JSON payload.
    """

    if algorithm != "sha256":
        raise ValueError("Only sha256 fingerprints are currently supported")

    payload = stable_json(values)
    return sha256(payload.encode("utf-8")).hexdigest()


def _normalize(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    if is_dataclass(value):
        return _normalize(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _normalize(item)
            for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))
        }
    if isinstance(value, set | frozenset):
        normalized_items = [_normalize(item) for item in value]
        return sorted(normalized_items, key=lambda item: stable_json(item))
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_normalize(item) for item in value]
    if isinstance(value, bytes | bytearray):
        return value.decode("utf-8", errors="replace")
    return repr(value)


__all__ = [
    "stable_fingerprint",
    "stable_json",
]
