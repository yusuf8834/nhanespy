"""Structured logging helpers for workflow scripts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .fingerprint import stable_json


def configure_workflow_logger(
    name: str,
    *,
    log_path: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return a logger for workflow scripts."""

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(stream_handler)

    if log_path is not None:
        destination = Path(log_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(file_handler)

    return logger


def log_workflow_event(
    logger: logging.Logger,
    event: str,
    *,
    status: str,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Emit a single JSON log event with UTC timestamp."""

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "status": status,
        "metadata": dict(metadata or {}),
    }
    logger.info(stable_json(payload))


__all__ = [
    "configure_workflow_logger",
    "log_workflow_event",
]
