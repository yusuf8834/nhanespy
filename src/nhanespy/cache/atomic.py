"""Atomic writes for cache files."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


@contextmanager
def atomic_write(destination: Path) -> Iterator[BinaryIO]:
    """Open a temporary file that replaces ``destination`` on success.

    The temporary file is in the same directory, so the replacement is atomic:
    ``destination`` is either complete or untouched. Any exception in the
    ``with`` block, including ``KeyboardInterrupt``, removes the temporary file.

    Parameters
    ----------
    destination
        Final cache file path. An existing file is replaced.

    Yields
    ------
    BinaryIO
        Writable binary file.
    """

    # Not tempfile.mkstemp: it creates files only the owner can read, which
    # would break cache directories shared between users.
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            yield file
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
