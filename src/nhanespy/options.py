"""Package-level options for NHANESPy access and cleaning defaults.

The R reference package exposes ``nhanesOptions()`` and honors
``NHANES_TABLE_BASE`` for alternate CDC mirrors. NHANESPy keeps the same
capability but uses an immutable dataclass plus explicit setter/context
helpers. Function arguments still take precedence over package options.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

NHANES_TABLE_BASE_ENV = "NHANES_TABLE_BASE"
NHANESPY_CACHE_DIR_ENV = "NHANESPY_CACHE_DIR"
DEFAULT_NHANES_BASE_URL = "https://wwwn.cdc.gov"
DEFAULT_TIMEOUT = 60.0
DEFAULT_RETRIES = 2
DEFAULT_RETRY_DELAY = 0.0


@dataclass(frozen=True, slots=True)
class NHANESPyOptions:
    """Global defaults used by NHANESPy when call arguments are omitted.

    Parameters
    ----------
    cache_dir
        Default cache root. If omitted, ``NHANESPY_CACHE_DIR`` is honored by
        cache helpers before falling back to ``~/.cache/nhanespy``.
    source_base_url
        Alternate CDC source base, equivalent in purpose to the R package's
        ``NHANES_TABLE_BASE`` behavior. Explicit function arguments override
        this value. If both are omitted, ``NHANES_TABLE_BASE`` is honored.
    timeout
        Default network timeout in seconds.
    retries
        Default retry count after the initial network attempt.
    retry_delay
        Default delay between retry attempts in seconds.
    translate
        Default translated-load preference reserved for Phase 4 translation
        APIs. Raw table loading remains raw until translation is implemented.
    cleanse_numeric
        Default numeric cleansing preference reserved for Phase 4 translation
        and cleaning APIs.
    log_access
        Whether URL access should be logged by callers that support logging.

    Notes
    -----
    This is a Pythonic counterpart to R ``nhanesA::nhanesOptions``. It is not
    an exact API clone: options are typed, explicit call arguments win, and the
    context manager should be preferred for temporary changes in tests or
    notebooks.
    """

    cache_dir: str | Path | None = None
    source_base_url: str | None = None
    timeout: float = DEFAULT_TIMEOUT
    retries: int = DEFAULT_RETRIES
    retry_delay: float = DEFAULT_RETRY_DELAY
    translate: bool = False
    cleanse_numeric: bool = False
    log_access: bool = False


_OPTIONS = NHANESPyOptions()


def get_options() -> NHANESPyOptions:
    """Return current package options.

    Returns
    -------
    NHANESPyOptions
        Immutable snapshot of current package defaults.
    """

    return _OPTIONS


def set_options(**kwargs: object) -> NHANESPyOptions:
    """Set package options and return the previous option snapshot.

    Parameters
    ----------
    **kwargs
        Option names and values accepted by :class:`NHANESPyOptions`.

    Returns
    -------
    NHANESPyOptions
        Previous options, useful for manual restoration.

    Raises
    ------
    TypeError
        If an unknown option name is supplied.

    Examples
    --------
    >>> from nhanespy.options import get_options, set_options
    >>> old = set_options(timeout=30)
    >>> get_options().timeout
    30
    >>> _ = set_options(timeout=old.timeout)
    """

    global _OPTIONS
    previous = _OPTIONS
    _OPTIONS = replace(_OPTIONS, **kwargs)
    return previous


def reset_options() -> NHANESPyOptions:
    """Reset package options to defaults and return the previous snapshot."""

    global _OPTIONS
    previous = _OPTIONS
    _OPTIONS = NHANESPyOptions()
    return previous


@contextmanager
def options_context(**kwargs: object) -> Iterator[NHANESPyOptions]:
    """Temporarily set package options within a context.

    Parameters
    ----------
    **kwargs
        Temporary option values accepted by :class:`NHANESPyOptions`.

    Yields
    ------
    NHANESPyOptions
        Active option snapshot inside the context.
    """

    previous = set_options(**kwargs)
    try:
        yield get_options()
    finally:
        set_options(**asdict(previous))


def resolve_cache_dir(cache_dir: str | Path | None = None) -> str | Path | None:
    """Return explicit cache root or configured package cache root."""

    if cache_dir is not None:
        return cache_dir
    return get_options().cache_dir


def resolve_source_base_url(source_base_url: str | None = None) -> str | None:
    """Return explicit, configured, or environment source-base override."""

    configured = (
        source_base_url
        or get_options().source_base_url
        or os.environ.get(NHANES_TABLE_BASE_ENV)
        or ""
    ).strip()
    return configured.rstrip("/") or None


def resolve_timeout(timeout: float | None = None) -> float:
    """Return explicit timeout or configured package timeout."""

    return float(get_options().timeout if timeout is None else timeout)


def resolve_retries(retries: int | None = None) -> int:
    """Return explicit retry count or configured package retry count."""

    return int(get_options().retries if retries is None else retries)


def resolve_retry_delay(retry_delay: float | None = None) -> float:
    """Return explicit retry delay or configured package retry delay."""

    return float(get_options().retry_delay if retry_delay is None else retry_delay)


__all__ = [
    "DEFAULT_NHANES_BASE_URL",
    "DEFAULT_RETRIES",
    "DEFAULT_RETRY_DELAY",
    "DEFAULT_TIMEOUT",
    "NHANESPY_CACHE_DIR_ENV",
    "NHANESPyOptions",
    "NHANES_TABLE_BASE_ENV",
    "get_options",
    "options_context",
    "reset_options",
    "resolve_cache_dir",
    "resolve_retries",
    "resolve_retry_delay",
    "resolve_source_base_url",
    "resolve_timeout",
    "set_options",
]
