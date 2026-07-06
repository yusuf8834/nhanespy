"""Cache path helpers for NHANESPy."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from nhanespy.options import NHANESPY_CACHE_DIR_ENV, resolve_cache_dir

DEFAULT_CACHE_ENV = NHANESPY_CACHE_DIR_ENV
CACHE_STAGES = frozenset(
    {"docs", "metadata", "parsed", "translated", "workflow", "xpt"}
)


def default_cache_dir() -> Path:
    """Return the default NHANESPy cache directory.

    Returns
    -------
    pathlib.Path
        Cache root. If ``NHANESPY_CACHE_DIR`` is set, that value is used.
        Otherwise the cache lives under the user's home directory.

    Examples
    --------
    >>> from nhanespy.cache import default_cache_dir
    >>> default_cache_dir().name
    'nhanespy'
    """

    configured = resolve_cache_dir() or os.environ.get(DEFAULT_CACHE_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "nhanespy"


def ensure_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Create and return a cache root directory.

    Parameters
    ----------
    cache_dir
        Optional cache directory. When omitted, :func:`default_cache_dir` is
        used.

    Returns
    -------
    pathlib.Path
        Existing cache directory path.
    """

    root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else default_cache_dir()
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_cache_stage_dir(stage: str, cache_dir: str | Path | None = None) -> Path:
    """Create and return a staged cache directory.

    Parameters
    ----------
    stage
        Cache stage name. Supported values are ``"docs"``, ``"metadata"``,
        ``"parsed"``, ``"translated"``, ``"workflow"``, and ``"xpt"``.
    cache_dir
        Optional cache root. When omitted, :func:`default_cache_dir` is used.

    Returns
    -------
    pathlib.Path
        Existing stage directory path.
    """

    if stage not in CACHE_STAGES:
        supported = ", ".join(sorted(CACHE_STAGES))
        raise ValueError(f"Unsupported cache stage {stage!r}; expected {supported}")

    stage_dir = ensure_cache_dir(cache_dir) / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir


def cached_source_path(
    url: str,
    *,
    stage: str,
    cache_dir: str | Path | None = None,
    uppercase_filename: bool = False,
) -> Path:
    """Return a deterministic staged cache path for a source URL.

    Parameters
    ----------
    url
        Source URL.
    stage
        Cache stage directory.
    cache_dir
        Optional cache root.
    uppercase_filename
        Whether to uppercase the original filename in the cache path. XPT
        paths keep the Phase 1 behavior by using uppercase filenames.

    Returns
    -------
    pathlib.Path
        Cache path in ``<cache_dir>/<stage>/<hash>_<filename>``.
    """

    parsed = urlparse(url)
    filename = Path(parsed.path).name or "download"
    if uppercase_filename:
        filename = filename.upper()
    digest = sha256(url.encode("utf-8")).hexdigest()[:12]
    return ensure_cache_stage_dir(stage, cache_dir) / f"{digest}_{filename}"


def cached_doc_path(url: str, cache_dir: str | Path | None = None) -> Path:
    """Return the deterministic cache path for an NHANES documentation URL.

    Parameters
    ----------
    url
        Source HTML documentation/codebook URL.
    cache_dir
        Optional cache root.

    Returns
    -------
    pathlib.Path
        Cache path in ``<cache_dir>/docs/<hash>_<filename>``.
    """

    return cached_source_path(url, stage="docs", cache_dir=cache_dir)


def cached_xpt_path(url: str, cache_dir: str | Path | None = None) -> Path:
    """Return the deterministic cache path for an NHANES XPT URL.

    Parameters
    ----------
    url
        Source XPT URL.
    cache_dir
        Optional cache directory. When omitted, :func:`default_cache_dir` is
        used.

    Returns
    -------
    pathlib.Path
        Cache path in ``<cache_dir>/xpt/<hash>_<filename>``.

    Notes
    -----
    A short SHA-256 prefix prevents collisions between different CDC or mirror
    URLs that share the same filename.
    """

    return cached_source_path(
        url,
        stage="xpt",
        cache_dir=cache_dir,
        uppercase_filename=True,
    )
