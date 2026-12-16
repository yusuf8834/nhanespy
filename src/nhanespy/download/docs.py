"""Download and cache NHANES documentation/codebook HTML pages."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse

from nhanespy.cache import cached_doc_path
from nhanespy.cache.atomic import atomic_write
from nhanespy.metadata import TableMetadata
from nhanespy.options import (
    resolve_cache_dir,
    resolve_retries,
    resolve_retry_delay,
    resolve_source_base_url,
    resolve_timeout,
)

from .client import (
    DEFAULT_NHANES_BASE_URL,
    NHANESDownloadError,
    _check_complete,
    _download_error_message,
    _finish_failed_attempt,
    _open_url,
    normalize_nhanes_url,
)


@dataclass(frozen=True, slots=True)
class CachedHtmlDocument:
    """Describe a cached NHANES documentation/codebook page.

    Parameters
    ----------
    source_url
        Normalized source URL used for the cache lookup.
    cache_path
        Local HTML cache path.
    metadata_path
        Local sidecar JSON metadata path.
    fetched_at
        UTC timestamp when the source was fetched. Existing cache entries may
        have ``None`` if no sidecar metadata was available.
    status_code
        HTTP status code when available from the opener response.
    from_cache
        Whether this result reused an existing cache entry.
    """

    source_url: str
    cache_path: Path
    metadata_path: Path
    fetched_at: str | None
    status_code: int | None
    from_cache: bool


HtmlOpener = Callable[[str, float], BinaryIO]


def _configured_source_base(source_base_url: str | None) -> str | None:
    return resolve_source_base_url(source_base_url)


def normalize_document_url(
    url: str,
    *,
    source_base_url: str | None = None,
) -> str:
    """Return an absolute documentation URL with optional source-base override.

    Parameters
    ----------
    url
        Absolute CDC documentation URL or an NHANES path beginning with
        ``"/Nchs/"``.
    source_base_url
        Optional source base. When provided, CDC ``/Nchs/`` URLs are rewritten
        to this base. When omitted, ``NHANES_TABLE_BASE`` is honored if set.

    Returns
    -------
    str
        Absolute URL for fetching or cache lookup.
    """

    base = _configured_source_base(source_base_url)
    normalized = normalize_nhanes_url(url, base_url=base)
    if base is None:
        return normalized

    parsed = urlparse(normalized)
    default = urlparse(DEFAULT_NHANES_BASE_URL)
    if (
        parsed.netloc.casefold() == default.netloc.casefold()
        and parsed.path.casefold().startswith("/nchs/")
    ):
        replacement = urlparse(base)
        return urlunparse(
            (
                replacement.scheme,
                replacement.netloc,
                parsed.path,
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )
    return normalized


def documentation_url_for_table(table: TableMetadata) -> str:
    """Return a documentation/codebook URL for a table.

    Parameters
    ----------
    table
        Table metadata. ``doc_url`` is preferred. If absent, a ``.htm`` URL is
        derived from an XPT ``file_url``.

    Returns
    -------
    str
        Documentation/codebook URL.

    Raises
    ------
    ValueError
        If no documentation URL can be inferred.
    """

    if table.doc_url:
        return table.doc_url

    source = table.file_url.strip()
    if source.casefold().endswith(".xpt"):
        return f"{source[:-4]}.htm"

    raise ValueError(f"Table {table.name} does not define a documentation URL")


def _metadata_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.name}.json")


def _response_status(response: BinaryIO) -> int | None:
    status = getattr(response, "status", None)
    if isinstance(status, int):
        return status

    getcode = getattr(response, "getcode", None)
    if callable(getcode):
        code = getcode()
        if isinstance(code, int):
            return code
    return None


def _record_from_metadata(
    cache_path: Path,
    metadata_path: Path,
    *,
    source_url: str,
) -> CachedHtmlDocument:
    data: dict[str, Any] = {}
    if metadata_path.exists():
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
        except ValueError:
            # Truncated by an interrupted write in NHANESPy 0.5.0 or older.
            # The sidecar is informational, so the cached page stays usable.
            pass
    return CachedHtmlDocument(
        source_url=str(data.get("source_url", source_url)),
        cache_path=cache_path,
        metadata_path=metadata_path,
        fetched_at=data.get("fetched_at"),
        status_code=data.get("status_code"),
        from_cache=True,
    )


def _write_metadata(record: CachedHtmlDocument) -> None:
    payload = {
        "source_url": record.source_url,
        "fetched_at": record.fetched_at,
        "status_code": record.status_code,
        "cache_path": str(record.cache_path),
    }
    with atomic_write(record.metadata_path) as file:
        file.write(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))


def cache_html_document(
    url: str,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    retry_delay: float | None = None,
    opener: HtmlOpener = _open_url,
) -> CachedHtmlDocument:
    """Fetch or reuse an NHANES documentation/codebook HTML page.

    Parameters
    ----------
    url
        Absolute CDC documentation URL or an NHANES path beginning with
        ``"/Nchs/"``.
    cache_dir
        Optional cache root. When omitted, package options and
        ``NHANESPY_CACHE_DIR`` are used.
    overwrite
        If ``True``, fetch even when the HTML cache file already exists.
    source_base_url
        Optional source-base override for CDC ``/Nchs/`` URLs. This mirrors the
        R reference package's ``NHANES_TABLE_BASE`` workflow and lets tests use
        fixture-backed mirrors.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used. HTTP 4xx responses other than 408 and 429
        are not retried.
    retry_delay
        Delay in seconds between attempts. When omitted, package options are
        used.
    opener
        Injectable URL opener used by tests.

    Returns
    -------
    CachedHtmlDocument
        Cache record containing source URL, local path, fetch timestamp, and
        HTTP status when available.

    Raises
    ------
    NHANESDownloadError
        If all download attempts fail.

    Examples
    --------
    >>> from nhanespy.download import cache_html_document
    >>> # Uses the cache on repeated calls and writes into the docs stage.
    >>> # cache_html_document("/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm")
    """

    normalized_url = normalize_document_url(url, source_base_url=source_base_url)
    resolved_cache_dir = resolve_cache_dir(cache_dir)
    resolved_timeout = resolve_timeout(timeout)
    resolved_retries = resolve_retries(retries)
    resolved_retry_delay = resolve_retry_delay(retry_delay)
    cache_path = cached_doc_path(normalized_url, resolved_cache_dir)
    metadata_path = _metadata_path(cache_path)
    if cache_path.exists() and not overwrite:
        return _record_from_metadata(
            cache_path,
            metadata_path,
            source_url=normalized_url,
        )

    attempts = max(0, resolved_retries) + 1
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with opener(normalized_url, resolved_timeout) as response:
                payload = response.read()
                _check_complete(response, len(payload))
                status_code = _response_status(response)
            fetched_at = datetime.now(timezone.utc).isoformat()
            with atomic_write(cache_path) as file:
                file.write(payload)
            record = CachedHtmlDocument(
                source_url=normalized_url,
                cache_path=cache_path,
                metadata_path=metadata_path,
                fetched_at=fetched_at,
                status_code=status_code,
                from_cache=False,
            )
            _write_metadata(record)
            return record
        except (OSError, HTTPError, URLError, IncompleteRead) as exc:
            last_error = exc
            if not _finish_failed_attempt(exc):
                break
            if attempt < attempts and resolved_retry_delay > 0:
                time.sleep(resolved_retry_delay)

    raise NHANESDownloadError(
        _download_error_message(
            "NHANES documentation page", normalized_url, last_error
        )
    ) from last_error


def cache_table_document(
    table: TableMetadata,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    retry_delay: float | None = None,
    opener: HtmlOpener = _open_url,
) -> CachedHtmlDocument:
    """Fetch or reuse the documentation/codebook page for a table.

    Parameters
    ----------
    table
        Table metadata with ``doc_url`` or an XPT ``file_url``.
    cache_dir
        Optional cache root. When omitted, package options and
        ``NHANESPY_CACHE_DIR`` are used.
    overwrite
        If ``True``, fetch even when the HTML cache file already exists.
    source_base_url
        Optional source-base override for CDC ``/Nchs/`` URLs.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used. HTTP 4xx responses other than 408 and 429
        are not retried.
    retry_delay
        Delay in seconds between attempts. When omitted, package options are
        used.
    opener
        Injectable URL opener used by tests.

    Returns
    -------
    CachedHtmlDocument
        Cache record for the table documentation page.

    Notes
    -----
    This function only caches the source HTML. Parse it separately with
    :func:`nhanespy.metadata.parse_cached_codebook` when generating metadata.
    """

    return cache_html_document(
        documentation_url_for_table(table),
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        retry_delay=retry_delay,
        opener=opener,
    )


def read_cached_html(record: CachedHtmlDocument, *, encoding: str = "utf-8") -> str:
    """Read cached HTML text from a cache record.

    Parameters
    ----------
    record
        Cache record returned by :func:`cache_html_document` or
        :func:`cache_table_document`.
    encoding
        Text encoding used to decode the cached bytes.

    Returns
    -------
    str
        Cached HTML text.
    """

    return record.cache_path.read_text(encoding=encoding)


__all__ = [
    "CachedHtmlDocument",
    "cache_html_document",
    "cache_table_document",
    "documentation_url_for_table",
    "normalize_document_url",
    "read_cached_html",
]
