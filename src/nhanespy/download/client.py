"""Download and parse NHANES XPT source files."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import urlopen

import pandas as pd

from nhanespy.cache import cached_xpt_path
from nhanespy.cache.atomic import atomic_write
from nhanespy.metadata import TableMetadata
from nhanespy.options import (
    DEFAULT_NHANES_BASE_URL,
    resolve_cache_dir,
    resolve_retries,
    resolve_retry_delay,
    resolve_source_base_url,
    resolve_timeout,
)


class NHANESDownloadError(RuntimeError):
    """Raised when an NHANES source file cannot be downloaded."""


class NHANESParseError(RuntimeError):
    """Raised when an NHANES source file cannot be parsed."""


UrlOpener = Callable[[str, float], BinaryIO]

_DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def normalize_nhanes_url(url: str, *, base_url: str | None = None) -> str:
    """Return an absolute NHANES URL.

    Parameters
    ----------
    url
        Absolute CDC URL or an NHANES path beginning with ``"/Nchs/"``.
    base_url
        Optional base URL. When omitted, package options and
        ``NHANES_TABLE_BASE`` are used if set, otherwise
        ``"https://wwwn.cdc.gov"`` is used. Explicit ``base_url`` overrides the
        package option.

    Returns
    -------
    str
        Absolute URL.

    Raises
    ------
    ValueError
        If the URL is empty or not absolute after normalization.

    Examples
    --------
    >>> normalize_nhanes_url("/Nchs/Nhanes/2017-2018/DEMO_J.XPT")
    'https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT'
    """

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("NHANES URL is required")

    base = resolve_source_base_url(base_url)
    parsed = urlparse(cleaned)
    if parsed.scheme and parsed.netloc:
        if base is None:
            return cleaned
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
        return cleaned

    if cleaned.casefold().startswith("/nchs/"):
        root = (base or "").strip()
        root = root.rstrip("/") or DEFAULT_NHANES_BASE_URL
        return f"{root}{cleaned}"

    raise ValueError(f"NHANES URL must be absolute or start with '/Nchs/': {url}")


def _open_url(url: str, timeout: float) -> BinaryIO:
    return urlopen(url, timeout=timeout)


# 4xx responses (for example 404 for a table CDC never published) will not
# change on retry, except request timeout and rate limiting.
_RETRYABLE_CLIENT_ERROR_CODES = frozenset({408, 429})


def _finish_failed_attempt(exc: BaseException) -> bool:
    """Close an HTTP error response and report whether to retry.

    Returns ``False`` for HTTP 4xx responses other than 408 and 429, and
    ``True`` for 5xx responses, timeouts, and connection errors.
    """

    if not isinstance(exc, HTTPError):
        return True
    exc.close()
    return exc.code < 400 or exc.code >= 500 or (
        exc.code in _RETRYABLE_CLIENT_ERROR_CODES
    )


def _check_complete(response: BinaryIO, received: int) -> None:
    """Raise if fewer bytes arrived than the ``Content-Length`` header promised.

    ``http.client`` does not report this itself when a body is read in chunks.
    """

    headers = getattr(response, "headers", None)
    try:
        expected = int(headers["Content-Length"])
    except (KeyError, TypeError, ValueError):
        return
    if received < expected:
        raise ConnectionError(
            f"Connection closed after {received} of {expected} bytes"
        )


_PUBLIC_DATA = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
_ZIP = "a ZIP archive"
_ZIP_FOLDER = "a folder of thousands of ZIP files"

# Public tables without an XPT file at the usual address: what CDC publishes
# instead, and where (from the links in CDC's public data listing).
_SPECIAL_DATA_FILES = {
    "PAXRAW_C": (_ZIP, f"{_PUBLIC_DATA}/2003/DataFiles/PAXRAW_C.zip"),
    "PAXRAW_D": (_ZIP, f"{_PUBLIC_DATA}/2005/DataFiles/PAXRAW_D.zip"),
    "SPXRAW_E": (_ZIP, f"{_PUBLIC_DATA}/2007/DataFiles/SPXRAW_E.zip"),
    "SPXRAW_F": (_ZIP, f"{_PUBLIC_DATA}/2009/DataFiles/SPXRAW_F.zip"),
    "SPXRAW_G": (_ZIP, f"{_PUBLIC_DATA}/2011/DataFiles/SPXRAW_G.zip"),
    "PAX80_G": (_ZIP_FOLDER, "https://ftp.cdc.gov/pub/pax_g"),
    "PAX80_H": (_ZIP_FOLDER, "https://ftp.cdc.gov/pub/pax_h"),
    "PAXLUX_G": (_ZIP_FOLDER, "https://ftp.cdc.gov/pub/paxlux_g"),
    "PAXLUX_H": (_ZIP_FOLDER, "https://ftp.cdc.gov/pub/paxlux_h"),
    "PAXMIN_G": (
        "an XPT file of 7.6 GB outside the usual data folder",
        "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_G.xpt",
    ),
    "PAXMIN_H": (
        "an XPT file of 8.7 GB outside the usual data folder",
        "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_H.xpt",
    ),
}


def _reject_unloadable_url(url: str) -> None:
    """Raise if ``url`` is a ZIP archive, an FTP folder, or a huge XPT file.

    Huge files are recognized by CDC's ``LargeDataFiles`` folder, not by table
    name, so files CDC adds there later are refused too. Tables are parsed
    into memory as a whole, which these files would exhaust.
    """

    parsed = urlparse(url)
    path = PurePosixPath(parsed.path)
    suffix = path.suffix.casefold()
    on_ftp_host = parsed.hostname == "ftp.cdc.gov"
    if suffix == ".zip":
        problem = f"{_ZIP}, not an XPT file, so NHANESPy cannot load it"
    elif on_ftp_host and suffix != ".xpt":
        problem = (
            "a folder on CDC's FTP host, not an XPT file, so NHANESPy cannot load it"
        )
    elif on_ftp_host and "/largedatafiles/" in parsed.path.casefold():
        what, _ = _SPECIAL_DATA_FILES.get(
            path.stem.upper(), ("a multi-gigabyte XPT file", url)
        )
        problem = f"{what}, too large for NHANESPy to load into memory"
    else:
        return
    raise NHANESDownloadError(
        f"{url} is {problem}. "
        "Download it from that address yourself"
    )


def _download_error_message(what: str, url: str, error: BaseException | None) -> str:
    """Describe a failed download, with the HTTP status when there is one."""

    message = f"Could not download {what} from {url}"
    if not isinstance(error, HTTPError):
        return message
    message = f"{message} (HTTP {error.code} {error.reason})"
    source = PurePosixPath(urlparse(url).path)
    special = _SPECIAL_DATA_FILES.get(source.stem.upper())
    if error.code == 404 and source.suffix.casefold() == ".xpt" and special:
        what_cdc_has, where = special
        return (
            f"{message}. CDC publishes {source.stem} as {what_cdc_has}, which "
            f"NHANESPy does not load by table name. Download it from {where}"
        )
    # Listing pages (.aspx) are not tables, so the hint would be wrong there.
    if error.code == 404 and source.suffix.casefold() in {".xpt", ".htm"}:
        message = (
            f"{message}. CDC may not have published {source.stem} for this cycle, "
            "or it may be restricted; nhanespy.manifest('limitedaccess') lists "
            "restricted tables"
        )
    return message


def download_xpt_file(
    url: str,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
    retry_delay: float | None = None,
    opener: UrlOpener = _open_url,
) -> Path:
    """Download an NHANES XPT file into the local cache.

    The cache file appears only once the download is complete, so a failed or
    interrupted download is repeated by the next call. With ``overwrite=True``
    it leaves the previous copy in place.

    Parameters
    ----------
    url
        Absolute CDC URL or NHANES path beginning with ``"/Nchs/"``.
    cache_dir
        Optional cache root.
    overwrite
        If ``True``, download even when the cache file already exists.
    timeout
        Per-attempt timeout in seconds. When omitted, package options are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used. HTTP 4xx responses other than 408 and 429
        (for example 404 for a table that was never published) are not
        retried.
    retry_delay
        Delay in seconds between attempts.
    opener
        Injectable URL opener used by tests.

    Returns
    -------
    pathlib.Path
        Path to the cached XPT file.

    Raises
    ------
    NHANESDownloadError
        If all download attempts fail, or if the URL is a ZIP archive, a
        folder on ``ftp.cdc.gov``, or a multi-gigabyte file in CDC's
        ``LargeDataFiles`` folder there (nothing is downloaded then).
    """

    normalized_url = normalize_nhanes_url(url)
    _reject_unloadable_url(normalized_url)
    resolved_cache_dir = resolve_cache_dir(cache_dir)
    resolved_timeout = resolve_timeout(timeout)
    resolved_retries = resolve_retries(retries)
    resolved_retry_delay = resolve_retry_delay(retry_delay)
    destination = cached_xpt_path(normalized_url, resolved_cache_dir)
    if destination.exists() and not overwrite:
        return destination

    attempts = max(0, resolved_retries) + 1
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with (
                opener(normalized_url, resolved_timeout) as response,
                atomic_write(destination) as file,
            ):
                shutil.copyfileobj(response, file, _DOWNLOAD_CHUNK_BYTES)
                _check_complete(response, file.tell())
            return destination
        except (OSError, HTTPError, URLError, IncompleteRead) as exc:
            last_error = exc
            if not _finish_failed_attempt(exc):
                break
            if attempt < attempts and resolved_retry_delay > 0:
                time.sleep(resolved_retry_delay)

    raise NHANESDownloadError(
        _download_error_message("NHANES XPT file", normalized_url, last_error)
    ) from last_error


# SAS XPORT files written by NCHS store some true zeros (zero survey weights,
# zero blood-pressure readings, ...) as the smallest positive IBM float, which
# every XPT reader returns as about 5.4e-79 instead of 0.
XPT_TINY_ZERO_TOLERANCE = 1e-70


def _normalize_tiny_zeroes(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace XPT near-zero float encodings with literal zero, in place."""

    for column in frame.select_dtypes(include="float").columns:
        absolute = frame[column].abs()
        mask = absolute.gt(0) & absolute.lt(XPT_TINY_ZERO_TOLERANCE)
        if mask.any():
            frame.loc[mask, column] = 0.0
    return frame


def read_xpt_file(
    path: str | Path,
    *,
    normalize_tiny_zeroes: bool = True,
) -> pd.DataFrame:
    """Read an NHANES XPT file into a pandas DataFrame.

    Parameters
    ----------
    path
        Local XPT file path.
    normalize_tiny_zeroes
        If ``True`` (default), convert the near-zero values that NHANES XPT
        files use to encode zero (about ``5.4e-79``) to literal ``0.0``. Without
        this, a filter such as ``WTMEC2YR > 0`` keeps participants whose exam
        weight is zero. Pass ``False`` to get the values exactly as pandas
        parses them.

    Returns
    -------
    pandas.DataFrame
        Parsed XPT data.

    Raises
    ------
    NHANESParseError
        If pandas cannot parse the file.
    """

    source = Path(path)
    try:
        frame = pd.read_sas(source, format="xport")
    except Exception as exc:
        raise NHANESParseError(f"Could not parse NHANES XPT file: {source}") from exc
    if normalize_tiny_zeroes:
        _normalize_tiny_zeroes(frame)
    return frame


def load_xpt_from_url(
    url: str,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
) -> pd.DataFrame:
    """Download or load an NHANES XPT file and parse it with pandas.

    Parameters
    ----------
    url
        Absolute CDC URL or NHANES path beginning with ``"/Nchs/"``.
    cache_dir
        Optional cache root.
    overwrite
        If ``True``, refresh the cached file before parsing.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used.

    Returns
    -------
    pandas.DataFrame
        Parsed XPT data.
    """

    path = download_xpt_file(
        url,
        cache_dir=resolve_cache_dir(cache_dir),
        overwrite=overwrite,
        timeout=resolve_timeout(timeout),
        retries=resolve_retries(retries),
    )
    return read_xpt_file(path)


def load_table(
    table: TableMetadata,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
) -> pd.DataFrame:
    """Download or load an NHANES table from table metadata.

    Parameters
    ----------
    table
        Table metadata containing the source XPT URL.
    cache_dir
        Optional cache root.
    overwrite
        If ``True``, refresh the cached file before parsing.
    timeout
        Per-attempt download timeout in seconds. When omitted, package options
        are used.
    retries
        Number of retry attempts after the initial attempt. When omitted,
        package options are used.

    Returns
    -------
    pandas.DataFrame
        Parsed table data.
    """

    return load_xpt_from_url(
        table.file_url,
        cache_dir=resolve_cache_dir(cache_dir),
        overwrite=overwrite,
        timeout=resolve_timeout(timeout),
        retries=resolve_retries(retries),
    )
