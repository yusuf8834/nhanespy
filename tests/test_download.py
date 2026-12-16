"""Tests for NHANES XPT download, cache, and parse utilities."""

from __future__ import annotations

import io
import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from uuid import uuid4

import pandas as pd

from nhanespy.cache import cached_xpt_path, ensure_cache_dir
from nhanespy.download import (
    NHANESDownloadError,
    NHANESParseError,
    download_xpt_file,
    load_table,
    load_xpt_from_url,
    normalize_nhanes_url,
    read_xpt_file,
)
from nhanespy.metadata import get_variable


@contextmanager
def workspace_temp_dir() -> Iterator[str]:
    """Yield a temporary directory inside the writable repo workspace."""

    root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield str(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


class FakeResponse:
    """Small context-manager response for mocked downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class DownloadCacheTests(unittest.TestCase):
    """Verify cache paths and XPT download behavior."""

    def test_normalize_absolute_url_returns_same_value(self) -> None:
        url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"

        self.assertEqual(normalize_nhanes_url(url), url)

    def test_normalize_nhanes_path_adds_default_base(self) -> None:
        url = normalize_nhanes_url("/Nchs/Nhanes/2017-2018/DEMO_J.XPT")

        self.assertEqual(
            url,
            "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT",
        )

    def test_normalize_nhanes_path_supports_custom_base(self) -> None:
        url = normalize_nhanes_url(
            "/Nchs/Nhanes/2017-2018/DEMO_J.XPT",
            base_url="https://mirror.example.org/",
        )

        self.assertEqual(
            url,
            "https://mirror.example.org/Nchs/Nhanes/2017-2018/DEMO_J.XPT",
        )

    def test_normalize_rejects_invalid_url(self) -> None:
        with self.assertRaises(ValueError):
            normalize_nhanes_url("DEMO_J.XPT")

    def test_cached_xpt_path_is_deterministic_and_predictable(self) -> None:
        with workspace_temp_dir() as tmp:
            url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"
            first = cached_xpt_path(url, tmp)
            second = cached_xpt_path(url, tmp)

            self.assertEqual(first, second)
            self.assertEqual(first.parent, Path(tmp) / "xpt")
            self.assertTrue(first.name.endswith("_DEMO_J.XPT"))

    def test_ensure_cache_dir_creates_directory(self) -> None:
        with workspace_temp_dir() as tmp:
            cache_dir = Path(tmp) / "cache"

            self.assertEqual(ensure_cache_dir(cache_dir), cache_dir)
            self.assertTrue(cache_dir.exists())

    def test_download_uses_cache_when_present(self) -> None:
        with workspace_temp_dir() as tmp:
            url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"
            cached = cached_xpt_path(url, tmp)
            cached.write_bytes(b"cached")
            opener = Mock()

            result = download_xpt_file(url, cache_dir=tmp, opener=opener)

            self.assertEqual(result, cached)
            self.assertEqual(result.read_bytes(), b"cached")
            opener.assert_not_called()

    def test_download_cache_miss_writes_payload(self) -> None:
        with workspace_temp_dir() as tmp:
            url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"
            opener = Mock(return_value=FakeResponse(b"xpt bytes"))

            result = download_xpt_file(url, cache_dir=tmp, opener=opener)

            self.assertEqual(result.read_bytes(), b"xpt bytes")
            opener.assert_called_once_with(url, 60)

    def test_download_retries_transient_error(self) -> None:
        with workspace_temp_dir() as tmp:
            url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"
            opener = Mock(
                side_effect=[
                    URLError("temporary failure"),
                    FakeResponse(b"after retry"),
                ]
            )

            result = download_xpt_file(url, cache_dir=tmp, opener=opener, retries=1)

            self.assertEqual(result.read_bytes(), b"after retry")
            self.assertEqual(opener.call_count, 2)

    def test_download_raises_after_retry_exhaustion(self) -> None:
        with workspace_temp_dir() as tmp:
            url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"
            opener = Mock(side_effect=URLError("offline"))

            with self.assertRaises(NHANESDownloadError):
                download_xpt_file(url, cache_dir=tmp, opener=opener, retries=1)


def _http_error(url: str, code: int) -> HTTPError:
    return HTTPError(url, code, "status", Message(), io.BytesIO(b"body"))


class DownloadHttpErrorRetryTests(unittest.TestCase):
    """HTTP 4xx responses are final; 5xx and connection errors are retried."""

    URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BPXO_I.XPT"

    def test_download_does_not_retry_not_found_and_closes_response(self) -> None:
        error = _http_error(self.URL, 404)
        opener = Mock(side_effect=error)
        with workspace_temp_dir() as tmp:
            with self.assertRaises(NHANESDownloadError) as caught:
                download_xpt_file(
                    self.URL, cache_dir=tmp, opener=opener, retries=2, retry_delay=0
                )

        self.assertEqual(opener.call_count, 1)
        self.assertIs(caught.exception.__cause__, error)
        self.assertTrue(error.fp.closed)

    def test_not_found_message_says_table_may_not_be_public(self) -> None:
        opener = Mock(side_effect=_http_error(self.URL, 404))
        with workspace_temp_dir() as tmp:
            with self.assertRaises(NHANESDownloadError) as caught:
                download_xpt_file(self.URL, cache_dir=tmp, opener=opener)

        message = str(caught.exception)
        self.assertIn(f"Could not download NHANES XPT file from {self.URL}", message)
        self.assertIn("HTTP 404", message)
        self.assertIn("may not have published BPXO_I", message)
        self.assertIn("restricted", message)

    def test_other_failures_do_not_suggest_unpublished_table(self) -> None:
        for error, expected in (
            (_http_error(self.URL, 503), f"{self.URL} (HTTP 503 status)"),
            (URLError("offline"), self.URL),
        ):
            with self.subTest(error=error), workspace_temp_dir() as tmp:
                with self.assertRaises(NHANESDownloadError) as caught:
                    download_xpt_file(
                        self.URL,
                        cache_dir=tmp,
                        opener=Mock(side_effect=error),
                        retries=0,
                    )

                self.assertTrue(str(caught.exception).endswith(expected))

    def test_download_retries_server_errors_and_timeouts(self) -> None:
        errors = [_http_error(self.URL, 503), _http_error(self.URL, 429)]
        opener = Mock(side_effect=[*errors, FakeResponse(b"after retry")])
        with workspace_temp_dir() as tmp:
            result = download_xpt_file(
                self.URL, cache_dir=tmp, opener=opener, retries=2, retry_delay=0
            )

            self.assertEqual(result.read_bytes(), b"after retry")
        self.assertEqual(opener.call_count, 3)
        self.assertTrue(all(error.fp.closed for error in errors))


class XptParseTests(unittest.TestCase):
    """Verify pandas parsing entry points."""

    def test_read_xpt_file_uses_pandas_read_sas(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})
        with workspace_temp_dir() as tmp:
            source = Path(tmp) / "DEMO_J.XPT"
            source.write_bytes(b"not real xpt")

            with patch(
                "nhanespy.download.client.pd.read_sas",
                return_value=frame,
            ) as read:
                result = read_xpt_file(source)

            self.assertTrue(result.equals(frame))
            read.assert_called_once_with(source, format="xport")

    def test_read_xpt_file_normalizes_tiny_zeroes_by_default(self) -> None:
        tiny = 5.397605346934028e-79
        frame = pd.DataFrame(
            {
                "SEQN": [1.0, 2.0, 3.0],
                "WTMEC2YR": [tiny, 12345.6, float("nan")],
                "BPXSY1": [-tiny, 120.0, 0.5],
                "TEXT": [b"a", b"b", b"c"],
            }
        )
        with workspace_temp_dir() as tmp:
            source = Path(tmp) / "DEMO_J.XPT"
            source.write_bytes(b"not real xpt")

            with patch(
                "nhanespy.download.client.pd.read_sas",
                side_effect=lambda *args, **kwargs: frame.copy(),
            ):
                result = read_xpt_file(source)
                raw = read_xpt_file(source, normalize_tiny_zeroes=False)

        self.assertEqual(result["WTMEC2YR"].iloc[0], 0.0)
        self.assertEqual(int((result["WTMEC2YR"] > 0).sum()), 1)
        self.assertTrue(pd.isna(result["WTMEC2YR"].iloc[2]))
        self.assertEqual(result["BPXSY1"].tolist(), [0.0, 120.0, 0.5])
        self.assertEqual(result["TEXT"].tolist(), [b"a", b"b", b"c"])
        self.assertEqual(raw["WTMEC2YR"].iloc[0], tiny)

    def test_read_xpt_file_wraps_parse_errors(self) -> None:
        with workspace_temp_dir() as tmp:
            source = Path(tmp) / "BROKEN.XPT"
            source.write_bytes(b"not real xpt")

            with patch(
                "nhanespy.download.client.pd.read_sas",
                side_effect=ValueError("bad xpt"),
            ):
                with self.assertRaises(NHANESParseError):
                    read_xpt_file(source)

    def test_load_xpt_from_url_downloads_then_reads(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0]})
        url = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT"

        with (
            patch(
                "nhanespy.download.client.download_xpt_file",
                return_value=Path("cached.xpt"),
            ) as download,
            patch("nhanespy.download.client.read_xpt_file", return_value=frame) as read,
        ):
            result = load_xpt_from_url(url, cache_dir="cache")

        self.assertTrue(result.equals(frame))
        download.assert_called_once_with(
            url,
            cache_dir="cache",
            overwrite=False,
            timeout=60,
            retries=2,
        )
        read.assert_called_once_with(Path("cached.xpt"))

    def test_load_table_uses_table_file_url(self) -> None:
        table = get_variable("RIDAGEYR").table
        frame = pd.DataFrame({"SEQN": [1.0]})

        with patch(
            "nhanespy.download.client.load_xpt_from_url",
            return_value=frame,
        ) as load:
            result = load_table(table, cache_dir="cache")

        self.assertTrue(result.equals(frame))
        load.assert_called_once_with(
            table.file_url,
            cache_dir="cache",
            overwrite=False,
            timeout=60,
            retries=2,
        )


if __name__ == "__main__":
    unittest.main()
