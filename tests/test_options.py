"""Tests for package-level NHANESPy options."""

from __future__ import annotations

import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

from nhanespy.cache import default_cache_dir
from nhanespy.download import (
    cache_html_document,
    download_xpt_file,
    normalize_nhanes_url,
    table_file_url,
)
from nhanespy.options import (
    DEFAULT_TIMEOUT,
    NHANESPyOptions,
    get_options,
    options_context,
    reset_options,
    set_options,
)


@contextmanager
def workspace_temp_dir() -> Iterator[Path]:
    """Yield a temporary directory inside the writable repo workspace."""

    root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


class FakeResponse:
    """Small context-manager response for mocked downloads."""

    def __init__(self, payload: bytes, *, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class PackageOptionsTests(unittest.TestCase):
    """Verify the Pythonic counterpart to R nhanesA options."""

    def tearDown(self) -> None:
        reset_options()

    def test_get_options_returns_default_snapshot(self) -> None:
        options = get_options()

        self.assertIsInstance(options, NHANESPyOptions)
        self.assertEqual(options.timeout, DEFAULT_TIMEOUT)
        self.assertEqual(options.retries, 2)
        self.assertIsNone(options.cache_dir)

    def test_set_options_returns_previous_snapshot(self) -> None:
        previous = set_options(timeout=12, retries=4, log_access=True)

        self.assertEqual(previous.timeout, DEFAULT_TIMEOUT)
        self.assertEqual(get_options().timeout, 12)
        self.assertEqual(get_options().retries, 4)
        self.assertTrue(get_options().log_access)

    def test_options_context_restores_previous_values(self) -> None:
        set_options(timeout=15)

        with options_context(timeout=3, retries=0) as active:
            self.assertEqual(active.timeout, 3)
            self.assertEqual(get_options().retries, 0)

        self.assertEqual(get_options().timeout, 15)
        self.assertEqual(get_options().retries, 2)

    def test_default_cache_dir_uses_configured_cache_root(self) -> None:
        with workspace_temp_dir() as tmp:
            set_options(cache_dir=tmp)

            self.assertEqual(default_cache_dir(), tmp)

    def test_normalize_url_uses_configured_source_base(self) -> None:
        set_options(source_base_url="https://mirror.example.org/")

        self.assertEqual(
            normalize_nhanes_url("/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT"),
            "https://mirror.example.org/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
        )

    def test_explicit_source_base_overrides_configured_source_base(self) -> None:
        set_options(source_base_url="https://mirror.example.org")

        self.assertEqual(
            table_file_url("DEMO_J", base_url="https://explicit.example.org"),
            "https://explicit.example.org/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
        )

    def test_download_xpt_uses_configured_network_and_cache_options(self) -> None:
        with workspace_temp_dir() as tmp:
            set_options(cache_dir=tmp, source_base_url="https://mirror.example.org")
            set_options(timeout=7, retries=0)
            opener = Mock(return_value=FakeResponse(b"xpt bytes"))

            path = download_xpt_file(
                "/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
                opener=opener,
            )

            self.assertEqual(path.parent, tmp / "xpt")
            opener.assert_called_once_with(
                "https://mirror.example.org/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
                7,
            )

    def test_explicit_download_arguments_override_package_options(self) -> None:
        with (
            workspace_temp_dir() as configured_tmp,
            workspace_temp_dir() as explicit_tmp,
        ):
            set_options(cache_dir=configured_tmp, timeout=7, retries=0)
            opener = Mock(return_value=FakeResponse(b"xpt bytes"))

            path = download_xpt_file(
                "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
                cache_dir=explicit_tmp,
                timeout=11,
                opener=opener,
            )

            self.assertEqual(path.parent, explicit_tmp / "xpt")
            opener.assert_called_once_with(
                "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
                11,
            )

    def test_cache_html_document_uses_configured_options(self) -> None:
        with workspace_temp_dir() as tmp:
            set_options(cache_dir=tmp, source_base_url="https://mirror.example.org")
            set_options(timeout=8, retries=0)
            opener = Mock(return_value=FakeResponse(b"<html></html>"))

            record = cache_html_document(
                "/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                opener=opener,
            )

            self.assertEqual(record.cache_path.parent, tmp / "docs")
            opener.assert_called_once_with(
                "https://mirror.example.org/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                8,
            )


if __name__ == "__main__":
    unittest.main()
