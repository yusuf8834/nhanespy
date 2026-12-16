"""Tests for documentation/codebook HTML cache utilities."""

from __future__ import annotations

import io
import json
import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from email.message import Message
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from uuid import uuid4

from nhanespy.cache import (
    cached_doc_path,
    cached_xpt_path,
    ensure_cache_stage_dir,
)
from nhanespy.download import (
    NHANESDownloadError,
    cache_html_document,
    cache_table_document,
    documentation_url_for_table,
    normalize_document_url,
    read_cached_html,
)
from nhanespy.metadata import get_variable

FIXTURES = Path(__file__).parent / "fixtures" / "docs"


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
    """Small context-manager response for mocked HTML downloads."""

    def __init__(self, payload: bytes, *, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class CacheStagePathTests(unittest.TestCase):
    """Verify staged cache path helpers."""

    def test_stage_directories_are_created_for_phase_2_cache_layout(self) -> None:
        with workspace_temp_dir() as tmp:
            for stage in ("docs", "metadata", "parsed", "translated", "xpt"):
                stage_dir = ensure_cache_stage_dir(stage, tmp)

                self.assertEqual(stage_dir, Path(tmp) / stage)
                self.assertTrue(stage_dir.exists())

    def test_unknown_cache_stage_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ensure_cache_stage_dir("unknown")

    def test_doc_path_uses_docs_stage_without_changing_xpt_path_shape(self) -> None:
        with workspace_temp_dir() as tmp:
            doc_url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm"
            xpt_url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT"

            doc_path = cached_doc_path(doc_url, tmp)
            xpt_path = cached_xpt_path(xpt_url, tmp)

            self.assertEqual(doc_path.parent, Path(tmp) / "docs")
            self.assertTrue(doc_path.name.endswith("_DEMO_J.htm"))
            self.assertEqual(xpt_path.parent, Path(tmp) / "xpt")
            self.assertTrue(xpt_path.name.endswith("_DEMO_J.XPT"))


class DocumentationCacheTests(unittest.TestCase):
    """Verify documentation/codebook HTML caching without live network access."""

    def test_normalize_document_url_honors_source_base_override(self) -> None:
        url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm"

        result = normalize_document_url(url, source_base_url="https://mirror.example.org/")

        self.assertEqual(
            result,
            "https://mirror.example.org/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )

    def test_normalize_document_url_preserves_query_when_rewriting_base(
        self,
    ) -> None:
        url = (
            "https://wwwn.cdc.gov/Nchs/Nhanes/search/variablelist.aspx"
            "?Component=Demographics"
        )

        result = normalize_document_url(url, source_base_url="https://mirror.example.org/")

        self.assertEqual(
            result,
            "https://mirror.example.org/Nchs/Nhanes/search/variablelist.aspx"
            "?Component=Demographics",
        )

    def test_cache_html_document_writes_html_and_sidecar_metadata(self) -> None:
        with workspace_temp_dir() as tmp:
            payload = (FIXTURES / "DEMO_J.htm").read_bytes()
            opener = Mock(return_value=FakeResponse(payload, status=200))

            record = cache_html_document(
                "/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

            self.assertEqual(
                record.source_url,
                "https://fixture.example/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
            )
            self.assertEqual(record.status_code, 200)
            self.assertFalse(record.from_cache)
            self.assertEqual(record.cache_path.read_bytes(), payload)
            self.assertIn("Demographic Variables", read_cached_html(record))

            metadata = json.loads(record.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["source_url"], record.source_url)
            self.assertEqual(metadata["status_code"], 200)
            self.assertEqual(metadata["cache_path"], str(record.cache_path))
            self.assertIsNotNone(metadata["fetched_at"])

    def test_cache_html_document_reuses_existing_cache_and_metadata(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(return_value=FakeResponse(b"<html>cached</html>"))
            first = cache_html_document(
                "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                cache_dir=tmp,
                opener=opener,
            )
            second = cache_html_document(
                "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                cache_dir=tmp,
                opener=opener,
            )

            self.assertEqual(opener.call_count, 1)
            self.assertTrue(second.from_cache)
            self.assertEqual(second.cache_path, first.cache_path)
            self.assertEqual(second.fetched_at, first.fetched_at)
            self.assertEqual(second.status_code, 200)

    def test_cache_table_document_uses_table_doc_url(self) -> None:
        table = get_variable("RIDAGEYR").table
        with workspace_temp_dir() as tmp:
            opener = Mock(return_value=FakeResponse(b"<html>table doc</html>"))

            record = cache_table_document(
                table,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

            self.assertTrue(record.cache_path.exists())
            opener.assert_called_once_with(
                "https://fixture.example/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                60,
            )

    def test_documentation_url_can_be_derived_from_xpt_url(self) -> None:
        table = get_variable("RIDAGEYR").table
        derived = documentation_url_for_table(
            table.__class__(
                name=table.name,
                description=table.description,
                component=table.component,
                cycle=table.cycle,
                file_url=table.file_url,
            )
        )

        self.assertEqual(
            derived,
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )

    def test_cache_html_document_raises_after_retry_exhaustion(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(side_effect=URLError("offline"))

            with self.assertRaises(NHANESDownloadError):
                cache_html_document(
                    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
                    cache_dir=tmp,
                    retries=1,
                    opener=opener,
                )

            self.assertEqual(opener.call_count, 2)

    def test_cache_html_document_does_not_retry_not_found(self) -> None:
        url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BPXO_I.htm"
        error = HTTPError(url, 404, "Not Found", Message(), io.BytesIO(b""))
        opener = Mock(side_effect=error)
        with workspace_temp_dir() as tmp:
            with self.assertRaises(NHANESDownloadError) as caught:
                cache_html_document(url, cache_dir=tmp, retries=2, opener=opener)

        self.assertEqual(opener.call_count, 1)
        self.assertTrue(error.fp.closed)
        self.assertIn("HTTP 404 Not Found", str(caught.exception))
        self.assertIn("may not have published BPXO_I", str(caught.exception))

    def test_missing_listing_page_is_not_described_as_a_table(self) -> None:
        url = "https://wwwn.cdc.gov/Nchs/Nhanes/search/DataPage.aspx"
        error = HTTPError(url, 404, "Not Found", Message(), io.BytesIO(b""))
        with workspace_temp_dir() as tmp:
            with self.assertRaises(NHANESDownloadError) as caught:
                cache_html_document(
                    url, cache_dir=tmp, retries=0, opener=Mock(side_effect=error)
                )

        self.assertTrue(str(caught.exception).endswith("(HTTP 404 Not Found)"))


if __name__ == "__main__":
    unittest.main()
