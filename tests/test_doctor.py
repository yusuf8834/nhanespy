"""Tests for NHANESPy doctor diagnostics."""

from __future__ import annotations

import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import nhanespy
from nhanespy.diagnostics import doctor, format_doctor_report
from nhanespy.metadata import MetadataCatalog
from nhanespy.metadata.models import (
    CycleMetadata,
    IngestionStatusMetadata,
    SourceSnapshotMetadata,
    TableKeyMetadata,
    TableMetadata,
    VariableMetadata,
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


def catalog_with_failure() -> MetadataCatalog:
    """Return a test catalog with source snapshot and failed status metadata."""

    snapshot = SourceSnapshotMetadata(
        snapshot_id="test-snapshot",
        source_kind="fixture",
        source_url="tests/fixtures/docs",
        generated_at="2026-04-22T00:00:00+00:00",
    )
    cycle = CycleMetadata(
        name="2017-2018",
        start_year=2017,
        end_year=2018,
        suffix="J",
        cycle_id="2017-2018",
    )
    table = TableMetadata(
        name="TEST_J",
        description="Test table",
        component="Demographics",
        cycle=cycle,
        file_url="https://example.test/TEST_J.XPT",
        doc_url="https://example.test/TEST_J.htm",
        source_snapshot=snapshot,
        table_key=TableKeyMetadata(
            key_columns=("SEQN",),
            is_unique=True,
            seqn_is_unique=True,
            supports_person_join=True,
        ),
        ingestion_status=(
            IngestionStatusMetadata(
                table_name="TEST_J",
                stage="docs",
                status="failed",
                message="fixture failure",
                checked_at="2026-04-22T00:00:00+00:00",
                source_url="https://example.test/TEST_J.htm",
            ),
        ),
    )
    return MetadataCatalog(
        [
            VariableMetadata(
                name="SEQN",
                description="Respondent sequence number",
                table=table,
                data_type="identifier",
            )
        ]
    )


class DoctorTests(unittest.TestCase):
    """Verify structured and formatted doctor reports."""

    def test_doctor_reports_environment_cache_sources_and_metadata(self) -> None:
        with workspace_temp_dir() as tmp:
            (tmp / "docs").mkdir()
            (tmp / "metadata").mkdir()
            (tmp / "xpt").mkdir()
            (tmp / "docs" / "DEMO_J.htm").write_text("<html></html>", encoding="utf-8")
            (tmp / "docs" / "DEMO_J.htm.json").write_text("{}", encoding="utf-8")
            (tmp / "metadata" / "sample.json").write_text("{}", encoding="utf-8")
            (tmp / "xpt" / "DEMO_J.XPT").write_bytes(b"xpt")

            with patch.dict(
                "os.environ",
                {
                    "NHANESPY_CACHE_DIR": str(tmp),
                    "NHANES_TABLE_BASE": "https://fixture.example",
                },
            ):
                report = doctor(cache_dir=tmp, catalog=catalog_with_failure())

        self.assertEqual(report["package"]["name"], "nhanespy")
        self.assertEqual(report["cache"]["root"], str(tmp))
        self.assertEqual(report["cache"]["env_value"], str(tmp))
        self.assertEqual(report["sources"]["active_table_base"], "https://fixture.example")
        self.assertEqual(report["cache"]["stages"]["docs"]["file_count"], 2)
        self.assertEqual(report["cache"]["stages"]["metadata"]["file_count"], 1)
        self.assertEqual(report["cache"]["stages"]["xpt"]["file_count"], 1)
        self.assertEqual(report["metadata"]["table_count"], 1)
        self.assertEqual(report["metadata"]["variable_count"], 1)
        self.assertEqual(
            report["metadata"]["source_snapshots"][0]["snapshot_id"],
            "test-snapshot",
        )
        self.assertEqual(report["metadata"]["ingestion_failure_count"], 1)
        self.assertEqual(
            report["metadata"]["ingestion_failures"][0]["message"],
            "fixture failure",
        )

    def test_doctor_can_skip_cache_counts(self) -> None:
        with workspace_temp_dir() as tmp:
            report = doctor(cache_dir=tmp, include_cache_counts=False)

        self.assertEqual(report["cache"]["stages"], {})
        self.assertEqual(report["metadata"]["table_count"], 3)

    def test_format_doctor_report_returns_stable_summary(self) -> None:
        with workspace_temp_dir() as tmp:
            report = doctor(cache_dir=tmp, catalog=catalog_with_failure())

        summary = format_doctor_report(report)

        self.assertIn("NHANESPy Doctor", summary)
        self.assertIn("package: nhanespy", summary)
        self.assertIn("cache root:", summary)
        self.assertIn("metadata: 1 tables, 1 variables, 1 source snapshots", summary)
        self.assertIn("ingestion failures: 1", summary)

    def test_top_level_doctor_is_exported(self) -> None:
        self.assertIs(nhanespy.doctor, doctor)
        self.assertIn("doctor", nhanespy.__all__)


if __name__ == "__main__":
    unittest.main()
