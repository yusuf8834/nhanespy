"""Tests for reusable source provenance helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.download import PublicTable, PublicVariable
from nhanespy.provenance import (
    audit_participant_table,
    source_table_record,
    source_variable_record,
)


class ParticipantTableAuditTests(unittest.TestCase):
    def test_audit_identifies_unique_seqn_key(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]})

        audit = audit_participant_table(frame)

        self.assertEqual(audit["row_count"], 2)
        self.assertEqual(audit["column_count"], 2)
        self.assertTrue(audit["has_key"])
        self.assertEqual(audit["duplicate_key_count"], 0)
        self.assertEqual(audit["likely_key_behavior"], "unique_seqn")

    def test_audit_identifies_duplicate_seqn_rows(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0, 1.0], "BMXBMI": [25.0, 26.0]})

        audit = audit_participant_table(frame)

        self.assertEqual(audit["duplicate_key_count"], 2)
        self.assertEqual(audit["likely_key_behavior"], "duplicate_seqn_rows")

    def test_audit_identifies_missing_seqn_column(self) -> None:
        frame = pd.DataFrame({"RIDAGEYR": [40]})

        audit = audit_participant_table(frame)

        self.assertFalse(audit["has_key"])
        self.assertIsNone(audit["duplicate_key_count"])
        self.assertEqual(audit["likely_key_behavior"], "missing_key")


class SourceRecordTests(unittest.TestCase):
    def test_source_table_record_combines_metadata_and_audit(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0], "LBXGH": [5.7]})
        public_table = PublicTable(
            table="P_GHB",
            description="Glycohemoglobin",
            component="Laboratory",
            years="2017-March 2020",
            data_url="https://example.test/P_GHB.XPT",
            doc_url="https://example.test/P_GHB.htm",
        )

        record = source_table_record("P_GHB", frame, public_table=public_table)

        self.assertEqual(record["table"], "P_GHB")
        self.assertEqual(record["component"], "Laboratory")
        self.assertEqual(record["row_count"], 1)
        self.assertEqual(record["source_url"], "https://example.test/P_GHB.XPT")

    def test_source_variable_record_combines_variable_and_table_metadata(self) -> None:
        variable = PublicVariable(
            name="LBXGH",
            description="Glycohemoglobin (%)",
            table="P_GHB",
            begin_year=2017,
            end_year=2020,
        )
        table = PublicTable(
            table="P_GHB",
            description="Glycohemoglobin",
            component="Laboratory",
        )

        record = source_variable_record(variable, table_metadata={"P_GHB": table})

        self.assertEqual(record["variable"], "LBXGH")
        self.assertEqual(record["component"], "Laboratory")
        self.assertEqual(record["table_description"], "Glycohemoglobin")


if __name__ == "__main__":
    unittest.main()
