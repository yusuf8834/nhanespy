"""Tests for participant-level table building."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.dataset import build_participant_table, validate_one_row_per_participant


class ParticipantTableTests(unittest.TestCase):
    def test_build_participant_table_records_merge_diagnostics(self) -> None:
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}),
            "P_GHB": pd.DataFrame({"SEQN": [1.0], "LBXGH": [5.8]}),
        }

        merged, diagnostics = build_participant_table(tables)

        self.assertEqual(merged.shape, (2, 3))
        self.assertEqual(diagnostics["table"].tolist(), ["P_DEMO", "P_GHB"])
        self.assertEqual(diagnostics["output_rows"].tolist(), [2, 2])
        self.assertEqual(
            diagnostics.columns.tolist(),
            [
                "step",
                "table",
                "join",
                "left_rows",
                "right_rows",
                "output_rows",
                "left_columns",
                "right_columns",
                "output_columns",
                "duplicate_key_count",
                "missing_key_count",
            ],
        )

    def test_build_participant_table_requires_at_least_one_table(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one table"):
            build_participant_table({})

    def test_validate_one_row_per_participant_rejects_missing_key(self) -> None:
        frame = pd.DataFrame({"RIDAGEYR": [40]})

        with self.assertRaisesRegex(ValueError, "missing participant key"):
            validate_one_row_per_participant(frame, table="P_TEST")

    def test_validate_one_row_per_participant_rejects_duplicates(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0, 1.0]})

        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_one_row_per_participant(frame, table="P_TEST")


if __name__ == "__main__":
    unittest.main()
