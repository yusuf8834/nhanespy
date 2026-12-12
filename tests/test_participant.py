"""Tests for participant-level table building."""

from __future__ import annotations

import unittest
import warnings

import pandas as pd

from nhanespy.dataset import (
    SharedColumnWarning,
    build_participant_table,
    validate_one_row_per_participant,
)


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
                "renamed_columns",
            ],
        )

    def test_tables_without_shared_columns_merge_as_before(self) -> None:
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}),
            "P_GHB": pd.DataFrame({"SEQN": [1.0], "LBXGH": [5.8]}),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", SharedColumnWarning)
            merged, diagnostics = build_participant_table(tables)

        pd.testing.assert_frame_equal(
            merged, pd.merge(tables["P_DEMO"], tables["P_GHB"], on="SEQN", how="outer")
        )
        self.assertEqual(diagnostics["renamed_columns"].tolist(), [(), ()])

    def test_shared_columns_are_kept_once_per_table(self) -> None:
        tables = {
            name: pd.DataFrame({"SEQN": [1.0, 2.0], "W": [float(i), None]})
            for i, name in enumerate(["A", "B", "C", "D"])
        }
        tables["D"]["X"] = [7, 8]

        with self.assertWarnsRegex(SharedColumnWarning, r"W \(A, B, C, D\)"):
            merged, diagnostics = build_participant_table(tables)

        self.assertEqual(
            merged.columns.tolist(), ["SEQN", "W__A", "W__B", "W__C", "W__D", "X"]
        )
        self.assertEqual(merged.loc[0, ["W__A", "W__D"]].tolist(), [0.0, 3.0])
        self.assertEqual(
            diagnostics["renamed_columns"].tolist(),
            [("W__A",), ("W__B",), ("W__C",), ("W__D",)],
        )

    def test_shared_column_new_name_must_be_free(self) -> None:
        tables = {
            "A": pd.DataFrame({"SEQN": [1.0], "W": [1.0], "W__B": [2.0]}),
            "B": pd.DataFrame({"SEQN": [1.0], "W": [3.0]}),
        }
        with self.assertRaisesRegex(ValueError, "'W' of table B .*'W__B' of table A"):
            build_participant_table(tables)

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
