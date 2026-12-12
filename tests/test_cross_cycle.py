"""Tests for safe cross-cycle participant dataset building."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.cycles import select_cycles
from nhanespy.dataset import (
    CrossCycleBuildResult,
    build_cross_cycle_participant_table,
)
from nhanespy.mapping import (
    MappingKind,
    MappingStatus,
    SourceTableMapping,
    SourceVariableMapping,
)


class CrossCycleParticipantBuilderTests(unittest.TestCase):
    """Verify repeated cross-sectional builds from fixture-backed tables."""

    def test_build_cross_cycle_participant_table_loads_and_annotates_cycles(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame(
                {"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}
            ),
            "BMX_J": pd.DataFrame({"SEQN": [1.0, 2.0], "BMXBMI": [25.0, 30.0]}),
            "DEMO_H": pd.DataFrame({"SEQN": [10.0], "RIDAGEYR": [35]}),
            "BMX_H": pd.DataFrame({"SEQN": [10.0], "BMXBMI": [27.0]}),
        }

        result = build_cross_cycle_participant_table(
            cycles=["2017-2018", "2013-2014"],
            source_families=["DEMO", "BMX"],
            table_loader=tables,
        )

        self.assertIsInstance(result, CrossCycleBuildResult)
        self.assertEqual(result.data.shape[0], 3)
        self.assertEqual(
            result.data["nhanes_cycle_label"].tolist(),
            ["2017-2018", "2017-2018", "2013-2014"],
        )
        self.assertEqual(
            sorted(result.data["nhanes_cycle_id"].unique().tolist()),
            ["2013-2014", "2017-2018"],
        )
        self.assertIn("BMXBMI", result.data.columns)
        self.assertEqual(result.sources.shape[0], 4)
        self.assertIn("source_url", result.sources.columns)
        self.assertEqual(result.mappings.shape[0], 4)
        self.assertIn("loaded", result.diagnostics["status"].tolist())
        self.assertIn("merged", result.diagnostics["status"].tolist())

    def test_prepandemic_alias_is_selectable_with_cycle_helpers(self) -> None:
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}),
            "DEMO_J": pd.DataFrame({"SEQN": [3.0], "RIDAGEYR": [30]}),
        }

        result = build_cross_cycle_participant_table(
            cycles=["2017-2020", "2017-2018"],
            source_families=["DEMO"],
            table_loader=tables,
        )

        # Canonical values are unchanged: the alias passed in is not echoed.
        self.assertEqual(
            sorted(result.data["nhanes_cycle_id"].unique()),
            ["2017-2018", "prepandemic-2017-2020"],
        )
        self.assertEqual(
            (result.data["nhanes_cycle_id"] == "2017-2020").sum(), 0
        )
        self.assertEqual(
            sorted(result.data["nhanes_cycle_label"].unique()),
            ["2017-2018", "2017-March 2020 pre-pandemic"],
        )
        for alias in ("2017-2020", "P", "prepandemic-2017-2020"):
            selected = select_cycles(result.data, alias)
            self.assertEqual(selected["SEQN"].tolist(), [1.0, 2.0])
        self.assertEqual(select_cycles(result.data, 2017)["SEQN"].tolist(), [3.0])

    def test_build_cross_cycle_participant_table_accepts_variable_mappings(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame(
                {"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50], "RIAGENDR": [1, 2]}
            )
        }
        mappings = [
            SourceVariableMapping(
                "age_years",
                2017,
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
            SourceVariableMapping(
                "gender",
                2017,
                source_family="DEMO",
                source_variable="RIAGENDR",
            ),
        ]

        result = build_cross_cycle_participant_table(
            mappings,
            table_loader=tables,
        )

        self.assertEqual(result.data.shape[0], 2)
        self.assertEqual(result.sources["table"].tolist(), ["DEMO_J"])
        self.assertEqual(
            result.mappings["record_type"].tolist(),
            ["variable", "variable"],
        )

    def test_build_cross_cycle_participant_table_records_deferred_mappings(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [40]}),
        }
        mappings = [
            SourceTableMapping("DEMO", 2017),
            SourceTableMapping(
                "DR1TOT",
                2017,
                status=MappingStatus.DEFERRED,
                kind=MappingKind.DEFERRED,
                reason="Dietary aggregation is not defined.",
            ),
        ]

        result = build_cross_cycle_participant_table(
            mappings,
            table_loader=tables,
        )

        self.assertEqual(result.data.shape[0], 1)
        self.assertEqual(result.sources["table"].tolist(), ["DEMO_J"])
        skipped = result.diagnostics.loc[
            result.diagnostics["source_table"].eq("DR1TOT_J")
        ].iloc[0]
        self.assertEqual(skipped["status"], "deferred")
        self.assertEqual(skipped["action"], "skipped")

    def test_build_cross_cycle_participant_table_records_missing_table_when_ignored(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [40]}),
        }

        result = build_cross_cycle_participant_table(
            cycles=[2017],
            source_families=["DEMO", "BMX"],
            table_loader=tables,
            errors="ignore",
        )

        self.assertEqual(result.data.shape[0], 1)
        missing = result.diagnostics.loc[
            result.diagnostics["source_table"].eq("BMX_J")
        ].iloc[0]
        self.assertEqual(missing["status"], "load_error")
        self.assertEqual(missing["action"], "skipped")

    def test_build_cross_cycle_participant_table_raises_on_missing_table_by_default(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "Could not load table BMX_J"):
            build_cross_cycle_participant_table(
                cycles=[2017],
                source_families=["BMX"],
                table_loader={},
            )

    def test_build_cross_cycle_participant_table_rejects_duplicate_keys(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0, 1.0], "RIDAGEYR": [40, 41]}),
        }

        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_cross_cycle_participant_table(
                cycles=[2017],
                source_families=["DEMO"],
                table_loader=tables,
            )

    def test_build_cross_cycle_participant_table_records_key_errors_when_ignored(
        self,
    ) -> None:
        tables = {
            "DEMO_J": pd.DataFrame({"RIDAGEYR": [40]}),
        }

        result = build_cross_cycle_participant_table(
            cycles=[2017],
            source_families=["DEMO"],
            table_loader=tables,
            errors="ignore",
        )

        self.assertTrue(result.data.empty)
        diagnostic = result.diagnostics.loc[
            result.diagnostics["source_table"].eq("DEMO_J")
            & result.diagnostics["status"].eq("key_error")
        ].iloc[0]
        self.assertFalse(diagnostic["has_key"])
        self.assertEqual(diagnostic["action"], "skipped")

    def test_build_cross_cycle_participant_table_requires_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Provide mappings"):
            build_cross_cycle_participant_table(table_loader={})

        with self.assertRaisesRegex(ValueError, "At least one cycle"):
            build_cross_cycle_participant_table(
                cycles=[],
                source_families=["DEMO"],
                table_loader={},
            )

        with self.assertRaisesRegex(ValueError, "At least one source family"):
            build_cross_cycle_participant_table(
                cycles=[2017],
                source_families=[],
                table_loader={},
            )

    def test_one_cycle_build_remains_person_level(self) -> None:
        tables = {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}),
        }

        result = build_cross_cycle_participant_table(
            cycles=[2017],
            source_families=["DEMO"],
            table_loader=tables,
        )

        self.assertEqual(result.data.shape[0], 2)
        self.assertEqual(result.data["SEQN"].tolist(), [1.0, 2.0])
        self.assertEqual(result.diagnostics["status"].tolist(), ["loaded", "merged"])


if __name__ == "__main__":
    unittest.main()
