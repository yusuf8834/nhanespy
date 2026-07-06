"""Tests for experimental cycle-readiness exploration helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.dataset import RecipeBuildResult
from nhanespy.explore import (
    cycle_comparison_summary,
    mapping_gap_summary,
    recipe_readiness_summary,
)
from nhanespy.mapping import (
    MappingKind,
    MappingStatus,
    SourceTableMapping,
    SourceVariableMapping,
    mapping_records_to_dataframe,
)


def _mapping_records() -> tuple[SourceVariableMapping | SourceTableMapping, ...]:
    return (
        SourceTableMapping("DEMO", "2017-2018"),
        SourceVariableMapping(
            "age_years",
            "2017-2018",
            source_family="DEMO",
            source_variable="RIDAGEYR",
        ),
        SourceVariableMapping(
            "gender",
            "2017-2018",
            source_family="DEMO",
            source_variable="RIAGENDR",
            fallback_variables=("RIAGENDR_ALIAS",),
            status=MappingStatus.AVAILABLE_VIA_FALLBACK,
            kind=MappingKind.FALLBACK,
            caveats=("Fallback needs label parity review.",),
        ),
        SourceVariableMapping(
            "body_mass_index",
            "2017-2018",
            source_family="BMX",
            status=MappingStatus.VARIABLE_UNAVAILABLE,
            kind=MappingKind.UNAVAILABLE,
            reason="Fixture omits BMXBMI.",
        ),
        SourceVariableMapping(
            "age_years",
            "2013-2014",
            source_family="DEMO",
            source_variable="RIDAGEYR",
        ),
    )


class MappingGapSummaryTests(unittest.TestCase):
    """Verify mapping gap summaries from records and DataFrames."""

    def test_mapping_gap_summary_counts_statuses_by_cycle(self) -> None:
        summary = mapping_gap_summary(_mapping_records(), by="cycle_id")

        cycle_2017 = summary[summary["cycle_id"].eq("2017-2018")]

        self.assertEqual(set(cycle_2017["status"]), {
            "available",
            "available_via_fallback",
            "variable_unavailable",
        })
        first = cycle_2017.iloc[0]
        self.assertEqual(first["available_count"], 3)
        self.assertEqual(first["missing_count"], 1)
        self.assertEqual(first["fallback_count"], 1)
        self.assertEqual(first["readiness_status"], "blocked")

    def test_mapping_gap_summary_accepts_mapping_dataframe(self) -> None:
        frame = mapping_records_to_dataframe(_mapping_records())

        summary = mapping_gap_summary(frame, by=("cycle_id", "source_family"))

        demo_rows = summary[
            summary["cycle_id"].eq("2017-2018")
            & summary["source_family"].eq("DEMO")
        ]
        self.assertEqual(demo_rows["readiness_status"].unique().tolist(), ["review"])

    def test_mapping_gap_summary_handles_empty_mapping_frame(self) -> None:
        frame = mapping_records_to_dataframe([])

        summary = mapping_gap_summary(frame)

        self.assertTrue(summary.empty)
        self.assertIn("readiness_status", summary.columns)

    def test_mapping_gap_summary_requires_status_column(self) -> None:
        with self.assertRaisesRegex(KeyError, "status"):
            mapping_gap_summary(pd.DataFrame({"cycle_id": ["2017-2018"]}))


class CycleComparisonSummaryTests(unittest.TestCase):
    """Verify cycle-level comparison summaries."""

    def test_cycle_comparison_summary_reports_data_coverage(self) -> None:
        frame = pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2017-2018", "2021-2023"],
                "nhanes_cycle_label": ["2017-2018", "2017-2018", "2021-2023"],
                "RIDAGEYR": [30, 40, None],
                "BMXBMI": [25.0, None, None],
            }
        )

        summary = cycle_comparison_summary(frame)

        self.assertEqual(summary["cycle_id"].tolist(), ["2017-2018", "2021-2023"])
        self.assertEqual(summary["row_count"].tolist(), [2, 1])
        self.assertEqual(summary["variable_count"].tolist(), [2, 2])
        self.assertEqual(summary["available_variable_count"].tolist(), [2, 0])
        self.assertEqual(summary["missing_variable_count"].tolist(), [0, 2])
        self.assertEqual(summary["readiness_status"].tolist(), ["ready", "review"])

    def test_cycle_comparison_summary_reports_mapping_readiness(self) -> None:
        frame = mapping_records_to_dataframe(_mapping_records())

        summary = cycle_comparison_summary(frame)

        self.assertEqual(summary["cycle_id"].tolist(), ["2017-2018", "2013-2014"])
        self.assertEqual(summary["variable_count"].tolist(), [3, 1])
        self.assertEqual(summary["available_variable_count"].tolist(), [2, 1])
        self.assertEqual(summary["missing_variable_count"].tolist(), [1, 0])
        self.assertEqual(summary["readiness_status"].tolist(), ["blocked", "ready"])

    def test_cycle_comparison_summary_raises_for_missing_cycle_column(self) -> None:
        with self.assertRaisesRegex(KeyError, "nhanes_cycle_id"):
            cycle_comparison_summary(pd.DataFrame({"SEQN": [1]}))

    def test_cycle_comparison_summary_accepts_recipe_build_result(self) -> None:
        result = RecipeBuildResult(
            data=pd.DataFrame(
                {
                    "nhanes_cycle_id": ["2017-2018", "2017-2018"],
                    "RIDAGEYR": [30, 40],
                }
            ),
            diagnostics=pd.DataFrame(
                {
                    "cycle_id": ["2017-2018", "2017-2018"],
                    "status": ["loaded", "load_error"],
                }
            ),
            sources=pd.DataFrame(),
            mappings=pd.DataFrame(),
            derived=pd.DataFrame(),
            recipe=pd.DataFrame(),
            fingerprint="fixture",
            manifest={},
        )

        summary = cycle_comparison_summary(result)

        self.assertEqual(summary.loc[0, "row_count"], 2)
        self.assertEqual(summary.loc[0, "diagnostic_count"], 2)
        self.assertEqual(summary.loc[0, "readiness_status"], "blocked")


class RecipeReadinessSummaryTests(unittest.TestCase):
    """Verify recipe/readiness status summaries."""

    def test_recipe_readiness_summary_counts_result_sections(self) -> None:
        mappings = mapping_records_to_dataframe(_mapping_records())
        result = RecipeBuildResult(
            data=pd.DataFrame({"nhanes_cycle_id": ["2017-2018"], "SEQN": [1]}),
            diagnostics=pd.DataFrame(
                {
                    "cycle_id": ["2017-2018"],
                    "status": ["key_error"],
                }
            ),
            sources=pd.DataFrame(),
            mappings=mappings,
            derived=pd.DataFrame(),
            recipe=pd.DataFrame(
                {
                    "section": ["cycle", "variable_mapping"],
                    "status": ["included", "variable_unavailable"],
                }
            ),
            fingerprint="fixture",
            manifest={},
        )

        summary = recipe_readiness_summary(result)

        blocking = summary[summary["blocking"]]
        self.assertIn("key_error", blocking["status"].tolist())
        self.assertIn("variable_unavailable", blocking["status"].tolist())
        self.assertIn("mapping", summary["section"].tolist())

    def test_recipe_readiness_summary_accepts_inspection_dataframe(self) -> None:
        inspection = pd.DataFrame(
            {
                "section": ["cycle", "source_mapping"],
                "status": ["included", "deferred"],
            }
        )

        summary = recipe_readiness_summary(inspection)

        self.assertEqual(summary["status"].tolist(), ["included", "deferred"])
        self.assertEqual(summary["blocking"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
