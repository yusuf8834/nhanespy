"""Tests for safe cross-cycle participant dataset building."""

from __future__ import annotations

import unittest
import warnings
from unittest import mock

import pandas as pd

import nhanespy.dataset.cross_cycle as cross_cycle
from nhanespy.cycles import select_cycles
from nhanespy.dataset import (
    CrossCycleBuildResult,
    SharedColumnWarning,
    UnpublishedTableWarning,
    build_cross_cycle_participant_table,
)
from nhanespy.download import NHANESDownloadError, PublicTable
from nhanespy.mapping import (
    MappingKind,
    MappingStatus,
    SourceTableMapping,
    SourceVariableMapping,
)


class CrossCycleParticipantBuilderTests(unittest.TestCase):
    """Verify repeated cross-sectional builds from fixture-backed tables."""

    def test_build_rejects_source_table_of_another_cycle(self) -> None:
        loader = mock.Mock()
        for record in (
            SourceTableMapping("DEMO", 2017, source_table="P_DEMO"),
            SourceVariableMapping(
                "age", 2017, source_table="P_DEMO", source_variable="RIDAGEYR"
            ),
        ):
            for errors in ("raise", "ignore"):
                with (
                    self.subTest(record=record, errors=errors),
                    self.assertRaisesRegex(ValueError, "maps P_DEMO to 2017-2018"),
                ):
                    build_cross_cycle_participant_table(
                        mappings=[record], table_loader=loader, errors=errors
                    )
        loader.assert_not_called()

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


class SourceColumnProvenanceTests(unittest.TestCase):
    """sources records which data columns each table contributed."""

    def test_sources_list_contributed_columns_and_merge_renames(self) -> None:
        # RHD018 is in both P_MCQ and P_RHQ, so the merge suffixes it.
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 9]}),
            "P_MCQ": pd.DataFrame(
                {"SEQN": [1.0, 2.0], "MCQ300C": [1, 9], "RHD018": [None, 120]}
            ),
            "P_RHQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [150]}),
        }

        with self.assertWarns(SharedColumnWarning):
            result = build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["DEMO", "MCQ", "RHQ"],
                table_loader=tables,
            )

        sources = result.sources.set_index("table")
        self.assertEqual(sources.loc["P_DEMO", "columns"], ("RIDAGEYR",))
        self.assertEqual(sources.loc["P_MCQ", "columns"], ("MCQ300C", "RHD018__MCQ"))
        self.assertEqual(sources.loc["P_RHQ", "columns"], ("RHD018__RHQ",))
        self.assertEqual(sources.loc["P_DEMO", "source_columns"], ("RIDAGEYR",))
        self.assertEqual(
            sources.loc["P_MCQ", "source_columns"], ("MCQ300C", "RHD018")
        )
        self.assertEqual(sources.loc["P_RHQ", "source_columns"], ("RHD018",))
        contributed = {
            column for columns in result.sources["columns"] for column in columns
        }
        cycle_columns = {
            "SEQN",
            "nhanes_cycle_id",
            "nhanes_cycle_label",
            "nhanes_cycle_start_year",
            "nhanes_cycle_end_year",
        }
        self.assertEqual(contributed | cycle_columns, set(result.data.columns))


    def test_untraceable_columns_are_left_out_with_a_warning(self) -> None:
        # The builder renames shared columns itself, so simulate a merge
        # that produced other names.
        def merge_with_other_suffixes(tables, *, key, join, renames):
            items = list(tables.items())
            merged = items[0][1].copy()
            for _, frame in items[1:]:
                merged = merged.merge(
                    frame, on=key, how=join, suffixes=("_left", "_right")
                )
            return merged, pd.DataFrame(
                columns=[
                    "table", "join", "right_rows", "right_columns",
                    "duplicate_key_count", "missing_key_count",
                    "output_rows", "output_columns",
                ]
            )

        tables = {
            "P_MCQ": pd.DataFrame(
                {"SEQN": [1.0], "MCQ300C": [9.0], "RHD018": [9999.0]}
            ),
            "P_RHQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [7777.0]}),
        }
        with mock.patch.object(
            cross_cycle, "_merge_participant_tables", merge_with_other_suffixes
        ), self.assertWarns(cross_cycle.ColumnProvenanceWarning) as caught:
            result = build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["MCQ", "RHQ"],
                table_loader=tables,
            )

        message = str(caught.warning)
        self.assertIn("RHD018_left, RHD018_right", message)
        self.assertIn("2017-March 2020 pre-pandemic", message)
        sources = result.sources.set_index("table")
        self.assertEqual(sources.loc["P_MCQ", "columns"], ("MCQ300C",))
        self.assertEqual(sources.loc["P_RHQ", "columns"], ())

    def test_traceable_builds_do_not_warn(self) -> None:
        tables = {
            "P_MCQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [9999.0]}),
            "P_RHQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [7777.0]}),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SharedColumnWarning)
            warnings.simplefilter("error", cross_cycle.ColumnProvenanceWarning)
            build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["MCQ", "RHQ"],
                table_loader=tables,
            )


class SharedColumnTests(unittest.TestCase):
    """A variable found in two tables of one cycle is kept once per table."""

    def test_shared_variable_is_named_by_family_in_every_cycle(self) -> None:
        # RHD018 is shared in 2017-2018 only; RHQ_I has it alone, but its
        # copy gets the same RHD018__RHQ name so the cycles line up.
        tables = {
            "MCQ_I": pd.DataFrame({"SEQN": [1.0], "MCQ300C": [1.0]}),
            "RHQ_I": pd.DataFrame({"SEQN": [1.0], "RHD018": [140.0]}),
            "MCQ_J": pd.DataFrame(
                {"SEQN": [5.0, 6.0], "MCQ300C": [2.0, 1.0], "RHD018": [130.0, None]}
            ),
            "RHQ_J": pd.DataFrame({"SEQN": [6.0], "RHD018": [150.0]}),
        }

        with self.assertWarns(SharedColumnWarning) as caught:
            result = build_cross_cycle_participant_table(
                cycles=["2015-2016", "2017-2018"],
                source_families=["MCQ", "RHQ"],
                table_loader=tables,
            )

        self.assertIn("RHD018 (MCQ, RHQ)", str(caught.warning))
        self.assertEqual(
            sorted(column for column in result.data.columns if "RHD" in column),
            ["RHD018__MCQ", "RHD018__RHQ"],
        )
        values = result.data.set_index("SEQN")
        self.assertEqual(values.loc[1.0, "RHD018__RHQ"], 140.0)
        self.assertEqual(values.loc[5.0, "RHD018__MCQ"], 130.0)
        self.assertEqual(values.loc[6.0, "RHD018__RHQ"], 150.0)
        self.assertTrue(pd.isna(values.loc[6.0, "RHD018__MCQ"]))
        sources = result.sources.set_index("table")
        self.assertEqual(sources.loc["RHQ_I", "columns"], ("RHD018__RHQ",))
        self.assertEqual(sources.loc["RHQ_I", "source_columns"], ("RHD018",))
        self.assertEqual(
            sources.loc["MCQ_J", "columns"], ("MCQ300C", "RHD018__MCQ")
        )
        self.assertEqual(sources.loc["MCQ_J", "source_columns"], ("MCQ300C", "RHD018"))
        merge_rows = result.diagnostics.query("stage == 'merge'").set_index(
            "source_table"
        )
        self.assertEqual(
            merge_rows.loc["MCQ_J", "message"],
            "Renamed column(s) shared with another table of this cycle: "
            "RHD018 -> RHD018__MCQ",
        )
        self.assertTrue(pd.isna(merge_rows.loc["MCQ_I", "message"]))

    def test_shared_variable_in_many_tables_does_not_fail(self) -> None:
        # pandas suffixes failed with four copies; a literal A_x column next
        # to another table's A also made pandas raise MergeError.
        tables = {
            f"P_{family}": pd.DataFrame({"SEQN": [1.0], "WTSAPRP": [float(i)]})
            for i, family in enumerate(["UAS", "UHG", "UM", "UNI"])
        }
        tables["P_UAS"]["WTSAPRP_x"] = 9.0

        with self.assertWarns(SharedColumnWarning):
            result = build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["UAS", "UHG", "UM", "UNI"],
                table_loader=tables,
                errors="ignore",
            )

        row = result.data.iloc[0]
        self.assertEqual(
            [row[f"WTSAPRP__{f}"] for f in ["UAS", "UHG", "UM", "UNI"]],
            [0.0, 1.0, 2.0, 3.0],
        )
        self.assertEqual(row["WTSAPRP_x"], 9.0)

    def test_builds_without_shared_variables_are_unchanged(self) -> None:
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 9]}),
            "P_GHB": pd.DataFrame({"SEQN": [1.0], "LBXGH": [5.5]}),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", SharedColumnWarning)
            result = build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["DEMO", "GHB"],
                table_loader=tables,
            )

        expected = pd.merge(
            tables["P_DEMO"], tables["P_GHB"], on="SEQN", how="outer"
        )
        pd.testing.assert_frame_equal(
            result.data[["SEQN", "RIDAGEYR", "LBXGH"]], expected
        )
        self.assertTrue(result.diagnostics["message"].isna().all())

    def test_two_tables_of_one_family_are_labelled_by_table(self) -> None:
        # Variable mappings may point one family at two tables of a cycle.
        mappings = [
            SourceVariableMapping(
                "menarche_month_mcq", "2017-2020", source_table="P_MCQ",
                source_family="RH", source_variable="RHD018",
            ),
            SourceVariableMapping(
                "menarche_month_rhq", "2017-2020", source_table="P_RHQ",
                source_family="RH", source_variable="RHD018",
            ),
        ]
        tables = {
            "P_MCQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [1.0]}),
            "P_RHQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [2.0]}),
        }
        with self.assertWarns(SharedColumnWarning):
            result = build_cross_cycle_participant_table(
                mappings, table_loader=tables
            )

        self.assertIn("RHD018__P_MCQ", result.data.columns)
        self.assertIn("RHD018__P_RHQ", result.data.columns)

        # Table mappings may do the same and give the same table.
        with self.assertWarns(SharedColumnWarning):
            from_tables = build_cross_cycle_participant_table(
                [
                    SourceTableMapping("RH", "2017-2020", source_table=table)
                    for table in tables
                ],
                table_loader=tables,
            )
        pd.testing.assert_frame_equal(from_tables.data, result.data)


class MergeErrorTests(unittest.TestCase):
    """Merge failures follow ``errors`` like load failures do."""

    @staticmethod
    def _tables() -> dict[str, pd.DataFrame]:
        return {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [40]}),
            "MCQ_J": pd.DataFrame({"SEQN": [1.0], "MCQ300C": [2.0]}),
            "P_DEMO": pd.DataFrame({"SEQN": [5.0], "RIDAGEYR": [30]}),
            # A string key cannot be merged with the float key of P_DEMO.
            "P_MCQ": pd.DataFrame({"SEQN": ["5"], "MCQ300C": [1.0]}),
        }

    def test_raise_names_cycle_tables_and_cause(self) -> None:
        with self.assertRaises(ValueError) as caught:
            build_cross_cycle_participant_table(
                cycles=["2017-2018", "2017-2020"],
                source_families=["DEMO", "MCQ"],
                table_loader=self._tables(),
            )

        message = str(caught.exception)
        self.assertIn("Could not merge tables P_DEMO, P_MCQ", message)
        self.assertIn("2017-March 2020 pre-pandemic", message)
        self.assertIn("SEQN", message)

    def test_raise_names_columns_whose_new_name_is_taken(self) -> None:
        tables = {
            "P_MCQ": pd.DataFrame(
                {"SEQN": [1.0], "RHD018": [1.0], "RHD018__RHQ": [2.0]}
            ),
            "P_RHQ": pd.DataFrame({"SEQN": [1.0], "RHD018": [3.0]}),
        }
        with self.assertRaisesRegex(
            ValueError,
            r"P_MCQ, P_RHQ for cycle 2017-March 2020 pre-pandemic: .*"
            r"'RHD018' of table P_RHQ .*'RHD018__RHQ' of table P_MCQ",
        ):
            build_cross_cycle_participant_table(
                cycles=["2017-2020"],
                source_families=["MCQ", "RHQ"],
                table_loader=tables,
            )

    def test_ignore_records_diagnostics_and_drops_the_cycle(self) -> None:
        result = build_cross_cycle_participant_table(
            cycles=["2017-2018", "2017-2020"],
            source_families=["DEMO", "MCQ"],
            table_loader=self._tables(),
            errors="ignore",
        )

        self.assertEqual(
            result.data["nhanes_cycle_id"].unique().tolist(), ["2017-2018"]
        )
        self.assertEqual(result.sources["table"].tolist(), ["DEMO_J", "MCQ_J"])
        failed = result.diagnostics.query("status == 'merge_error'")
        self.assertEqual(failed["source_table"].tolist(), ["P_DEMO", "P_MCQ"])
        self.assertEqual(set(failed["stage"]), {"merge"})
        self.assertEqual(set(failed["action"]), {"skipped"})
        self.assertIn("Could not merge tables P_DEMO, P_MCQ", failed["message"].iloc[0])
        loaded = result.diagnostics.query(
            "cycle_id == 'prepandemic-2017-2020' and status == 'loaded'"
        )
        self.assertEqual(len(loaded), 2)

    def test_merge_diagnostics_report_mapping_required(self) -> None:
        tables = {
            "P_DEMO": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [40]}),
            "P_GHB": pd.DataFrame({"SEQN": [1.0], "LBXGH": [5.5]}),
        }
        result = build_cross_cycle_participant_table(
            [
                SourceTableMapping("DEMO", "2017-2020"),
                SourceTableMapping("GHB", "2017-2020", required=False),
            ],
            table_loader=tables,
        )

        merged = result.diagnostics.query("stage == 'merge'").set_index(
            "source_table"
        )
        self.assertEqual(merged["required"].to_dict(), {"P_DEMO": True, "P_GHB": False})


def _bp_tables() -> dict[str, pd.DataFrame]:
    return {
        "DEMO_I": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [40, 50]}),
        "BPX_I": pd.DataFrame({"SEQN": [1.0, 2.0], "BPXSY1": [120.0, 130.0]}),
        "P_DEMO": pd.DataFrame({"SEQN": [10.0], "RIDAGEYR": [35]}),
        "P_BPXO": pd.DataFrame({"SEQN": [10.0], "BPXOSY1": [118.0]}),
    }


# What CDC published for these families: no BPXO_I and no P_BPX.
PUBLISHED_BP_TABLES = ("DEMO_I", "BPX_I", "P_DEMO", "P_BPXO")


class UnpublishedTableTests(unittest.TestCase):
    """Tables CDC never published are expected gaps, not load errors."""

    def _build(self, **kwargs: object) -> CrossCycleBuildResult:
        options: dict[str, object] = {
            "cycles": ["2015-2016", "2017-2020"],
            "source_families": ["DEMO", "BPX", "BPXO"],
            "table_loader": _bp_tables(),
            "published_tables": PUBLISHED_BP_TABLES,
        }
        options.update(kwargs)
        return build_cross_cycle_participant_table(**options)  # type: ignore[arg-type]

    def test_unpublished_tables_are_skipped_with_one_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self._build()

        unpublished = [w for w in caught if w.category is UnpublishedTableWarning]
        self.assertEqual(len(unpublished), 1)
        message = str(unpublished[0].message)
        self.assertIn("BPXO_I (2015-2016)", message)
        self.assertIn("P_BPX (2017-March 2020 pre-pandemic)", message)

        skipped = result.diagnostics.loc[
            result.diagnostics["status"].eq("table_unavailable")
        ]
        self.assertEqual(sorted(skipped["source_table"]), ["BPXO_I", "P_BPX"])
        self.assertTrue(skipped["action"].eq("skipped").all())
        self.assertTrue(skipped["stage"].eq("load").all())
        self.assertNotIn("load_error", result.diagnostics["status"].tolist())
        self.assertEqual(result.data.shape[0], 3)
        self.assertEqual(
            result.data.groupby("nhanes_cycle_id")[["BPXSY1", "BPXOSY1"]]
            .count()
            .to_dict(),
            {
                "BPXSY1": {"2015-2016": 2, "prepandemic-2017-2020": 0},
                "BPXOSY1": {"2015-2016": 0, "prepandemic-2017-2020": 1},
            },
        )

    def test_published_table_that_fails_to_load_still_raises(self) -> None:
        tables = _bp_tables()
        del tables["BPX_I"]

        with self.assertRaisesRegex(ValueError, "Could not load table BPX_I"):
            self._build(table_loader=tables)

    def test_family_unpublished_in_every_cycle_raises(self) -> None:
        with self.assertRaisesRegex(
            ValueError, r"source family BPXX \(tried BPXX_I, P_BPXX\)"
        ):
            self._build(source_families=["DEMO", "BPXX"])

    def test_family_unpublished_in_every_cycle_is_recorded_when_ignored(
        self,
    ) -> None:
        with self.assertWarns(UnpublishedTableWarning):
            result = self._build(source_families=["DEMO", "BPXX"], errors="ignore")

        statuses = result.diagnostics.set_index("source_table")["status"]
        self.assertEqual(statuses["BPXX_I"], "table_unavailable")
        self.assertEqual(statuses["P_BPXX"], "table_unavailable")

    def test_unlisted_cycle_is_not_treated_as_unpublished(self) -> None:
        # The list says nothing about 2017-March 2020, so P_BPX is not
        # known to be unpublished and its load failure raises as before.
        with self.assertRaisesRegex(ValueError, "Could not load table P_BPX"):
            self._build(published_tables=("DEMO_I", "BPX_I"))

    def test_published_tables_none_keeps_plain_load_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "Could not load table BPXO_I"):
            self._build(published_tables=None)

        result = self._build(published_tables=None, errors="ignore")
        failed = result.diagnostics.loc[result.diagnostics["status"].eq("load_error")]
        self.assertEqual(sorted(failed["source_table"]), ["BPXO_I", "P_BPX"])

    def test_auto_does_not_fetch_manifest_for_custom_loaders(self) -> None:
        with mock.patch.object(cross_cycle, "list_public_tables") as fetch:
            with self.assertRaisesRegex(ValueError, "Could not load table BPXO_I"):
                self._build(published_tables="auto")
        fetch.assert_not_called()

    def test_auto_uses_cdc_manifest_with_default_loader(self) -> None:
        tables = _bp_tables()

        def fake_download(name: str) -> pd.DataFrame:
            if name not in tables:
                raise NHANESDownloadError(f"404 for {name}")
            return tables[name].copy()

        manifest = tuple(PublicTable(name) for name in PUBLISHED_BP_TABLES)
        with (
            mock.patch.object(cross_cycle, "load_nhanes_table", fake_download),
            mock.patch.object(
                cross_cycle, "list_public_tables", return_value=manifest
            ) as fetch,
            self.assertWarns(UnpublishedTableWarning),
        ):
            result = self._build(table_loader=None, published_tables="auto")

        fetch.assert_called_once_with(include_restricted=True, include_withdrawn=True)
        self.assertEqual(
            sorted(
                result.diagnostics.loc[
                    result.diagnostics["status"].eq("table_unavailable"),
                    "source_table",
                ]
            ),
            ["BPXO_I", "P_BPX"],
        )

    def test_auto_skips_manifest_when_every_table_loads(self) -> None:
        tables = _bp_tables()
        with (
            mock.patch.object(
                cross_cycle, "load_nhanes_table", lambda name: tables[name].copy()
            ),
            mock.patch.object(cross_cycle, "list_public_tables") as fetch,
        ):
            build_cross_cycle_participant_table(
                cycles=["2015-2016"], source_families=["DEMO", "BPX"]
            )
        fetch.assert_not_called()

    def test_manifest_failure_reraises_original_load_error(self) -> None:
        def fake_download(name: str) -> pd.DataFrame:
            raise NHANESDownloadError(f"404 for {name}")

        with (
            mock.patch.object(cross_cycle, "load_nhanes_table", fake_download),
            mock.patch.object(
                cross_cycle, "list_public_tables", side_effect=OSError("offline")
            ),
        ):
            with self.assertRaisesRegex(
                ValueError,
                r"Could not load table DEMO_I .*404 for DEMO_I .*"
                r"could not check the CDC public table manifest: offline",
            ):
                build_cross_cycle_participant_table(
                    cycles=["2015-2016"], source_families=["DEMO"]
                )

    def test_withdrawn_manifest_rows_use_withdrawn_status(self) -> None:
        manifest = (
            PublicTable("DEMO_I"),
            PublicTable("BPX_I", status="withdrawn"),
        )
        tables = _bp_tables()
        del tables["BPX_I"]
        with self.assertWarns(UnpublishedTableWarning):
            result = build_cross_cycle_participant_table(
                cycles=["2015-2016"],
                source_families=["DEMO", "BPX"],
                table_loader=tables,
                published_tables=manifest,
                errors="ignore",
            )
        row = result.diagnostics.set_index("source_table").loc["BPX_I"]
        self.assertEqual(row["status"], "withdrawn")
        self.assertEqual(row["action"], "skipped")

    def test_published_tables_rejects_other_strings(self) -> None:
        with self.assertRaisesRegex(ValueError, "published_tables must be"):
            self._build(published_tables="BPX_I")


if __name__ == "__main__":
    unittest.main()
