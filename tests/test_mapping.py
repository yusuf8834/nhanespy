"""Tests for experimental cross-cycle source mapping records."""

from __future__ import annotations

import unittest
import warnings

import pandas as pd

from nhanespy.cycles import NHANESCycle
from nhanespy.mapping import (
    MappingEvidence,
    MappingKind,
    MappingStatus,
    SourceTableMapping,
    SourceVariableMapping,
    mapping_records_to_dataframe,
    validate_mapping_records,
)


class MappingRecordConstructionTests(unittest.TestCase):
    """Verify source mappings normalize cycle, table, and variable fields."""

    def test_source_table_mapping_constructs_cycle_table_name(self) -> None:
        mapping = SourceTableMapping(
            source_family="P_DEMO",
            cycle="2017-2018",
            evidence=MappingEvidence(component="Demographics"),
        )

        self.assertEqual(mapping.source_family, "DEMO")
        self.assertEqual(mapping.source_table, "DEMO_J")
        self.assertEqual(mapping.cycle.label, "2017-2018")
        self.assertEqual(mapping.status, MappingStatus.AVAILABLE)

    def test_source_variable_mapping_constructs_source_table_from_family(self) -> None:
        mapping = SourceVariableMapping(
            harmonized_variable="age_years",
            cycle="P",
            source_family="DEMO",
            source_variable="ridageyr",
        )

        self.assertEqual(mapping.source_table, "P_DEMO")
        self.assertEqual(mapping.source_family, "DEMO")
        self.assertEqual(mapping.source_variable, "RIDAGEYR")
        self.assertEqual(mapping.source_variables, ("RIDAGEYR",))
        self.assertEqual(mapping.harmonized_variable, "age_years")

    def test_source_variable_mapping_derives_family_from_table(self) -> None:
        mapping = SourceVariableMapping(
            harmonized_variable="gender",
            cycle=2017,
            source_table="DEMO_J",
            source_variable="RIAGENDR",
        )

        self.assertEqual(mapping.source_family, "DEMO")
        self.assertEqual(mapping.cycle.cycle_id, "2017-2018")

    def test_source_variable_mapping_supports_multiple_source_variables(self) -> None:
        mapping = SourceVariableMapping(
            harmonized_variable="bp_systolic_mean",
            cycle=2017,
            source_family="BPX",
            source_variables=("BPXSY1", "BPXSY2", "BPXSY1"),
            status=MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
            kind=MappingKind.DERIVED,
        )

        self.assertEqual(mapping.source_variable, "BPXSY1")
        self.assertEqual(mapping.source_variables, ("BPXSY1", "BPXSY2"))


class MappingValidationTests(unittest.TestCase):
    """Verify conservative validation before builders consume mappings."""

    def test_validate_mapping_records_accepts_table_and_variable_records(self) -> None:
        records = [
            SourceTableMapping("DEMO", 2017),
            SourceVariableMapping(
                "age_years",
                2017,
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
        ]

        validate_mapping_records(records)

    def test_validate_mapping_records_rejects_empty_input_by_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one mapping record"):
            validate_mapping_records([])

        validate_mapping_records([], allow_empty=True)

    def test_validate_mapping_records_detects_duplicate_variable_mappings(
        self,
    ) -> None:
        records = [
            SourceVariableMapping(
                "age_years",
                2017,
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
            SourceVariableMapping(
                "age_years",
                "2017-2018",
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
        ]

        with self.assertRaisesRegex(ValueError, "duplicates variable mapping"):
            validate_mapping_records(records)

    def test_validate_mapping_records_detects_duplicate_table_mappings(self) -> None:
        records = [
            SourceTableMapping("DEMO", 2017),
            SourceTableMapping("P_DEMO", "2017-2018"),
        ]

        with self.assertRaisesRegex(ValueError, "duplicates table mapping"):
            validate_mapping_records(records)

    def test_one_family_may_name_two_tables_of_a_cycle(self) -> None:
        tables = ("ALQY_F", "ALQY_F_R")
        table_records = [
            SourceTableMapping("ALQY", 2009, source_table=table) for table in tables
        ]
        variable_records = [
            SourceVariableMapping(
                f"alcohol_{table}", 2009, source_table=table, source_variable="ALQ010"
            )
            for table in tables
        ]
        self.assertEqual(
            {record.source_family for record in (*table_records, *variable_records)},
            {"ALQY"},
        )

        validate_mapping_records(table_records)
        validate_mapping_records(variable_records)
        validate_mapping_records([*table_records, *variable_records])

        with self.assertRaisesRegex(ValueError, "record 3 duplicates table mapping"):
            validate_mapping_records([*table_records, table_records[0]])

    @staticmethod
    def _records_for(
        source_table: str, cycle: str | NHANESCycle, **kwargs: object
    ) -> tuple[SourceTableMapping, SourceVariableMapping]:
        """Return the same table and cycle as a table and a variable mapping."""

        return (
            SourceTableMapping("DEMO", cycle, source_table=source_table, **kwargs),
            SourceVariableMapping(
                "age",
                cycle,
                source_family="DEMO",
                source_table=source_table,
                source_variable="RIDAGEYR",
                **kwargs,
            ),
        )

    def test_source_table_of_another_cycle_is_rejected(self) -> None:
        for source_table, cycle in (
            ("P_DEMO", "2017-2018"),
            ("DEMO_J", "2017-2020"),
            ("DEMO_I", "2017-2018"),
            ("Y_DEMO", "2011-2012"),
            ("DEMO_J", "1999-2000"),
            ("SSNH4THY", "2017-2018"),
        ):
            for record in self._records_for(source_table, cycle):
                with self.subTest(record=record):
                    with self.assertRaisesRegex(
                        ValueError, f"record 1 maps {source_table} to "
                    ):
                        validate_mapping_records([record])

    def test_prepandemic_table_is_not_a_second_2017_2018_table(self) -> None:
        records = [
            SourceTableMapping("DEMO", 2017),
            SourceTableMapping("DEMO", 2017, source_table="P_DEMO"),
        ]

        with self.assertRaisesRegex(ValueError, "record 2 maps P_DEMO to 2017-2018"):
            validate_mapping_records(records)

    def test_source_table_without_conflicting_cycle_is_accepted(self) -> None:
        own_cycle = NHANESCycle("my-2017", "My 2017", 2017, 2018, "J")
        for source_table, cycle in (
            ("P_DEMO", "2017-2020"),
            ("DEMO", "1999-2000"),
            ("SSNH4THY", "2001-2002"),
            ("CHLMD_DR", "2005-2006"),
            ("LABS_2017", "2017-2018"),
            ("RXQ_DRUG", "2017-2018"),
            ("CUSTOM_Z", "2017-2018"),
            ("DEMO_J", own_cycle),
        ):
            for record in self._records_for(source_table, cycle):
                with self.subTest(record=record), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    validate_mapping_records([record])

    def test_bare_table_name_in_later_cycle_warns_once(self) -> None:
        with self.assertWarnsRegex(UserWarning, r"DEMO \(2017-2018\)\. ") as caught:
            validate_mapping_records(self._records_for("DEMO", "2017-2018"))

        self.assertEqual(len(caught.warnings), 1)

    def test_gap_record_may_name_a_table_of_another_cycle(self) -> None:
        validate_mapping_records(
            self._records_for(
                "P_DEMO",
                "2017-2018",
                status=MappingStatus.DEFERRED,
                kind=MappingKind.DEFERRED,
                reason="Only the pre-pandemic file has this variable.",
            )
        )

    def test_available_variable_requires_source_variable(self) -> None:
        records = [
            SourceVariableMapping("age_years", 2017, source_family="DEMO"),
        ]

        with self.assertRaisesRegex(ValueError, "no source variable"):
            validate_mapping_records(records)

    def test_gap_status_requires_reason_or_caveat(self) -> None:
        records = [
            SourceVariableMapping(
                "dietary_score",
                2017,
                source_family="DR1TOT",
                status=MappingStatus.VARIABLE_UNAVAILABLE,
                kind=MappingKind.UNAVAILABLE,
            ),
        ]

        with self.assertRaisesRegex(ValueError, "no reason or caveat"):
            validate_mapping_records(records)

    def test_deferred_mapping_is_first_class_when_explained(self) -> None:
        mapping = SourceVariableMapping(
            "dietary_score",
            2017,
            source_family="DR1TOT",
            status=MappingStatus.DEFERRED,
            kind=MappingKind.DEFERRED,
            reason="Table-specific dietary aggregation is not defined yet.",
        )

        validate_mapping_records([mapping])

    def test_fallback_mapping_requires_fallback_variables(self) -> None:
        records = [
            SourceVariableMapping(
                "total_cholesterol_mg_dl",
                2017,
                source_family="TCHOL",
                source_variable="LBXTC",
                status=MappingStatus.AVAILABLE_VIA_FALLBACK,
                kind=MappingKind.FALLBACK,
            ),
        ]

        with self.assertRaisesRegex(ValueError, "no fallback_variables"):
            validate_mapping_records(records)

        records = [
            SourceVariableMapping(
                "total_cholesterol_mg_dl",
                2017,
                source_family="TCHOL",
                source_variable="LBXTC",
                fallback_variables=("LBDTCSI",),
                status=MappingStatus.AVAILABLE_VIA_FALLBACK,
                kind=MappingKind.FALLBACK,
                caveats=("Unit conversion must be checked before pooling.",),
            ),
        ]
        validate_mapping_records(records)

    def test_unknown_record_type_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "SourceTableMapping"):
            validate_mapping_records([object()])  # type: ignore[list-item]


class MappingDataFrameTests(unittest.TestCase):
    """Verify pandas audit-table conversion."""

    def test_mapping_records_to_dataframe_flattens_records_and_evidence(self) -> None:
        evidence = MappingEvidence(
            component="Demographics",
            table_description="Demographic Variables and Sample Weights",
            variable_description="Age in years at screening",
            manifest_status="available",
            variable_manifest_status="available",
            codebook_status="parsed",
            translation_status="not_categorical",
            table_summary_status="available",
            data_url="https://example.test/DEMO_J.XPT",
            doc_url="https://example.test/DEMO_J.htm",
            source="fixture",
            search_terms=("age", "RIDAGEYR"),
            notes="Fixture-backed evidence.",
        )
        records = [
            SourceTableMapping(
                "DEMO",
                2017,
                evidence=evidence,
                reason="Required demographic source.",
            ),
            SourceVariableMapping(
                "age_years",
                2017,
                source_family="DEMO",
                source_variable="RIDAGEYR",
                evidence=evidence,
                caveats=("Preserve raw years; do not bin silently.",),
            ),
        ]

        frame = mapping_records_to_dataframe(records)

        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(frame.shape[0], 2)
        self.assertEqual(frame.loc[0, "record_type"], "table")
        self.assertEqual(frame.loc[1, "record_type"], "variable")
        self.assertEqual(frame.loc[1, "source_table"], "DEMO_J")
        self.assertEqual(frame.loc[1, "source_variable"], "RIDAGEYR")
        self.assertEqual(frame.loc[1, "component"], "Demographics")
        self.assertEqual(frame.loc[1, "search_terms"], "age; RIDAGEYR")
        self.assertEqual(
            frame.loc[1, "caveats"],
            "Preserve raw years; do not bin silently.",
        )

    def test_mapping_records_to_dataframe_handles_empty_input(self) -> None:
        frame = mapping_records_to_dataframe([])

        self.assertEqual(frame.shape[0], 0)
        self.assertIn("source_table", frame.columns)
        self.assertIn("codebook_status", frame.columns)

    def test_mapping_records_to_dataframe_can_omit_evidence_columns(self) -> None:
        frame = mapping_records_to_dataframe(
            [SourceTableMapping("DEMO", 2017)],
            include_evidence=False,
        )

        self.assertIn("source_table", frame.columns)
        self.assertNotIn("codebook_status", frame.columns)

    def test_mapping_records_to_dataframe_rejects_unknown_records(self) -> None:
        with self.assertRaisesRegex(TypeError, "SourceTableMapping"):
            mapping_records_to_dataframe([object()])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
