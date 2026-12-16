"""Tests for the Phase 1 metadata prototype."""

import unittest
from dataclasses import replace
from pathlib import Path

import nhanespy
from nhanespy.metadata import (
    CycleMetadata,
    MetadataCatalog,
    MetadataNotFoundError,
    TableKeyMetadata,
    get_default_catalog,
    get_variable,
    load_catalog_json,
    search_variables,
)
from nhanespy.metadata.models import MissingCodeMetadata, ValueLabelMetadata

FIXTURES = Path(__file__).parent / "fixtures" / "metadata"


class MetadataLookupTests(unittest.TestCase):
    """Verify exact variable lookup behavior."""

    def test_known_variable_lookup_returns_table_and_cycle_metadata(self) -> None:
        variable = get_variable("RIDAGEYR")

        self.assertEqual(variable.name, "RIDAGEYR")
        self.assertEqual(variable.description, "Age in years at screening")
        self.assertEqual(variable.table.name, "DEMO_J")
        self.assertEqual(variable.component, "Demographics")
        self.assertEqual(variable.cycles, ("2017-2018",))
        self.assertEqual(variable.table.file_url.endswith("DEMO_J.XPT"), True)

    def test_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(get_variable("bmxbmi").name, "BMXBMI")

    def test_unknown_variable_raises_not_found_error(self) -> None:
        with self.assertRaises(MetadataNotFoundError):
            get_variable("NOT_A_VARIABLE")

    def test_variable_lookup_by_cycle(self) -> None:
        age_j = get_variable("RIDAGEYR")
        cycle_i = CycleMetadata("2015-2016", 2015, 2016, "I")
        table_i = replace(age_j.table, name="DEMO_I", cycle=cycle_i)
        age_i = replace(age_j, table=table_i)
        only_i = replace(age_i, name="ONLYI")
        catalog = MetadataCatalog([age_i, only_i, age_j])

        self.assertIs(catalog.get_variable("ridageyr", cycle="2015-2016"), age_i)
        self.assertIs(catalog.get_variable("RIDAGEYR", cycle="2017-2018"), age_j)
        self.assertIs(catalog.get_variable("RIDAGEYR"), age_j)
        with self.assertRaisesRegex(MetadataNotFoundError, "not available in 2017"):
            catalog.get_variable("ONLYI", cycle="2017-2018")
        with self.assertRaisesRegex(MetadataNotFoundError, "Unknown NHANES variable"):
            catalog.get_variable("NOPE", cycle="2017-2018")

    def test_table_lookup_returns_source_aware_metadata(self) -> None:
        catalog = get_default_catalog()

        table = catalog.get_table("demo_j")

        self.assertEqual(table.name, "DEMO_J")
        self.assertEqual(
            table.doc_url,
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )
        self.assertEqual(table.use_constraints, "None")
        self.assertIsNotNone(table.source_snapshot)
        self.assertEqual(
            table.source_snapshot.snapshot_id,
            "cdc-2017-2018-phase1-sample",
        )
        self.assertIsNotNone(table.table_key)
        self.assertEqual(table.table_key.key_columns, ("SEQN",))
        self.assertTrue(table.table_key.is_person_level_join_safe)

    def test_unknown_table_raises_not_found_error(self) -> None:
        with self.assertRaises(MetadataNotFoundError):
            get_default_catalog().get_table("NOT_A_TABLE")


class SourceAwareMetadataTests(unittest.TestCase):
    """Verify Phase 2 source-aware metadata remains Phase 1 compatible."""

    def test_value_label_records_populate_existing_label_mapping(self) -> None:
        variable = get_variable("RIAGENDR")

        self.assertEqual(variable.source_variable_order, 4)
        self.assertEqual(variable.sas_label, "Gender")
        self.assertEqual(
            variable.value_labels,
            (
                ValueLabelMetadata(code=1, label="Male"),
                ValueLabelMetadata(code=2, label="Female"),
            ),
        )
        self.assertEqual(dict(variable.labels), {1: "Male", 2: "Female"})

    def test_missing_code_records_populate_existing_missing_code_mapping(self) -> None:
        variable = get_variable("BMXBMI")

        self.assertEqual(
            variable.missing_code_actions,
            (
                MissingCodeMetadata(
                    code=".",
                    meaning="Missing",
                    source_label="Missing",
                    action="missing",
                ),
            ),
        )
        self.assertEqual(dict(variable.missing_codes), {".": "Missing"})

    def test_table_key_requires_at_least_one_column(self) -> None:
        with self.assertRaises(ValueError):
            TableKeyMetadata(key_columns=())

    def test_catalog_keeps_unique_tables_in_variable_order(self) -> None:
        catalog = get_default_catalog()

        self.assertEqual(
            [table.name for table in catalog.tables],
            ["DEMO_J", "BMX_J", "TCHOL_J"],
        )

    def test_json_bundle_loads_source_aware_catalog(self) -> None:
        catalog = load_catalog_json(FIXTURES / "source_aware_sample.json")

        self.assertIsInstance(catalog, MetadataCatalog)
        self.assertEqual(
            [variable.name for variable in catalog.variables],
            ["SEQN", "RIAGENDR"],
        )
        table = catalog.get_table("DEMO_J")
        variable = catalog.get_variable("RIAGENDR")

        self.assertEqual(
            table.doc_url,
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )
        self.assertEqual(len(table.ingestion_status), 1)
        self.assertEqual(table.ingestion_status[0].stage, "docs")
        self.assertEqual(variable.labels[1], "Male")
        self.assertEqual(variable.missing_code_actions[0].action, "missing")


class MetadataSearchTests(unittest.TestCase):
    """Verify keyword search behavior."""

    def test_keyword_search_matches_description(self) -> None:
        results = search_variables("cholesterol")

        self.assertEqual([item.name for item in results], ["LBXTC"])
        self.assertEqual(results[0].table.name, "TCHOL_J")
        self.assertEqual(results[0].component, "Laboratory")

    def test_keyword_search_matches_variable_name(self) -> None:
        results = search_variables("BMX")

        self.assertEqual([item.name for item in results], ["BMXBMI"])

    def test_search_supports_multiple_terms(self) -> None:
        results = search_variables(["gender", "cholesterol"])

        self.assertEqual([item.name for item in results], ["RIAGENDR", "LBXTC"])

    def test_search_filters_by_component(self) -> None:
        results = search_variables("body", component="Examination")

        self.assertEqual([item.name for item in results], ["BMXBMI"])

    def test_search_filters_by_cycle(self) -> None:
        results = search_variables("screening", cycle="2017-2018")

        self.assertEqual([item.name for item in results], ["RIDAGEYR"])

    def test_search_excludes_terms(self) -> None:
        results = search_variables(["body", "total"], exclude="cholesterol")

        self.assertEqual([item.name for item in results], ["BMXBMI"])

    def test_empty_search_query_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            search_variables("")

    def test_top_level_search_variables_is_exported(self) -> None:
        self.assertEqual(nhanespy.search_variables("gender")[0].name, "RIAGENDR")
        self.assertIn("search_variables", nhanespy.__all__)
        self.assertIn("get_variable", nhanespy.__all__)


if __name__ == "__main__":
    unittest.main()
