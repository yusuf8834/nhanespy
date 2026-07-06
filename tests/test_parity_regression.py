"""No-network parity/regression matrix for Phase 2 metadata behavior."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd

from nhanespy.dataset import build_dataset
from nhanespy.metadata import MetadataCatalog, TableMetadata, load_catalog_json
from nhanespy.metadata.codebook import parse_codebook_html

FIXTURES = Path(__file__).parent / "fixtures"
DOC_FIXTURES = FIXTURES / "docs"
METADATA_FIXTURES = FIXTURES / "metadata"
PARITY_FIXTURES = FIXTURES / "parity"


def load_expectations() -> dict[str, Any]:
    """Load the readable Phase 2 parity expectation fixture."""

    return json.loads(
        (PARITY_FIXTURES / "phase2_sample_expectations.json").read_text(
            encoding="utf-8"
        )
    )


def generated_catalog() -> MetadataCatalog:
    """Load the generated sample metadata catalog fixture."""

    return load_catalog_json(METADATA_FIXTURES / "generated_sample_metadata.json")


def make_loader(frames: dict[str, pd.DataFrame]) -> Mock:
    """Return a mocked table loader keyed by table name."""

    def load(table: TableMetadata, **_: Any) -> pd.DataFrame:
        return frames[table.name]

    return Mock(side_effect=load)


class Phase2ParityRegressionTests(unittest.TestCase):
    """Verify generated metadata behavior against fixed expected values."""

    def test_variable_search_expectations_match_generated_catalog(self) -> None:
        catalog = generated_catalog()
        expectations = load_expectations()["search"]

        for query, expected_names in expectations.items():
            with self.subTest(query=query):
                results = catalog.search_variables(query)
                self.assertEqual(
                    [variable.name for variable in results],
                    expected_names,
                )

    def test_codebook_value_label_extraction_matches_expectations(self) -> None:
        expectations = load_expectations()["codebook"]["DEMO_J"]["variables"][
            "RIAGENDR"
        ]
        table = parse_codebook_html(
            (DOC_FIXTURES / "DEMO_J.htm").read_text(encoding="utf-8"),
            table_name="DEMO_J",
        )

        gender = next(
            variable for variable in table.variables if variable.name == "RIAGENDR"
        )

        self.assertEqual(gender.sas_label, expectations["sas_label"])
        self.assertEqual(gender.english_text, expectations["english_text"])
        self.assertEqual(gender.target, expectations["target"])
        self.assertEqual(list(gender.code_rows), expectations["code_rows"])

    def test_generated_catalog_variable_metadata_matches_expectations(self) -> None:
        catalog = generated_catalog()
        expectations = load_expectations()["variables"]

        for name, expected in expectations.items():
            with self.subTest(variable=name):
                variable = catalog.get_variable(name)
                self.assertEqual(variable.table.name, expected["table"])
                self.assertEqual(variable.data_type, expected["data_type"])
                if "unit" in expected:
                    self.assertEqual(variable.unit, expected["unit"])
                if "labels" in expected:
                    self.assertEqual(
                        {str(code): label for code, label in variable.labels.items()},
                        expected["labels"],
                    )
                if "missing_codes" in expected:
                    self.assertEqual(
                        dict(variable.missing_codes),
                        expected["missing_codes"],
                    )

    def test_table_metadata_fields_match_expectations(self) -> None:
        catalog = generated_catalog()
        expectations = load_expectations()["tables"]

        for table_name, expected in expectations.items():
            with self.subTest(table=table_name):
                table = catalog.get_table(table_name)
                self.assertEqual(table.component, expected["component"])
                self.assertEqual(table.file_url, expected["file_url"])
                self.assertEqual(table.doc_url, expected["doc_url"])
                self.assertIsNotNone(table.table_key)
                self.assertEqual(
                    list(table.table_key.key_columns),
                    expected["key_columns"],
                )

    def test_dataset_row_and_column_counts_match_fixture_expectations(self) -> None:
        catalog = generated_catalog()
        expectations = load_expectations()["dataset_rows"]
        loader = make_loader(
            {
                "DEMO_J": pd.DataFrame(
                    {
                        "SEQN": [1.0, 2.0],
                        "RIDAGEYR": [42.0, 35.0],
                        "RIAGENDR": [1.0, 2.0],
                    }
                ),
                "BMX_J": pd.DataFrame({"SEQN": [1.0, 2.0], "BMXBMI": [25.1, 31.2]}),
                "TCHOL_J": pd.DataFrame({"SEQN": [1.0, 2.0], "LBXTC": [180.0, 210.0]}),
            }
        )

        variable_sets = {
            "DEMO_J": ["RIDAGEYR", "RIAGENDR"],
            "BMX_J": ["BMXBMI"],
            "TCHOL_J": ["LBXTC"],
        }

        for table_name, variables in variable_sets.items():
            with self.subTest(table=table_name):
                result = build_dataset(
                    variables,
                    catalog=catalog,
                    table_loader=loader,
                )

                self.assertEqual(result.shape[0], expectations[table_name]["row_count"])
                self.assertEqual(
                    list(result.columns),
                    expectations[table_name]["columns"],
                )


if __name__ == "__main__":
    unittest.main()
