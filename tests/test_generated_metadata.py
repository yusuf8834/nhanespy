"""Tests for generating metadata from cached CDC codebook documents."""

from __future__ import annotations

import json
import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from nhanespy.download import CachedHtmlDocument
from nhanespy.metadata import (
    build_metadata_bundle,
    catalog_from_generated_bundle,
    codebook,
    codebook_from_url,
    codebook_to_dataframe,
    load_catalog_json,
    parse_cached_codebook,
    parse_codebook_html,
    write_metadata_bundle,
)

DOC_FIXTURES = Path(__file__).parent / "fixtures" / "docs"
METADATA_FIXTURES = Path(__file__).parent / "fixtures" / "metadata"

CYCLE_2017_2018 = {
    "cycle_id": "2017-2018",
    "name": "2017-2018",
    "start_year": 2017,
    "end_year": 2018,
    "suffix": "J",
}

TABLE_SOURCES = {
    "DEMO_J": {
        "component": "Demographics",
        "file_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
        "doc_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        "use_constraints": "None",
    },
    "BMX_J": {
        "component": "Examination",
        "file_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.XPT",
        "doc_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm",
        "use_constraints": "None",
    },
    "TCHOL_J": {
        "component": "Laboratory",
        "file_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.XPT",
        "doc_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.htm",
        "use_constraints": "None",
    },
}


class FakeResponse:
    """Small context-manager response for mocked documentation downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.status = 200

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


@contextmanager
def workspace_temp_dir() -> Iterator[Path]:
    """Yield a temporary directory inside the writable repo workspace."""

    root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def parsed_sample_tables() -> list:
    """Parse sample CDC docs fixtures in table order."""

    return [
        parse_codebook_html(
            (DOC_FIXTURES / f"{table_name}.htm").read_text(encoding="utf-8"),
            table_name=table_name,
        )
        for table_name in ("DEMO_J", "BMX_J", "TCHOL_J")
    ]


def generated_sample_bundle() -> dict:
    """Build the deterministic generated sample metadata bundle."""

    return build_metadata_bundle(
        parsed_sample_tables(),
        cycle=CYCLE_2017_2018,
        table_sources=TABLE_SOURCES,
        snapshot_id="generated-cdc-2017-2018-sample",
        source_url="tests/fixtures/docs",
        generated_at="2026-04-22T00:00:00+00:00",
    )


class CodebookParserTests(unittest.TestCase):
    """Verify fixture-backed CDC codebook parsing."""

    def test_parse_codebook_html_extracts_table_and_variable_details(self) -> None:
        table = parse_codebook_html(
            (DOC_FIXTURES / "DEMO_J.htm").read_text(encoding="utf-8"),
            table_name="DEMO_J",
        )

        self.assertEqual(table.name, "DEMO_J")
        self.assertEqual(table.description, "Demographic Variables and Sample Weights")
        self.assertEqual(
            [variable.name for variable in table.variables],
            ["SEQN", "RIDAGEYR", "RIAGENDR"],
        )

        gender = table.variables[2]
        self.assertEqual(gender.sas_label, "Gender")
        self.assertEqual(gender.english_text, "Gender of the participant.")
        self.assertEqual(
            gender.code_rows,
            (
                {"Code or Value": "1", "Value Description": "Male"},
                {"Code or Value": "2", "Value Description": "Female"},
                {"Code or Value": ".", "Value Description": "Missing"},
            ),
        )

    def test_page_title_heading_with_dash_is_not_a_variable(self) -> None:
        # Real CDC page header: <h3>Smoking - Cigarette Use (P_SMQ)</h3>.
        table = parse_codebook_html(
            (DOC_FIXTURES / "P_SMQ.htm").read_text(encoding="utf-8"),
            table_name="P_SMQ",
        )

        self.assertEqual(
            [variable.name for variable in table.variables], ["SEQN", "SMQ020"]
        )
        self.assertEqual(
            table.variables[1].description, "Smoked at least 100 cigarettes in life"
        )

    def test_table_description_comes_from_page_title_heading(self) -> None:
        # On real CDC pages <h1> is "National Health and Nutrition Examination
        # Survey" for every table.
        for table_name, expected in (
            ("P_SMQ", "Smoking - Cigarette Use"),
            ("AGP_L", "alpha-1-Acid Glycoprotein"),
        ):
            with self.subTest(table_name=table_name):
                table = parse_codebook_html(
                    (DOC_FIXTURES / f"{table_name}.htm").read_text(encoding="utf-8"),
                    table_name=table_name,
                )

                self.assertEqual(table.description, expected)
                self.assertEqual(
                    set(codebook_to_dataframe(table)["table_description"]),
                    {expected},
                )

    def test_table_description_matches_page_name_case_and_title(self) -> None:
        html = """
        <title>l13_b</title>
        <h3>Table of Contents</h3>
        <h1>National Health and Nutrition Examination Survey</h1>
        <h3>Cholesterol - Total &amp; HDL (l13_b)</h3>
        <h3 class="vartitle" id="LBXTC">LBXTC - Total Cholesterol (mg/dL)</h3>
        """

        # A caller-chosen table name still finds the heading through <title>.
        for table_name in ("L13_B", "MY_TABLE"):
            with self.subTest(table_name=table_name):
                table = parse_codebook_html(html, table_name=table_name)

                self.assertEqual(table.description, "Cholesterol - Total & HDL")
                self.assertEqual([item.name for item in table.variables], ["LBXTC"])

    def test_documentation_table_does_not_become_variable_code_rows(self) -> None:
        # AGP_L's title heading is lowercase ("alpha-1-Acid Glycoprotein") and
        # its documentation section holds an LLOD table before the codebook.
        table = parse_codebook_html(
            (DOC_FIXTURES / "AGP_L.htm").read_text(encoding="utf-8"),
            table_name="AGP_L",
        )

        self.assertEqual(
            [variable.name for variable in table.variables],
            ["SEQN", "WTPH2YR", "LBXAGP"],
        )
        agp = table.variables[2]
        self.assertEqual(agp.sas_label, "alpha-1-acid glycoprotein (g/L)")
        self.assertEqual(
            [row["Value Description"] for row in agp.code_rows],
            ["Range of Values", "Missing"],
        )

    def test_variable_name_entry_marks_unanchored_section(self) -> None:
        html = """
        <h3>Smoking - Cigarette Use (P_SMQ)</h3>
        <dl><dt>Data File:</dt><dd>P_SMQ.xpt</dd></dl>
        <h3>SEQN - Respondent sequence number</h3>
        <dl><dt>Variable Name: </dt><dd>SEQN</dd></dl>
        <h3><a name="SMQ020">SMQ020 - Smoked at least 100 cigarettes in life</a></h3>
        """

        table = parse_codebook_html(html, table_name="P_SMQ")

        self.assertEqual(
            [variable.name for variable in table.variables], ["SEQN", "SMQ020"]
        )

    def test_unmarked_headings_keep_legacy_dash_rule(self) -> None:
        # Minimal HTML with no CDC variable markup on any heading.
        html = "<h1>Demo</h1><h3>SEQN - Respondent</h3><h3>RIAGENDR - Gender</h3>"

        table = parse_codebook_html(html, table_name="DEMO_J")

        self.assertEqual(
            [variable.name for variable in table.variables], ["SEQN", "RIAGENDR"]
        )

    def test_non_variable_heading_ends_previous_variable_section(self) -> None:
        html = """
        <h3 id="SEQN">SEQN - Respondent sequence number</h3>
        <dl><dt>SAS Label:</dt><dd>Respondent sequence number</dd></dl>
        <h3>Appendix</h3>
        <dl><dt>SAS Label:</dt><dd>Not a variable</dd></dl>
        """

        table = parse_codebook_html(html, table_name="DEMO_J")

        self.assertEqual(table.variables[0].sas_label, "Respondent sequence number")

    def test_parse_cached_codebook_reads_cached_html_record(self) -> None:
        cache_path = DOC_FIXTURES / "BMX_J.htm"
        record = CachedHtmlDocument(
            source_url="https://fixture.example/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm",
            cache_path=cache_path,
            metadata_path=cache_path.with_suffix(".json"),
            fetched_at="2026-04-22T00:00:00+00:00",
            status_code=200,
            from_cache=True,
        )

        table = parse_cached_codebook(record, table_name="BMX_J")

        self.assertEqual(table.description, "Body Measures")
        self.assertEqual(
            [variable.name for variable in table.variables],
            ["SEQN", "BMXBMI"],
        )


class HighLevelCodebookApiTests(unittest.TestCase):
    """Verify user-facing codebook helpers with fixture-backed downloads."""

    def test_codebook_fetches_and_parses_table_document(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = self._opener_for_docs()

            table = codebook(
                "DEMO_J",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(table.name, "DEMO_J")
        self.assertEqual(table.description, "Demographic Variables and Sample Weights")
        self.assertEqual([variable.name for variable in table.variables], [
            "SEQN",
            "RIDAGEYR",
            "RIAGENDR",
        ])
        self.assertEqual(
            table.source_url,
            "https://fixture.example/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )

    def test_codebook_skips_page_title_heading(self) -> None:
        with workspace_temp_dir() as tmp:
            kwargs = {
                "cache_dir": tmp,
                "source_base_url": "https://fixture.example",
                "opener": self._opener_for_docs(),
            }
            table = codebook("P_SMQ", **kwargs)
            with self.assertRaises(ValueError):
                codebook("P_SMQ", variable="Smoking", **kwargs)

        self.assertEqual(table.variables[0].name, "SEQN")

    def test_codebook_can_select_one_variable(self) -> None:
        with workspace_temp_dir() as tmp:
            variable = codebook(
                "DEMO_J",
                variable="riagendr",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=self._opener_for_docs(),
            )

        self.assertEqual(variable.name, "RIAGENDR")
        self.assertEqual(variable.sas_label, "Gender")
        self.assertEqual(variable.code_rows[0], {
            "Code or Value": "1",
            "Value Description": "Male",
        })

    def test_codebook_dataframe_includes_numeric_and_missing_rows(self) -> None:
        with workspace_temp_dir() as tmp:
            frame = codebook(
                "BMX_J",
                as_dataframe=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=self._opener_for_docs(),
            )

        bmi = frame[frame["variable"] == "BMXBMI"]
        self.assertIn("Range of Values", set(bmi["value_description"]))
        self.assertIn("Missing", set(bmi["value_description"]))
        self.assertEqual(set(frame["table"]), {"BMX_J"})

    def test_codebook_from_url_parses_explicit_document_url(self) -> None:
        with workspace_temp_dir() as tmp:
            table = codebook_from_url(
                "/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.htm",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=self._opener_for_docs(),
            )

        self.assertEqual(table.name, "TCHOL_J")
        self.assertEqual([variable.name for variable in table.variables], [
            "SEQN",
            "LBXTC",
        ])

    def test_codebook_to_dataframe_handles_variable_record(self) -> None:
        table = parse_codebook_html(
            (DOC_FIXTURES / "DEMO_J.htm").read_text(encoding="utf-8"),
            table_name="DEMO_J",
        )

        frame = codebook_to_dataframe(table.variables[2])

        self.assertEqual(frame["table"].tolist(), [None, None, None])
        self.assertEqual(frame["variable"].tolist(), [
            "RIAGENDR",
            "RIAGENDR",
            "RIAGENDR",
        ])

    def test_codebook_raises_for_unknown_variable(self) -> None:
        with workspace_temp_dir() as tmp:
            with self.assertRaisesRegex(ValueError, "was not found"):
                codebook(
                    "DEMO_J",
                    variable="NOT_A_VAR",
                    cache_dir=tmp,
                    source_base_url="https://fixture.example",
                    opener=self._opener_for_docs(),
                )

    def test_codebook_returns_empty_table_for_unparseable_document(self) -> None:
        with workspace_temp_dir() as tmp:
            def opener(url: str, timeout: float) -> FakeResponse:
                del url, timeout
                return FakeResponse(b"<html><h1>No vars</h1></html>")

            table = codebook(
                "DEMO_J",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(table.description, "No vars")
        self.assertEqual(table.variables, ())

    @staticmethod
    def _opener_for_docs():
        def opener(url: str, timeout: float) -> FakeResponse:
            del timeout
            table_name = Path(url).name
            return FakeResponse((DOC_FIXTURES / table_name).read_bytes())

        return opener


class GeneratedMetadataBundleTests(unittest.TestCase):
    """Verify generated metadata bundle and catalog behavior."""

    def test_generated_bundle_matches_reproducible_fixture(self) -> None:
        expected = json.loads(
            (METADATA_FIXTURES / "generated_sample_metadata.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(generated_sample_bundle(), expected)

    def test_generated_bundle_builds_catalog_with_expected_variables(self) -> None:
        catalog = catalog_from_generated_bundle(generated_sample_bundle())

        self.assertEqual(
            [variable.name for variable in catalog.variables],
            ["SEQN", "RIDAGEYR", "RIAGENDR", "BMXBMI", "LBXTC"],
        )
        self.assertEqual(
            [table.name for table in catalog.tables],
            ["DEMO_J", "BMX_J", "TCHOL_J"],
        )

        gender = catalog.get_variable("RIAGENDR")
        bmi = catalog.get_variable("BMXBMI")
        cholesterol = catalog.get_variable("LBXTC")

        self.assertEqual(dict(gender.labels), {1: "Male", 2: "Female"})
        self.assertEqual(gender.missing_codes["."], "Missing")
        self.assertEqual(bmi.unit, "kg/m2")
        self.assertEqual(cholesterol.unit, "mg/dL")
        self.assertEqual(cholesterol.table.doc_url, TABLE_SOURCES["TCHOL_J"]["doc_url"])

    def test_generated_bundle_can_be_persisted_and_loaded(self) -> None:
        with workspace_temp_dir() as tmp:
            bundle_path = write_metadata_bundle(
                generated_sample_bundle(),
                tmp / "generated_sample_metadata.json",
            )

            catalog = load_catalog_json(bundle_path)

            self.assertEqual(catalog.get_variable("RIDAGEYR").unit, "years")
            self.assertEqual(
                catalog.get_table("DEMO_J").ingestion_status[0].status,
                "generated",
            )


if __name__ == "__main__":
    unittest.main()
