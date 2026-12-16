"""Tests for R-like public NHANES raw table access."""

from __future__ import annotations

import shutil
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pandas as pd

import nhanespy as nh
from nhanespy import options_context
from nhanespy.download import (
    limited_access_manifest_url,
    list_limited_access_tables,
    list_public_tables,
    list_public_variables,
    manifest,
    parse_limited_access_table_manifest,
    parse_public_table_manifest,
    parse_variable_manifest,
    public_table_variables,
    search_public_tables,
    search_public_variable_names,
    search_public_variables,
    survey_year_for_table,
    table,
    table_document_url,
    table_file_url,
)

FIXTURES = Path(__file__).parent / "fixtures" / "manifests"


@contextmanager
def workspace_temp_dir() -> Iterator[str]:
    """Yield a temporary directory inside the writable repo workspace."""

    root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield str(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


class FakeResponse:
    """Small context-manager response for mocked manifest downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.status = 200

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class TableNameResolutionTests(unittest.TestCase):
    """Verify R-compatible table-name URL inference."""

    def test_standard_suffix_table_resolves_to_public_xpt_url(self) -> None:
        self.assertEqual(survey_year_for_table("DEMO_J"), "2017")
        self.assertEqual(
            table_file_url("DEMO_J"),
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
        )
        self.assertEqual(
            table_document_url("DEMO_J"),
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
        )

    def test_special_table_years_match_r_reference_rules(self) -> None:
        self.assertEqual(survey_year_for_table("DEMO"), "1999")
        self.assertEqual(survey_year_for_table("SSUECD_R"), "2003")
        self.assertEqual(survey_year_for_table("CHLMD_DR"), "2005")
        self.assertEqual(survey_year_for_table("P_DEMO"), "2017")
        self.assertEqual(survey_year_for_table("Y_CVX"), "Nnyfs")

    def test_nnyfs_table_resolves_to_nnyfs_path(self) -> None:
        self.assertEqual(
            table_file_url("Y_CVX"),
            "https://wwwn.cdc.gov/Nchs/Data/Nnyfs/Public/2012/DataFiles/Y_CVX.XPT",
        )

    def test_table_loader_uses_resolved_xpt_url(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0]})

        with patch(
            "nhanespy.download.tables.load_xpt_from_url",
            return_value=frame,
        ) as load:
            result = table("DEMO_J", cache_dir="cache")

        self.assertTrue(result.equals(frame))
        load.assert_called_once_with(
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
            cache_dir="cache",
            overwrite=False,
            timeout=60,
            retries=2,
        )

    def test_public_table_loader_is_exported_from_top_level_package(self) -> None:
        self.assertIs(nh.table, table)

    def test_manifest_facade_is_exported_from_top_level_package(self) -> None:
        self.assertIs(nh.manifest, manifest)

    def test_exact_variable_search_is_exported_from_top_level_package(self) -> None:
        self.assertIs(nh.search_public_variable_names, search_public_variable_names)


class ManifestParsingTests(unittest.TestCase):
    """Verify CDC-shaped manifest parsing and filtering."""

    def test_parse_public_table_manifest_tracks_statuses(self) -> None:
        html = (FIXTURES / "public_tables.htm").read_text(encoding="utf-8")

        records = parse_public_table_manifest(html)

        self.assertEqual([record.table for record in records], [
            "DEMO_J",
            "BMX_J",
            "HPVS_J",
            "OLD_J",
        ])
        self.assertEqual(records[0].status, "available")
        self.assertEqual(records[2].status, "restricted")
        self.assertIsNone(records[2].data_url)
        self.assertEqual(records[3].status, "withdrawn")
        self.assertEqual(
            records[0].data_url,
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
        )

    def test_parse_limited_access_manifest_is_metadata_only(self) -> None:
        html = (FIXTURES / "limited_access_tables.htm").read_text(
            encoding="utf-8"
        )

        records = parse_limited_access_table_manifest(html)

        self.assertEqual([record.table for record in records], [
            "HPVS_J",
            "OLD_RDC",
        ])
        self.assertEqual(records[0].component, "LimitedAccess")
        self.assertEqual(records[0].status, "restricted")
        self.assertIsNone(records[0].data_url)
        self.assertEqual(
            records[0].doc_url,
            "https://wwwn.cdc.gov/Nchs/Nhanes/limited_access/HPVS_J.htm",
        )
        self.assertEqual(records[1].status, "withdrawn")

    def test_parse_variable_manifest_extracts_public_variables(self) -> None:
        html = (FIXTURES / "variables.htm").read_text(encoding="utf-8")

        records = parse_variable_manifest(html)

        self.assertEqual(records[1].name, "RIDAGEYR")
        self.assertEqual(records[1].table, "DEMO_J")
        self.assertEqual(records[1].begin_year, 2017)
        self.assertEqual(records[1].end_year, 2018)
        self.assertEqual(records[1].component, "Demographics")


class ManifestCacheApiTests(unittest.TestCase):
    """Verify fixture-backed manifest cache APIs without live network access."""

    def test_limited_access_manifest_url_uses_cdc_limited_component(self) -> None:
        self.assertEqual(
            limited_access_manifest_url(),
            "https://wwwn.cdc.gov/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=LimitedAccess",
        )

    def test_list_public_tables_filters_restricted_and_withdrawn_by_default(
        self,
    ) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "public_tables.htm").read_bytes()
                )
            )

            records = list_public_tables(
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            cached = list_public_tables(
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual([record.table for record in records], ["DEMO_J", "BMX_J"])
        self.assertEqual([record.table for record in cached], ["DEMO_J", "BMX_J"])
        self.assertEqual(opener.call_count, 1)

    def test_list_public_tables_can_include_non_public_statuses(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "public_tables.htm").read_bytes()
                )
            )

            records = list_public_tables(
                cache_dir=tmp,
                include_restricted=True,
                include_withdrawn=True,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(
            [(record.table, record.status) for record in records],
            [
                ("DEMO_J", "available"),
                ("BMX_J", "available"),
                ("HPVS_J", "restricted"),
                ("OLD_J", "withdrawn"),
            ],
        )

    def test_list_limited_access_tables_filters_withdrawn_by_default(
        self,
    ) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "limited_access_tables.htm").read_bytes()
                )
            )

            records = list_limited_access_tables(
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            cached = list_limited_access_tables(
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual([record.table for record in records], ["HPVS_J"])
        self.assertEqual([record.table for record in cached], ["HPVS_J"])
        self.assertIsNone(records[0].data_url)
        self.assertEqual(opener.call_count, 1)
        opener.assert_called_once_with(
            "https://fixture.example/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=LimitedAccess",
            60,
        )

    def test_list_limited_access_tables_can_include_withdrawn(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "limited_access_tables.htm").read_bytes()
                )
            )

            records = list_limited_access_tables(
                cache_dir=tmp,
                include_withdrawn=True,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(
            [(record.table, record.status) for record in records],
            [("HPVS_J", "restricted"), ("OLD_RDC", "withdrawn")],
        )

    def test_manifest_facade_dispatches_supported_manifest_kinds(self) -> None:
        fixtures_by_url = {
            "https://fixture.example/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=Demographics": FIXTURES / "public_tables.htm",
            "https://fixture.example/Nchs/Nhanes/search/variablelist.aspx"
            "?Component=Demographics": FIXTURES / "variables.htm",
            "https://fixture.example/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=LimitedAccess": FIXTURES / "limited_access_tables.htm",
        }

        def opener(url: str, timeout: float) -> FakeResponse:
            self.assertEqual(timeout, 11)
            return FakeResponse(fixtures_by_url[url].read_bytes())

        with workspace_temp_dir() as tmp:
            public = manifest(
                "public",
                component="DEMO",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                timeout=11,
                retries=0,
                opener=opener,
            )
            variables = manifest(
                "variables",
                component="DEMO",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                timeout=11,
                retries=0,
                opener=opener,
            )
            limited = manifest(
                "limited_access",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                timeout=11,
                retries=0,
                opener=opener,
            )

        self.assertEqual([record.table for record in public], ["DEMO_J", "BMX_J"])
        self.assertEqual([record.name for record in variables], [
            "SEQN",
            "RIDAGEYR",
            "BMXBMI",
        ])
        self.assertEqual([record.table for record in limited], ["HPVS_J"])

    def test_manifest_uses_configured_options_when_arguments_are_omitted(
        self,
    ) -> None:
        opener = Mock(
            return_value=FakeResponse(
                (FIXTURES / "limited_access_tables.htm").read_bytes()
            )
        )

        with workspace_temp_dir() as tmp:
            with options_context(
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                timeout=9,
                retries=0,
            ):
                records = manifest("limitedaccess", opener=opener)

        self.assertEqual([record.table for record in records], ["HPVS_J"])
        opener.assert_called_once_with(
            "https://fixture.example/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=LimitedAccess",
            9,
        )

    def test_manifest_rejects_unknown_kind(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown NHANES manifest kind"):
            manifest("unknown")

    def test_search_public_tables_matches_name_and_description(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "public_tables.htm").read_bytes()
                )
            )

            records = search_public_tables(
                "bmx",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual([record.table for record in records], ["BMX_J"])

    def test_public_table_search_supports_year_filter_and_names_only(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "public_tables.htm").read_bytes()
                )
            )

            names = search_public_tables(
                "bmx",
                year_start=2018,
                names_only=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            no_matches = search_public_tables(
                "bmx",
                year_start=2019,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(names, ("BMX_J",))
        self.assertEqual(no_matches, ())

    def test_year_filter_without_listed_years_uses_cycle_definitions(self) -> None:
        html = (
            "<table><tr><th>Doc File</th><th>Data File</th></tr>"
            + "".join(
                f"<tr><td>{name} Doc</td><td>{name} Data</td></tr>"
                for name in ("DEMO_J", "DEMO_L", "P_DEMO", "Y_DEMO")
            )
            + "</table>"
        ).encode()
        for year, expected in (
            (2012, ("Y_DEMO",)),
            (2018, ("DEMO_J", "P_DEMO")),
            (2020, ("P_DEMO",)),
            (2023, ("DEMO_L",)),
            (2024, ()),
        ):
            with self.subTest(year=year), workspace_temp_dir() as tmp:
                names = list_public_tables(
                    year_start=year,
                    year_stop=year,
                    names_only=True,
                    cache_dir=tmp,
                    opener=Mock(return_value=FakeResponse(html)),
                )

                self.assertEqual(names, expected)

    def test_list_public_tables_supports_component_prefix_and_names_only(
        self,
    ) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "public_tables.htm").read_bytes()
                )
            )

            names = list_public_tables(
                component="dem",
                year_start=2017,
                year_stop=2018,
                names_only=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(names, ("BMX_J", "DEMO_J"))
        opener.assert_called_once_with(
            "https://fixture.example/Nchs/Nhanes/search/DataPage.aspx"
            "?Component=Demographics",
            60,
        )

    def test_list_and_search_public_variables_use_variable_manifest(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            variables = list_public_variables(
                component="DEMO",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            age = search_public_variables(
                "age",
                component="DEMO",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual([variable.name for variable in variables], [
            "SEQN",
            "RIDAGEYR",
            "BMXBMI",
        ])
        self.assertEqual([variable.name for variable in age], ["RIDAGEYR"])
        self.assertEqual(opener.call_count, 1)
        opener.assert_called_once_with(
            "https://fixture.example/Nchs/Nhanes/search/variablelist.aspx"
            "?Component=Demographics",
            60,
        )

    def test_search_public_variables_supports_exclude_year_and_table_names(
        self,
    ) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            names = search_public_variables(
                "body",
                component="EXAM",
                year_start=2017,
                year_stop=2018,
                table_names_only=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            excluded = search_public_variables(
                "body",
                exclude_terms="mass",
                component="EXAM",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(names, ("BMX_J",))
        self.assertEqual(excluded, ())

    def test_exact_variable_name_search_matches_r_table_name_default(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            tables = search_public_variable_names(
                "ridageyr",
                component="DEMO",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            records = search_public_variable_names(
                "RIDAGEYR",
                component="DEMO",
                names_only=False,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(tables, ("DEMO_J",))
        self.assertEqual([record.name for record in records], ["RIDAGEYR"])

    def test_exact_variable_name_search_respects_restricted_filter(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            public_only = search_public_variable_names(
                "HPVRES",
                component="LAB",
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )
            with_restricted = search_public_variable_names(
                "HPVRES",
                component="LAB",
                include_restricted=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(public_only, ())
        self.assertEqual(with_restricted, ("HPVS_J",))

    def test_table_variables_filters_one_table(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            variables = public_table_variables(
                "DEMO_J",
                component="DEMO",
                cache_dir=tmp,
                timeout=15,
                retries=0,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual([variable.name for variable in variables], [
            "SEQN",
            "RIDAGEYR",
        ])
        opener.assert_called_once_with(
            "https://fixture.example/Nchs/Nhanes/search/variablelist.aspx"
            "?Component=Demographics",
            15,
        )

    def test_table_variables_supports_names_only(self) -> None:
        with workspace_temp_dir() as tmp:
            opener = Mock(
                return_value=FakeResponse(
                    (FIXTURES / "variables.htm").read_bytes()
                )
            )

            names = public_table_variables(
                "DEMO_J",
                component="DEMO",
                names_only=True,
                cache_dir=tmp,
                source_base_url="https://fixture.example",
                opener=opener,
            )

        self.assertEqual(names, ("SEQN", "RIDAGEYR"))


if __name__ == "__main__":
    unittest.main()
