"""Manifest parsing on rows copied from CDC's real data listings."""

from __future__ import annotations

import io
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

from nhanespy.download import (
    NHANESDownloadError,
    PublicTable,
    cache_warmup_plan,
    download_xpt_file,
    list_public_tables,
    parse_public_table_manifest,
    search_public_tables,
    table_document_url,
    table_file_url,
)
from nhanespy.download.client import _SPECIAL_DATA_FILES

LISTINGS = Path(__file__).parent / "fixtures" / "manifests" / "live_2026_12"
PUBLIC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"


def _records(listing: str) -> dict[str, PublicTable]:
    html = (LISTINGS / f"{listing}.htm").read_text(encoding="utf-8")
    return {record.table: record for record in parse_public_table_manifest(html)}


@pytest.fixture
def opener() -> Mock:
    """Serve the listing fixture that matches the requested component."""

    def open_listing(url: str, timeout: float) -> io.BytesIO:
        component = parse_qs(urlparse(url).query).get("Component", ["all"])[0]
        return io.BytesIO((LISTINGS / f"{component}.htm").read_bytes())

    return Mock(side_effect=open_listing)


@pytest.mark.parametrize(
    ("table_name", "data_url"),
    [
        ("RXQ_DRUG", f"{PUBLIC}/1988/DataFiles/RXQ_DRUG.XPT"),
        ("PAXRAW_C", f"{PUBLIC}/2003/DataFiles/PAXRAW_C.zip"),
        ("SPXRAW_E", f"{PUBLIC}/2007/DataFiles/SPXRAW_E.zip"),
        ("PAX80_G", "https://ftp.cdc.gov/pub/pax_g"),
        ("PAXLUX_H", "https://ftp.cdc.gov/pub/paxlux_h"),
        (
            "PAXMIN_G",
            "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_G.xpt",
        ),
    ],
)
def test_data_url_comes_from_the_listing_link(table_name: str, data_url: str) -> None:
    record = _records("all")[table_name]

    assert record.data_url == data_url
    assert record.doc_url == table_document_url(table_name)


def test_listed_url_differing_only_in_case_matches_table_file_url() -> None:
    # CDC links to DEMO_J.xpt; a second spelling would mean a second cache file.
    record = _records("all")["DEMO_J"]

    assert record.data_url == table_file_url("DEMO_J")


def test_rows_without_a_file_link_use_the_url_built_from_the_name() -> None:
    records = _records("all")

    # VID_B links to a redirect page (analyticalnote.aspx), SSEVD_A to nothing.
    assert records["VID_B"].data_url == table_file_url("VID_B")
    assert records["VID_B"].doc_url == table_document_url("VID_B")
    assert records["SSEVD_A"].status == "withdrawn"
    assert records["SSEVD_A"].data_url == table_file_url("SSEVD_A")


@pytest.mark.parametrize("listing", ["all", "Examination", "Laboratory"])
def test_all_years_rows_are_skipped(listing: str) -> None:
    html = (LISTINGS / f"{listing}.htm").read_text(encoding="utf-8")
    assert "All Years Doc" in html

    assert not [name for name in _records(listing) if "YEARS" in name]


def test_component_listing_supplies_descriptions() -> None:
    questionnaire = _records("Questionnaire")

    assert questionnaire["FSQ_E"].description == "Food Security"
    assert all(record.description for record in questionnaire.values())
    assert all(record.description is None for record in _records("all").values())


def test_search_without_component_matches_descriptions(
    opener: Mock, tmp_path: Path
) -> None:
    for _ in range(2):
        names = search_public_tables(
            "food security", names_only=True, cache_dir=tmp_path, opener=opener
        )
        assert names == ("FSQ", "FSQ_E")

    # One request per component, and none for the repeated search.
    assert opener.call_count == 5


def test_search_by_component_reads_one_listing(opener: Mock, tmp_path: Path) -> None:
    records = search_public_tables(
        "food security", component="Q", cache_dir=tmp_path, opener=opener
    )

    assert [record.table for record in records] == ["FSQ", "FSQ_E"]
    assert opener.call_count == 1


def test_component_listings_cover_the_full_listing(
    opener: Mock, tmp_path: Path
) -> None:
    options = {
        "names_only": True,
        "include_withdrawn": True,
        "cache_dir": tmp_path,
        "opener": opener,
    }

    assert search_public_tables("", **options) == list_public_tables(**options)


def _not_found(url: str, timeout: float) -> io.BytesIO:
    raise HTTPError(url, 404, "Not Found", Message(), io.BytesIO())


def test_special_data_files_match_the_listing() -> None:
    records = _records("all")

    assert {name: url for name, (_, url) in _SPECIAL_DATA_FILES.items()} == {
        name: record.data_url
        for name, record in records.items()
        if record.data_url != table_file_url(name)
    }


@pytest.mark.parametrize("table_name", sorted(_SPECIAL_DATA_FILES))
def test_missing_xpt_error_says_what_cdc_publishes(
    table_name: str, tmp_path: Path
) -> None:
    what, where = _SPECIAL_DATA_FILES[table_name]

    with pytest.raises(NHANESDownloadError) as caught:
        download_xpt_file(
            table_file_url(table_name), cache_dir=tmp_path, opener=_not_found
        )

    message = str(caught.value)
    assert f"CDC publishes {table_name} as {what}" in message
    assert message.endswith(where)
    assert "may not have published" not in message


@pytest.mark.parametrize(
    ("table_name", "what"),
    [
        ("PAXRAW_C", "a ZIP archive"),
        ("PAX80_G", "a folder on CDC's FTP host"),
        ("PAXMIN_G", "an XPT file of 7.6 GB"),
        ("PAXMIN_H", "an XPT file of 8.7 GB"),
    ],
)
def test_unloadable_links_are_refused_before_download(
    table_name: str, what: str, tmp_path: Path
) -> None:
    record = _records("all")[table_name]
    opener: Callable[[str, float], io.BytesIO] = Mock()

    with pytest.raises(NHANESDownloadError, match=what) as caught:
        download_xpt_file(str(record.data_url), cache_dir=tmp_path, opener=opener)
    assert str(record.data_url) in str(caught.value)
    opener.assert_not_called()

    plan = cache_warmup_plan(
        [table_name], cache_dir=tmp_path, resolver=lambda name: record
    )
    assert plan.loc[0, "status"] == "error"
    assert plan.loc[0, "action"] == "none"
    assert plan.loc[0, "url"] == record.data_url
    assert what in plan.loc[0, "error"]


def test_unknown_files_in_the_large_data_folder_are_refused(tmp_path: Path) -> None:
    url = "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_Z.xpt"
    opener = Mock()

    with pytest.raises(NHANESDownloadError, match="a multi-gigabyte XPT file"):
        download_xpt_file(url, cache_dir=tmp_path, opener=opener)
    opener.assert_not_called()
