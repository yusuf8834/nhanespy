"""Tests for apply_special_codes_by_source on cross-cycle build results."""

from __future__ import annotations

import shutil
import unittest
import warnings
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from nhanespy.cleaning import apply_special_codes_by_source
from nhanespy.cycles import select_cycles
from nhanespy.dataset import (
    CrossCycleBuildResult,
    SharedColumnWarning,
    build_cross_cycle_participant_table,
)
from nhanespy.mapping import SourceTableMapping
from nhanespy.metadata import MetadataNotFoundError, parse_codebook_html

DOC_FIXTURES = Path(__file__).parent / "fixtures" / "docs"
FIXTURE_TABLES = ("MCQ_H", "MCQ_I", "P_DEMO", "P_MCQ", "P_RHQ")
CYCLE_COLUMNS = (
    "SEQN",
    "nhanes_cycle_id",
    "nhanes_cycle_label",
    "nhanes_cycle_start_year",
    "nhanes_cycle_end_year",
)


def parsed_fixture(table_name: str):
    """Parse one CDC codebook excerpt from ``tests/fixtures/docs``."""

    path = DOC_FIXTURES / f"{table_name}.htm"
    return parse_codebook_html(path.read_text(encoding="utf-8"), table_name=table_name)


def fixture_codebooks() -> dict[str, object]:
    return {name: parsed_fixture(name) for name in FIXTURE_TABLES}


def build_result() -> CrossCycleBuildResult:
    """Three cycles in which MCQ206 and RHD018 need cycle-specific codebooks.

    MCQ206 codes refused/don't know as 777/999 in MCQ_H (2013-2014) and as
    77777/99999 in MCQ_I (2015-2016). RHD018 is in both P_MCQ and P_RHQ.
    """

    tables = {
        "MCQ_H": pd.DataFrame(
            {
                "SEQN": [1.0, 2.0, 3.0, 4.0],
                "MCQ206": [10.0, 777.0, 999.0, 99999.0],
                "MCQ300C": [1.0, 2.0, 7.0, 9.0],
            }
        ),
        "MCQ_I": pd.DataFrame(
            {
                "SEQN": [5.0, 6.0, 7.0, 8.0],
                "MCQ206": [10.0, 777.0, 77777.0, 99999.0],
                "MCQ300C": [9.0, 1.0, 2.0, np.nan],
            }
        ),
        "P_DEMO": pd.DataFrame(
            {
                "SEQN": [9.0, 10.0, 11.0],
                "RIDAGEYR": [80.0, 45.0, 12.0],
                "RIDRETH3": [7.0, 3.0, 6.0],
            }
        ),
        "P_MCQ": pd.DataFrame(
            {
                "SEQN": [9.0, 10.0, 11.0],
                "MCQ300C": [7.0, 1.0, np.nan],
                "RHD018": [np.nan, np.nan, 9999.0],
            }
        ),
        "P_RHQ": pd.DataFrame({"SEQN": [11.0], "RHD018": [7777.0]}),
    }
    mappings = [
        SourceTableMapping(source_family="MCQ", cycle="2013-2014"),
        SourceTableMapping(source_family="MCQ", cycle="2015-2016"),
        SourceTableMapping(source_family="DEMO", cycle="2017-2020"),
        SourceTableMapping(source_family="MCQ", cycle="2017-2020"),
        SourceTableMapping(source_family="RHQ", cycle="2017-2020"),
    ]
    with warnings.catch_warnings():
        # RHD018 is in P_MCQ and P_RHQ on purpose.
        warnings.simplefilter("ignore", SharedColumnWarning)
        return build_cross_cycle_participant_table(mappings, table_loader=tables)


def by_seqn(frame: pd.DataFrame, column: str) -> dict[float, object]:
    return {
        seqn: (None if pd.isna(value) else value)
        for seqn, value in zip(frame["SEQN"], frame[column], strict=True)
    }


class ApplySpecialCodesBySourceTests(unittest.TestCase):
    """Each cycle's rows are cleaned with that cycle's table codebook."""

    def test_codes_follow_each_cycles_codebook(self) -> None:
        result = build_result()

        cleaned = apply_special_codes_by_source(result, codebooks=fixture_codebooks())

        # MCQ_H: 777/999 are codes, 99999 is not; MCQ_I: the reverse.
        self.assertEqual(
            {k: v for k, v in by_seqn(cleaned, "MCQ206").items() if k <= 8},
            {
                1.0: 10.0, 2.0: None, 3.0: None, 4.0: 99999.0,
                5.0: 10.0, 6.0: 777.0, 7.0: None, 8.0: None,
            },
        )
        self.assertEqual(
            by_seqn(cleaned, "MCQ300C"),
            {
                1.0: 1.0, 2.0: 2.0, 3.0: None, 4.0: None, 5.0: None, 6.0: 1.0,
                7.0: 2.0, 8.0: None, 9.0: None, 10.0: 1.0, 11.0: None,
            },
        )
        # Real categories stay.
        self.assertEqual(by_seqn(cleaned, "RIDRETH3")[9.0], 7.0)
        self.assertEqual(by_seqn(cleaned, "RIDAGEYR")[9.0], 80.0)
        # Each table's copy of a shared variable uses its own table's codebook.
        self.assertEqual(by_seqn(cleaned, "RHD018__MCQ")[11.0], None)
        self.assertEqual(by_seqn(cleaned, "RHD018__RHQ")[11.0], None)

    def test_values_stay_numeric_and_provenance_columns_are_untouched(self) -> None:
        result = build_result()
        original = result.data.copy()

        cleaned = apply_special_codes_by_source(result, codebooks=fixture_codebooks())

        pd.testing.assert_frame_equal(result.data, original)
        self.assertEqual(cleaned.columns.tolist(), original.columns.tolist())
        pd.testing.assert_series_equal(cleaned.dtypes, original.dtypes)
        for column in CYCLE_COLUMNS:
            pd.testing.assert_series_equal(cleaned[column], original[column])

    def test_report_has_one_row_per_cycle_table_and_variable(self) -> None:
        cleaned, report = apply_special_codes_by_source(
            build_result(),
            codebooks=fixture_codebooks(),
            return_report=True,
        )

        self.assertEqual(
            report.columns.tolist(),
            [
                "cycle_id", "table", "variable", "source_variable", "action",
                "source", "codes", "meaning", "converted_count", "missing_after",
            ],
        )
        rows = {
            (row["cycle_id"], row["table"], row["variable"]): row
            for row in report.to_dict("records")
        }
        self.assertEqual(rows[("2013-2014", "MCQ_H", "MCQ206")]["codes"], [777, 999])
        self.assertEqual(
            rows[("2015-2016", "MCQ_I", "MCQ206")]["codes"], [77777, 99999]
        )
        self.assertEqual(rows[("2013-2014", "MCQ_H", "MCQ206")]["converted_count"], 2)
        self.assertEqual(rows[("2015-2016", "MCQ_I", "MCQ300C")]["converted_count"], 1)
        # missing_after counts the cycle's rows only (one NaN + one code).
        self.assertEqual(rows[("2015-2016", "MCQ_I", "MCQ300C")]["missing_after"], 2)
        suffixed = rows[("prepandemic-2017-2020", "P_RHQ", "RHD018__RHQ")]
        self.assertEqual(suffixed["source_variable"], "RHD018")
        self.assertEqual(suffixed["converted_count"], 1)
        self.assertNotIn("RIDRETH3", set(report["variable"]))
        per_table = report.groupby(["cycle_id", "table"])["converted_count"].sum()
        self.assertEqual(per_table.loc[("2013-2014", "MCQ_H")], 4)
        self.assertEqual(int(report["converted_count"].sum()), int(
            cleaned.isna().sum().sum() - build_result().data.isna().sum().sum()
        ))

    def test_accepts_data_plus_sources_and_filtered_rows(self) -> None:
        result = build_result()
        subset = select_cycles(result.data, "2015-2016")

        cleaned = apply_special_codes_by_source(
            subset,
            result.sources,
            codebooks={"MCQ_I": parsed_fixture("MCQ_I")},
        )

        self.assertEqual(
            by_seqn(cleaned, "MCQ206"), {5.0: 10.0, 6.0: 777.0, 7.0: None, 8.0: None}
        )
        with self.assertRaises(TypeError):
            apply_special_codes_by_source(result.data)

    def test_sources_read_back_from_parquet_still_work(self) -> None:
        # A parquet round trip turns the tuples into numpy arrays.
        result = build_result()
        sources = result.sources.copy()
        for name in ("columns", "source_columns"):
            sources[name] = [np.array(value, dtype=object) for value in sources[name]]

        cleaned = apply_special_codes_by_source(
            result.data, sources, codebooks=fixture_codebooks()
        )

        self.assertEqual(by_seqn(cleaned, "RHD018__RHQ")[11.0], None)
        self.assertEqual(by_seqn(cleaned, "MCQ206")[7.0], None)

    def test_cycle_label_column_also_identifies_rows(self) -> None:
        result = build_result()
        data = result.data.drop(columns="nhanes_cycle_id")

        cleaned = apply_special_codes_by_source(
            data,
            result.sources,
            codebooks=fixture_codebooks(),
            cycle_column="nhanes_cycle_label",
        )

        self.assertEqual(by_seqn(cleaned, "MCQ206")[2.0], None)
        self.assertEqual(by_seqn(cleaned, "MCQ206")[7.0], None)

    def test_codebooks_are_fetched_once_per_table_through_the_docs_cache(
        self,
    ) -> None:
        root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        requested: list[str] = []

        def opener(url: str, timeout: float) -> _FakeResponse:
            del timeout
            requested.append(Path(url).name)
            return _FakeResponse((DOC_FIXTURES / Path(url).name).read_bytes())

        cleaned = apply_special_codes_by_source(
            build_result(),
            cache_dir=root,
            source_base_url="https://fixture.example",
            opener=opener,
        )

        self.assertEqual(sorted(requested), [f"{name}.htm" for name in FIXTURE_TABLES])
        self.assertEqual(by_seqn(cleaned, "MCQ206")[3.0], None)

    def test_unpublished_tables_need_no_codebook(self) -> None:
        tables = {
            "MCQ_I": pd.DataFrame({"SEQN": [1.0], "MCQ300C": [9.0]}),
            "P_MCQ": pd.DataFrame({"SEQN": [2.0], "MCQ300C": [7.0]}),
            "P_RHQ": pd.DataFrame({"SEQN": [2.0], "RHD018": [9999.0]}),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = build_cross_cycle_participant_table(
                cycles=["2015-2016", "2017-2020"],
                source_families=["MCQ", "RHQ"],
                table_loader=tables,
                published_tables=("MCQ_I", "P_MCQ", "P_RHQ"),
            )
        unavailable = result.diagnostics.query("status == 'table_unavailable'")
        self.assertEqual(unavailable["source_table"].tolist(), ["RHQ_I"])

        def opener(url: str, timeout: float) -> _FakeResponse:
            raise AssertionError(f"unexpected codebook fetch: {url}")

        cleaned = apply_special_codes_by_source(
            result,
            codebooks={name: parsed_fixture(name) for name in tables},
            opener=opener,
        )

        self.assertTrue(cleaned[["MCQ300C", "RHD018"]].isna().all().all())


class DtypeTests(unittest.TestCase):
    """A column cleaned in some cycles only keeps one non-object dtype."""

    def _frame_and_sources(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = pd.DataFrame(
            {
                "SEQN": [1, 2, 3, 4],
                "MCQ300C": [1, 9, 9, 2],
                "MCQ206": pd.array([10, 999, 999, None], dtype="Int64"),
                "nhanes_cycle_id": ["2013-2014", "2013-2014", "2015-2016", "2015-2016"],
            }
        )
        sources = pd.DataFrame(
            {
                "cycle_id": ["2013-2014"],
                "table": ["MCQ_H"],
                "columns": [("MCQ300C", "MCQ206")],
            }
        )
        return data, sources

    def test_int_column_becomes_float_and_nullable_stays_nullable(self) -> None:
        data, sources = self._frame_and_sources()

        cleaned = apply_special_codes_by_source(
            data, sources, codebooks={"MCQ_H": parsed_fixture("MCQ_H")}
        )

        self.assertEqual(cleaned["MCQ300C"].dtype, "float64")
        self.assertEqual(
            cleaned["MCQ300C"].isna().tolist(), [False, True, False, False]
        )
        self.assertEqual(cleaned["MCQ206"].dtype, "Int64")
        self.assertEqual(cleaned["MCQ206"].isna().tolist(), [False, True, False, True])
        self.assertEqual(cleaned["SEQN"].dtype, "int64")


class FailureTests(unittest.TestCase):
    """Codebook failures and unknown columns are never silent."""

    def test_failed_codebook_raises_by_default(self) -> None:
        def opener(url: str, timeout: float) -> _FakeResponse:
            raise OSError(f"offline: {url}")

        root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        codebooks = fixture_codebooks()
        del codebooks["MCQ_I"]

        with self.assertRaisesRegex(ValueError, "codebook for table MCQ_I"):
            apply_special_codes_by_source(
                build_result(),
                codebooks=codebooks,
                cache_dir=root,
                source_base_url="https://fixture.example",
                opener=opener,
                retries=0,
            )

    def test_errors_warn_skips_the_table_and_reports_it(self) -> None:
        codebooks = fixture_codebooks()
        codebooks["MCQ_I"] = parse_codebook_html(
            "<html><body><p>Page not found</p></body></html>", table_name="MCQ_I"
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cleaned, report = apply_special_codes_by_source(
                build_result(),
                codebooks=codebooks,
                errors="warn",
                return_report=True,
            )

        messages = [str(w.message) for w in caught]
        self.assertTrue(any("MCQ_I (2015-2016)" in m for m in messages), messages)
        # MCQ_I rows are unchanged; other cycles are cleaned.
        self.assertEqual(by_seqn(cleaned, "MCQ206")[7.0], 77777.0)
        self.assertEqual(by_seqn(cleaned, "MCQ206")[2.0], None)
        skipped = report.loc[report["action"].eq("skipped")]
        self.assertEqual(skipped[["cycle_id", "table"]].values.tolist(),
                         [["2015-2016", "MCQ_I"]])
        with self.assertRaisesRegex(ValueError, "no variable sections"):
            apply_special_codes_by_source(build_result(), codebooks=codebooks)

    def test_unknown_columns_warn_raise_or_ignore(self) -> None:
        data = pd.DataFrame(
            {
                "SEQN": [1],
                "MCQ300C": [9],
                "MCQ999": [9],
                "nhanes_cycle_id": ["2013-2014"],
            }
        )
        sources = pd.DataFrame(
            {"cycle_id": ["2013-2014"], "table": ["MCQ_H"],
             "columns": [("MCQ300C", "MCQ999")]}
        )
        codebooks = {"MCQ_H": parsed_fixture("MCQ_H")}

        with self.assertWarnsRegex(UserWarning, r"MCQ_H\.MCQ999"):
            cleaned = apply_special_codes_by_source(data, sources, codebooks=codebooks)
        self.assertEqual(cleaned["MCQ999"].tolist(), [9])
        self.assertTrue(cleaned["MCQ300C"].isna().all())
        with self.assertRaises(MetadataNotFoundError):
            apply_special_codes_by_source(
                data, sources, codebooks=codebooks, unknown="raise"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            apply_special_codes_by_source(
                data, sources, codebooks=codebooks, unknown="ignore"
            )

    def test_sources_without_columns_and_bad_options_raise(self) -> None:
        result = build_result()
        old_sources = result.sources.drop(columns=["columns", "source_columns"])

        with self.assertRaisesRegex(ValueError, "columns"):
            apply_special_codes_by_source(result.data, old_sources)
        with self.assertRaisesRegex(ValueError, "Cycle column"):
            apply_special_codes_by_source(
                result.data.drop(columns="nhanes_cycle_id"), result.sources
            )
        with self.assertRaises(ValueError):
            apply_special_codes_by_source(result, errors="ignore")
        with self.assertRaises(ValueError):
            apply_special_codes_by_source(result, unknown="silent")


class _FakeResponse:
    """Small context-manager response for mocked documentation downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.status = 200

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


if __name__ == "__main__":
    unittest.main()
