"""Tests for high-level NHANES table summary helpers."""

from __future__ import annotations

import unittest

import pandas as pd

import nhanespy as nh
from nhanespy.download import table_summary
from nhanespy.metadata import parse_codebook_html

CODEBOOK_HTML = """
<html>
  <body>
    <h1>Demographic Variables and Sample Weights</h1>
    <h3>SEQN - Respondent sequence number</h3>
    <h3>RIAGENDR - Gender</h3>
    <dl>
      <dt>SAS Label</dt><dd>Gender</dd>
      <dt>English Text</dt><dd>Gender of the participant.</dd>
    </dl>
    <table>
      <tr><th>Code or Value</th><th>Value Description</th></tr>
      <tr><td>1</td><td>Male</td></tr>
      <tr><td>2</td><td>Female</td></tr>
      <tr><td>.</td><td>Missing</td></tr>
    </table>
  </body>
</html>
"""


class TableSummaryTests(unittest.TestCase):
    """Verify R nhanesTableSummary-like table summaries."""

    def test_data_only_summary_reports_shape_missingness_and_dtype(self) -> None:
        frame = pd.DataFrame({"SEQN": [1, 2], "RIAGENDR": [1, None]})

        summary = table_summary("DEMO_J", use="data", data=frame)

        self.assertEqual(summary["table"].unique().tolist(), ["DEMO_J"])
        self.assertEqual(summary["variable"].tolist(), ["SEQN", "RIAGENDR"])
        self.assertEqual(summary["row_count"].tolist(), [2, 2])
        self.assertEqual(summary["missing_count"].tolist(), [0, 1])
        self.assertEqual(summary["data_status"].unique().tolist(), ["provided"])
        self.assertEqual(summary["codebook_status"].unique().tolist(), [
            "not_requested"
        ])

    def test_codebook_only_summary_reports_variable_metadata(self) -> None:
        parsed = parse_codebook_html(
            CODEBOOK_HTML,
            table_name="DEMO_J",
            source_url="https://fixture.example/DEMO_J.htm",
            cache_path="cache/DEMO_J.htm",
        )

        summary = table_summary(
            "DEMO_J",
            use="codebook",
            codebook_source=parsed,
        )

        gender = summary[summary["variable"] == "RIAGENDR"].iloc[0]
        self.assertFalse(gender["in_data"])
        self.assertTrue(gender["in_codebook"])
        self.assertEqual(gender["sas_label"], "Gender")
        self.assertEqual(gender["code_row_count"], 3)
        self.assertEqual(gender["source_url"], "https://fixture.example/DEMO_J.htm")

    def test_both_summary_merges_data_and_codebook_variables(self) -> None:
        frame = pd.DataFrame({"SEQN": [1, 2], "RIAGENDR": [1, 2], "EXTRA": [5, 6]})
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")

        summary = table_summary(
            "DEMO_J",
            use="both",
            data=frame,
            codebook_source=parsed,
        )

        self.assertEqual(summary["variable"].tolist(), ["SEQN", "RIAGENDR", "EXTRA"])
        extra = summary[summary["variable"] == "EXTRA"].iloc[0]
        self.assertTrue(extra["in_data"])
        self.assertFalse(extra["in_codebook"])

    def test_summary_records_data_loader_error_when_ignored(self) -> None:
        def bad_loader(*args: object, **kwargs: object) -> pd.DataFrame:
            del args, kwargs
            raise RuntimeError("no data")

        summary = table_summary("DEMO_J", use="data", data_loader=bad_loader)

        self.assertEqual(summary.loc[0, "data_status"], "error")
        self.assertIn("no data", summary.loc[0, "data_error"])

    def test_summary_can_raise_data_loader_error(self) -> None:
        def bad_loader(*args: object, **kwargs: object) -> pd.DataFrame:
            del args, kwargs
            raise RuntimeError("no data")

        with self.assertRaisesRegex(RuntimeError, "no data"):
            table_summary(
                "DEMO_J",
                use="data",
                data_loader=bad_loader,
                errors="raise",
            )

    def test_invalid_use_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "use must be"):
            table_summary("DEMO_J", use="unknown", data=pd.DataFrame())

    def test_top_level_table_summary_export(self) -> None:
        self.assertIs(nh.table_summary, table_summary)


if __name__ == "__main__":
    unittest.main()
