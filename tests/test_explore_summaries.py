"""Tests for experimental NHANES exploration summaries."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.cleaning import SpecialCodeRule
from nhanespy.explore import (
    missingness_summary,
    numeric_distribution_summary,
    special_code_summary,
    value_counts_summary,
)
from nhanespy.metadata import parse_codebook_html

CODEBOOK_HTML = """
<html>
  <body>
    <h1>Demo table</h1>
    <h3>RIAGENDR - Gender</h3>
    <table>
      <tr><th>Code or Value</th><th>Value Description</th></tr>
      <tr><td>1</td><td>Male</td></tr>
      <tr><td>2</td><td>Female</td></tr>
      <tr><td>7</td><td>Refused</td></tr>
      <tr><td>9</td><td>Don't know</td></tr>
    </table>
  </body>
</html>
"""


class MissingnessSummaryTests(unittest.TestCase):
    """Verify dataframe-first missingness summaries."""

    def test_missingness_summary_reports_counts_and_preserves_input(self) -> None:
        frame = pd.DataFrame(
            {
                "SEQN": [1, 2, 3],
                "BMXBMI": [25.1, None, 31.2],
                "ALLMISS": [pd.NA, pd.NA, pd.NA],
            }
        )
        original = frame.copy(deep=True)

        summary = missingness_summary(frame, columns=["BMXBMI", "ALLMISS"])

        self.assertEqual(summary["variable"].tolist(), ["BMXBMI", "ALLMISS"])
        self.assertEqual(summary["row_count"].tolist(), [3, 3])
        self.assertEqual(summary["missing_count"].tolist(), [1, 3])
        self.assertEqual(summary["non_missing_count"].tolist(), [2, 0])
        self.assertAlmostEqual(summary.loc[0, "missing_percent"], 33.3333333333)
        pd.testing.assert_frame_equal(frame, original)

    def test_missingness_summary_groups_by_cycle(self) -> None:
        frame = pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2017-2018", "2021-2023"],
                "RIDAGEYR": [30, None, 44],
            }
        )

        summary = missingness_summary(
            frame,
            columns="RIDAGEYR",
            groupby="nhanes_cycle_id",
        )

        self.assertEqual(summary["nhanes_cycle_id"].tolist(), [
            "2017-2018",
            "2021-2023",
        ])
        self.assertEqual(summary["row_count"].tolist(), [2, 1])
        self.assertEqual(summary["missing_count"].tolist(), [1, 0])

    def test_missingness_summary_empty_frame_can_return_zero_count_rows(self) -> None:
        frame = pd.DataFrame(columns=["SEQN", "RIDAGEYR"])

        summary = missingness_summary(frame)

        self.assertEqual(summary["variable"].tolist(), ["SEQN", "RIDAGEYR"])
        self.assertEqual(summary["row_count"].tolist(), [0, 0])
        self.assertEqual(summary["missing_percent"].tolist(), [0.0, 0.0])

    def test_missingness_summary_can_return_empty_schema_for_empty_frames(self) -> None:
        frame = pd.DataFrame(columns=["SEQN", "RIDAGEYR"])

        summary = missingness_summary(frame, include_empty=False)

        self.assertTrue(summary.empty)
        self.assertEqual(summary.columns.tolist(), [
            "variable",
            "row_count",
            "missing_count",
            "non_missing_count",
            "missing_percent",
            "dtype",
        ])

    def test_missingness_summary_raises_for_unknown_columns(self) -> None:
        frame = pd.DataFrame({"SEQN": [1]})

        with self.assertRaisesRegex(KeyError, "RIDAGEYR"):
            missingness_summary(frame, columns="RIDAGEYR")


class SpecialCodeSummaryTests(unittest.TestCase):
    """Verify special-code summaries audit raw values without mutation."""

    def test_special_code_summary_accepts_rules_and_preserves_input(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 7, 9, pd.NA]})
        rules = [
            SpecialCodeRule(
                "RIAGENDR",
                [7, 9],
                meaning="Refused or don't know",
            )
        ]

        summary = special_code_summary(frame, rules)

        self.assertEqual(summary["variable"].tolist(), ["RIAGENDR", "RIAGENDR"])
        self.assertEqual(summary["code"].tolist(), [7, 9])
        self.assertEqual(summary["match_count"].tolist(), [1, 1])
        self.assertEqual(summary["match_percent"].tolist(), [25.0, 25.0])
        self.assertEqual(frame["RIAGENDR"].tolist()[0:3], [1, 7, 9])
        self.assertTrue(pd.isna(frame["RIAGENDR"].iloc[3]))

    def test_special_code_summary_accepts_mapping_rules(self) -> None:
        frame = pd.DataFrame({"ALQ130": [1, 777, 999]})

        summary = special_code_summary(frame, {"ALQ130": [777, 999]})

        self.assertEqual(summary["code"].tolist(), [777, 999])
        self.assertEqual(summary["source"].tolist(), ["explicit", "explicit"])
        self.assertEqual(summary["match_count"].tolist(), [1, 1])

    def test_special_code_summary_accepts_parsed_codebook(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 7, 9]})
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")

        summary = special_code_summary(frame, parsed)

        self.assertEqual(summary["code"].tolist(), [7, 9])
        self.assertEqual(summary["meaning"].tolist(), ["Refused", "Don't know"])
        self.assertEqual(summary["match_count"].tolist(), [1, 1])
        self.assertEqual(summary["source"].tolist(), ["codebook", "codebook"])

    def test_special_code_summary_accepts_translation_dataframe(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 7, 7]})
        lookup = pd.DataFrame(
            {
                "variable": ["RIAGENDR", "RIAGENDR"],
                "code": ["1", "7"],
                "label": ["Male", "Refused"],
                "is_missing": [False, True],
                "action": [None, "missing"],
            }
        )

        summary = special_code_summary(frame, lookup)

        self.assertEqual(summary["code"].tolist(), ["7"])
        self.assertEqual(summary["match_count"].tolist(), [2])
        self.assertAlmostEqual(summary.loc[0, "match_percent"], 66.6666666666)

    def test_special_code_summary_groups_by_cycle(self) -> None:
        frame = pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2017-2018", "2021-2023"],
                "RIAGENDR": [7, 1, 7],
            }
        )

        summary = special_code_summary(
            frame,
            {"RIAGENDR": [7]},
            groupby="nhanes_cycle_id",
        )

        self.assertEqual(summary["nhanes_cycle_id"].tolist(), [
            "2017-2018",
            "2021-2023",
        ])
        self.assertEqual(summary["match_count"].tolist(), [1, 1])
        self.assertEqual(summary["match_percent"].tolist(), [50.0, 100.0])

    def test_special_code_summary_raises_for_unknown_requested_columns(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1]})

        with self.assertRaisesRegex(KeyError, "RIDAGEYR"):
            special_code_summary(frame, {"RIAGENDR": [7]}, columns="RIDAGEYR")


class ValueCountsSummaryTests(unittest.TestCase):
    """Verify deterministic categorical and discrete value summaries."""

    def test_value_counts_summary_reports_counts_missing_and_labels(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 1, 2, pd.NA]})

        summary = value_counts_summary(
            frame,
            columns="RIAGENDR",
            labels={"RIAGENDR": {1: "Male", 2: "Female"}},
        )

        self.assertEqual(summary["variable"].tolist(), [
            "RIAGENDR",
            "RIAGENDR",
            "RIAGENDR",
        ])
        self.assertEqual(summary["value"].tolist()[:2], [1, 2])
        self.assertEqual(summary["label"].tolist()[:2], ["Male", "Female"])
        self.assertEqual(summary["count"].tolist(), [2, 1, 1])
        self.assertEqual(summary["rank"].tolist()[:2], [1, 2])
        self.assertEqual(summary["is_missing"].tolist(), [False, False, True])
        self.assertAlmostEqual(summary.loc[0, "percent"], 50.0)

    def test_value_counts_summary_uses_deterministic_top_n(self) -> None:
        frame = pd.DataFrame({"VAR": ["b", "a", "c", "b", "a", "d"]})

        summary = value_counts_summary(frame, columns="VAR", max_values=2)

        self.assertEqual(summary["value"].tolist(), ["a", "b"])
        self.assertEqual(summary["count"].tolist(), [2, 2])
        self.assertEqual(summary["truncated"].tolist(), [True, True])

    def test_value_counts_summary_can_exclude_missing_rows(self) -> None:
        frame = pd.DataFrame({"VAR": ["a", None]})

        summary = value_counts_summary(
            frame,
            columns="VAR",
            include_missing=False,
        )

        self.assertEqual(summary["value"].tolist(), ["a"])
        self.assertEqual(summary["is_missing"].tolist(), [False])

    def test_value_counts_summary_groups_by_cycle(self) -> None:
        frame = pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2017-2018", "2021-2023"],
                "RIAGENDR": [1, 2, 1],
            }
        )

        summary = value_counts_summary(
            frame,
            columns="RIAGENDR",
            groupby="nhanes_cycle_id",
        )

        self.assertEqual(summary["nhanes_cycle_id"].tolist(), [
            "2017-2018",
            "2017-2018",
            "2021-2023",
        ])
        self.assertEqual(summary["value"].tolist(), [1, 2, 1])
        self.assertEqual(summary["percent"].tolist(), [50.0, 50.0, 100.0])

    def test_value_counts_summary_accepts_label_dataframe(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2]})
        labels = pd.DataFrame(
            {
                "variable": ["RIAGENDR", "RIAGENDR"],
                "code": ["1", "2"],
                "label": ["Male", "Female"],
            }
        )

        summary = value_counts_summary(frame, columns="RIAGENDR", labels=labels)

        self.assertEqual(summary["label"].tolist(), ["Male", "Female"])

    def test_value_counts_summary_raises_for_invalid_max_values(self) -> None:
        frame = pd.DataFrame({"VAR": ["a"]})

        with self.assertRaisesRegex(ValueError, "max_values"):
            value_counts_summary(frame, columns="VAR", max_values=0)


class NumericDistributionSummaryTests(unittest.TestCase):
    """Verify numeric distribution summaries."""

    def test_numeric_distribution_summary_reports_statistics(self) -> None:
        frame = pd.DataFrame({"BMXBMI": [20.0, 25.0, 30.0, None]})

        summary = numeric_distribution_summary(frame, columns="BMXBMI")

        self.assertEqual(summary["variable"].tolist(), ["BMXBMI"])
        self.assertEqual(summary.loc[0, "count"], 3)
        self.assertEqual(summary.loc[0, "missing_count"], 1)
        self.assertEqual(summary.loc[0, "mean"], 25.0)
        self.assertEqual(summary.loc[0, "min"], 20.0)
        self.assertEqual(summary.loc[0, "q25"], 22.5)
        self.assertEqual(summary.loc[0, "q50"], 25.0)
        self.assertEqual(summary.loc[0, "q75"], 27.5)
        self.assertEqual(summary.loc[0, "max"], 30.0)

    def test_numeric_distribution_summary_selects_numeric_columns(self) -> None:
        frame = pd.DataFrame(
            {
                "SEQN": pd.Series([1, 2, 3], dtype="Int64"),
                "RIDAGEYR": pd.Series([30, None, 50], dtype="Int64"),
                "RIAGENDR": ["Male", "Female", "Male"],
            }
        )

        summary = numeric_distribution_summary(frame)

        self.assertEqual(summary["variable"].tolist(), ["SEQN", "RIDAGEYR"])
        self.assertEqual(summary["count"].tolist(), [3, 2])
        self.assertEqual(summary["missing_count"].tolist(), [0, 1])

    def test_numeric_distribution_summary_groups_by_cycle(self) -> None:
        frame = pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2017-2018", "2021-2023"],
                "BMXBMI": [20.0, 30.0, 40.0],
            }
        )

        summary = numeric_distribution_summary(
            frame,
            columns="BMXBMI",
            groupby="nhanes_cycle_id",
            quantiles=(0.5,),
        )

        self.assertEqual(summary["nhanes_cycle_id"].tolist(), [
            "2017-2018",
            "2021-2023",
        ])
        self.assertEqual(summary["q50"].tolist(), [25.0, 40.0])
        self.assertEqual(summary["count"].tolist(), [2, 1])

    def test_numeric_distribution_summary_raises_for_non_numeric_columns(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": ["Male"]})

        with self.assertRaisesRegex(TypeError, "RIAGENDR"):
            numeric_distribution_summary(frame, columns="RIAGENDR")

    def test_numeric_distribution_summary_validates_quantiles(self) -> None:
        frame = pd.DataFrame({"BMXBMI": [20.0]})

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            numeric_distribution_summary(frame, columns="BMXBMI", quantiles=(1.5,))


if __name__ == "__main__":
    unittest.main()
