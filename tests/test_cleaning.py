"""Tests for metadata-driven cleaning helpers."""

from __future__ import annotations

import shutil
import unittest
import warnings
from pathlib import Path
from uuid import uuid4

import pandas as pd

import nhanespy
from nhanespy.cleaning import (
    SpecialCodeRule,
    apply_missing_codes,
    apply_special_codes,
    clean,
    decode_labels,
    translate,
    translation_lookup,
)
from nhanespy.metadata import (
    MetadataCatalog,
    MetadataNotFoundError,
    get_variable,
    parse_codebook_html,
)
from nhanespy.metadata.codebook import _special_code_action, build_metadata_bundle
from nhanespy.metadata.models import VariableMetadata

DOC_FIXTURES = Path(__file__).parent / "fixtures" / "docs"


def parsed_fixture(table_name: str, file_name: str | None = None):
    """Parse one CDC codebook excerpt from ``tests/fixtures/docs``."""

    path = DOC_FIXTURES / (file_name or f"{table_name}.htm")
    return parse_codebook_html(path.read_text(encoding="utf-8"), table_name=table_name)

CODEBOOK_HTML = """
<html>
  <body>
    <h1>Demo table</h1>
    <h3>RIAGENDR - Gender</h3>
    <dl>
      <dt>SAS Label</dt><dd>Gender</dd>
      <dt>English Text</dt><dd>Gender of the participant.</dd>
    </dl>
    <table>
      <tr><th>Code or Value</th><th>Value Description</th></tr>
      <tr><td>1</td><td>Male</td></tr>
      <tr><td>2</td><td>Female</td></tr>
      <tr><td>7</td><td>Refused</td></tr>
      <tr><td>9</td><td>Don't know</td></tr>
    </table>
    <h3>RIDAGEYR - Age in years</h3>
    <table>
      <tr><th>Code or Value</th><th>Value Description</th></tr>
      <tr><td>0 to 79</td><td>Range of Values</td></tr>
      <tr><td>.</td><td>Missing</td></tr>
    </table>
  </body>
</html>
"""


def catalog_with_missing_codes() -> MetadataCatalog:
    """Return a test catalog with one variable-specific missing-code mapping."""

    base = list(
        MetadataCatalog(
            [get_variable(name) for name in ("SEQN", "RIAGENDR")]
        ).variables
    )
    table = get_variable("RIAGENDR").table
    base.append(
        VariableMetadata(
            name="TESTMISS",
            description="Test variable with metadata-defined missing codes",
            table=table,
            data_type="numeric",
            missing_codes={7: "Refused", 9: "Don't know"},
        )
    )
    return MetadataCatalog(base)


class LabelDecodingTests(unittest.TestCase):
    """Verify label decoding uses variable metadata only."""

    def test_decode_labels_replaces_known_codes(self) -> None:
        frame = pd.DataFrame({"SEQN": [1, 2, 3], "RIAGENDR": [1, 2, 3]})

        result = decode_labels(frame)

        self.assertEqual(result["RIAGENDR"].tolist(), ["Male", "Female", 3])

    def test_decode_labels_is_copy_by_default(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2]})

        result = decode_labels(frame)

        self.assertIsNot(result, frame)
        self.assertEqual(frame["RIAGENDR"].tolist(), [1, 2])
        self.assertEqual(result["RIAGENDR"].tolist(), ["Male", "Female"])

    def test_decode_labels_can_modify_in_place(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2]})

        result = decode_labels(frame, inplace=True)

        self.assertIs(result, frame)
        self.assertEqual(frame["RIAGENDR"].tolist(), ["Male", "Female"])

    def test_decode_labels_can_limit_variables(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1], "TESTMISS": [7]})
        catalog = catalog_with_missing_codes()

        result = decode_labels(frame, variables="TESTMISS", catalog=catalog)

        self.assertEqual(result["RIAGENDR"].tolist(), [1])
        self.assertEqual(result["TESTMISS"].tolist(), [7])


class CodebookTranslationTests(unittest.TestCase):
    """Verify high-level codebook-derived translation behavior."""

    def test_translation_lookup_returns_codebook_rows_without_data(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")

        lookup = translation_lookup(parsed, variables="RIAGENDR")

        self.assertEqual(lookup["variable"].tolist(), [
            "RIAGENDR",
            "RIAGENDR",
            "RIAGENDR",
            "RIAGENDR",
        ])
        self.assertEqual(lookup["code"].tolist(), [1, 2, 7, 9])
        self.assertEqual(lookup["is_missing"].tolist(), [
            False,
            False,
            True,
            True,
        ])

    def test_translate_applies_labels_and_preserves_raw_values(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")
        frame = pd.DataFrame({"RIAGENDR": [1, 2, 3]})

        result, report = translate(
            frame,
            codebook_source=parsed,
            columns="RIAGENDR",
            return_report=True,
        )

        self.assertEqual(result["RIAGENDR"].tolist(), ["Male", "Female", 3])
        self.assertEqual(result["RIAGENDR_raw"].tolist(), [1, 2, 3])
        self.assertEqual(frame["RIAGENDR"].tolist(), [1, 2, 3])
        self.assertEqual(report.loc[0, "translated_count"], 2)
        self.assertEqual(report.loc[0, "unknown_count"], 1)

    def test_translate_can_cleanse_codebook_missing_values(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")
        frame = pd.DataFrame({"RIAGENDR": [1, 7, 9]})

        result = translate(
            frame,
            codebook_source=parsed,
            columns="RIAGENDR",
            cleanse_numeric=True,
        )

        self.assertEqual(result["RIAGENDR"].tolist()[0], "Male")
        self.assertTrue(pd.isna(result["RIAGENDR"].iloc[1]))
        self.assertTrue(pd.isna(result["RIAGENDR"].iloc[2]))
        self.assertEqual(result["RIAGENDR_raw"].tolist(), [1, 7, 9])

    def test_translate_can_skip_raw_preservation(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")
        frame = pd.DataFrame({"RIAGENDR": [1]})

        result = translate(
            frame,
            codebook_source=parsed,
            columns="RIAGENDR",
            preserve_raw=False,
        )

        self.assertEqual(result["RIAGENDR"].tolist(), ["Male"])
        self.assertNotIn("RIAGENDR_raw", result.columns)

    def test_translate_ignores_no_codebook_match_by_default(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")
        frame = pd.DataFrame({"UNKNOWN": [1]})

        result, report = translate(
            frame,
            codebook_source=parsed,
            columns="UNKNOWN",
            return_report=True,
        )

        self.assertEqual(result["UNKNOWN"].tolist(), [1])
        self.assertTrue(report.empty)

    def test_translate_can_raise_for_no_codebook_match(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")
        frame = pd.DataFrame({"UNKNOWN": [1]})

        with self.assertRaisesRegex(ValueError, "No codebook translation"):
            translate(
                frame,
                codebook_source=parsed,
                columns="UNKNOWN",
                unknown="raise",
            )

    def test_translate_without_frame_returns_lookup(self) -> None:
        parsed = parse_codebook_html(CODEBOOK_HTML, table_name="DEMO_J")

        lookup = translate(codebook_source=parsed, variable="RIAGENDR")

        self.assertEqual(lookup["label"].tolist(), [
            "Male",
            "Female",
            "Refused",
            "Don't know",
        ])


class MissingCodeTests(unittest.TestCase):
    """Verify missing-code conversion follows metadata mappings."""

    def test_apply_missing_codes_replaces_metadata_codes_only(self) -> None:
        frame = pd.DataFrame({"TESTMISS": [1, 7, 9], "OTHER": [7, 9, 1]})

        result = apply_missing_codes(frame, catalog=catalog_with_missing_codes())

        self.assertEqual(result["TESTMISS"].isna().tolist(), [False, True, True])
        self.assertEqual(result["OTHER"].tolist(), [7, 9, 1])

    def test_apply_missing_codes_keeps_numeric_dtypes(self) -> None:
        catalog = catalog_with_missing_codes()
        for values, dtype, expected in (
            ([1, 7, 9], "int64", "float64"),
            ([1, 2, 3], "int64", "int64"),
            ([1.0, 7.0, None], "float64", "float64"),
            ([1, 7, 9], "Int64", "Int64"),
        ):
            with self.subTest(values=values, dtype=dtype):
                frame = pd.DataFrame({"TESTMISS": pd.Series(values, dtype=dtype)})

                result = apply_missing_codes(frame, catalog=catalog)

                self.assertEqual(str(result["TESTMISS"].dtype), expected)
                pd.testing.assert_frame_equal(
                    result, apply_special_codes(frame, catalog=catalog)
                )

    def test_apply_missing_codes_preserves_shape(self) -> None:
        frame = pd.DataFrame({"TESTMISS": [7, 9], "OTHER": [1, 2]})

        result = apply_missing_codes(frame, catalog=catalog_with_missing_codes())

        self.assertEqual(result.shape, frame.shape)

    def test_clean_applies_missing_codes_before_labels(self) -> None:
        table = get_variable("RIAGENDR").table
        catalog = MetadataCatalog(
            [
                get_variable("SEQN"),
                VariableMetadata(
                    name="TESTCAT",
                    description="Test categorical variable",
                    table=table,
                    data_type="categorical",
                    labels={1: "Yes", 2: "No", 7: "Refused label"},
                    missing_codes={7: "Refused"},
                ),
            ]
        )
        frame = pd.DataFrame({"TESTCAT": [1, 2, 7]})

        result = clean(frame, catalog=catalog)

        self.assertEqual(result["TESTCAT"].tolist()[:2], ["Yes", "No"])
        self.assertTrue(pd.isna(result["TESTCAT"].iloc[2]))

    def test_clean_can_disable_labels_or_missing_steps(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2]})

        labels_disabled = clean(frame, labels=False)
        missing_disabled = clean(frame, missing=False)

        self.assertEqual(labels_disabled["RIAGENDR"].tolist(), [1, 2])
        self.assertEqual(missing_disabled["RIAGENDR"].tolist(), ["Male", "Female"])


class SpecialCodeTests(unittest.TestCase):
    """Verify reusable special-code cleaning supports explicit and metadata rules."""

    def test_apply_special_codes_uses_explicit_per_variable_rules(self) -> None:
        frame = pd.DataFrame({"ALQ130": [1, 777, 999], "OTHER": [777, 1, 2]})

        result, report = apply_special_codes(
            frame,
            rules={"ALQ130": [777, 999]},
            return_report=True,
        )

        self.assertEqual(result["ALQ130"].isna().tolist(), [False, True, True])
        self.assertEqual(result["OTHER"].tolist(), [777, 1, 2])
        self.assertEqual(report.loc[0, "variable"], "ALQ130")
        self.assertEqual(report.loc[0, "converted_count"], 2)
        self.assertEqual(report.loc[0, "source"], "explicit")
        self.assertEqual(
            report.columns.tolist(),
            [
                "variable",
                "action",
                "source",
                "codes",
                "meaning",
                "converted_count",
                "missing_after",
            ],
        )

    def test_apply_special_codes_uses_metadata_rules(self) -> None:
        frame = pd.DataFrame({"TESTMISS": [1, 7, 9]})

        result, report = apply_special_codes(
            frame,
            catalog=catalog_with_missing_codes(),
            return_report=True,
        )

        self.assertEqual(result["TESTMISS"].isna().tolist(), [False, True, True])
        self.assertEqual(report.loc[0, "source"], "metadata")
        self.assertEqual(report.loc[0, "converted_count"], 2)

    def test_apply_special_codes_can_limit_variables(self) -> None:
        frame = pd.DataFrame({"TESTMISS": [7], "OTHER": [7]})

        result = apply_special_codes(
            frame,
            variables="OTHER",
            rules={"TESTMISS": [7], "OTHER": [7]},
            catalog=catalog_with_missing_codes(),
        )

        self.assertEqual(result["TESTMISS"].tolist(), [7])
        self.assertTrue(pd.isna(result["OTHER"].iloc[0]))

    def test_apply_special_codes_can_modify_in_place(self) -> None:
        frame = pd.DataFrame({"ALQ130": [777]})

        result = apply_special_codes(
            frame,
            rules=[SpecialCodeRule("ALQ130", [777])],
            inplace=True,
        )

        self.assertIs(result, frame)
        self.assertTrue(pd.isna(frame["ALQ130"].iloc[0]))

    def test_apply_special_codes_can_normalize_tiny_zeroes(self) -> None:
        tiny = 5.397605346934028e-79
        frame = pd.DataFrame({"SLQ030": [tiny, 1.0], "TEXT": ["x", "y"]})

        result, report = apply_special_codes(
            frame,
            normalize_tiny_zeroes=True,
            return_report=True,
        )

        self.assertEqual(result["SLQ030"].tolist(), [0.0, 1.0])
        self.assertEqual(report.loc[0, "action"], "normalize_tiny_zero")
        self.assertEqual(report.loc[0, "converted_count"], 1)

    def test_apply_special_codes_unknown_requested_column_can_raise(self) -> None:
        frame = pd.DataFrame({"KNOWN": [1]})

        with self.assertRaises(KeyError):
            apply_special_codes(
                frame,
                variables="MISSING",
                rules={"MISSING": [9]},
                unknown="raise",
            )

    def test_apply_special_codes_empty_report_preserves_schema(self) -> None:
        frame = pd.DataFrame({"KNOWN": [1]})

        _, report = apply_special_codes(frame, return_report=True)

        self.assertTrue(report.empty)
        self.assertEqual(
            report.columns.tolist(),
            [
                "variable",
                "action",
                "source",
                "codes",
                "meaning",
                "converted_count",
                "missing_after",
            ],
        )


class UnknownVariableTests(unittest.TestCase):
    """Verify unknown variable handling is explicit."""

    def test_unknown_columns_are_left_unchanged_with_a_warning(self) -> None:
        frame = pd.DataFrame({"UNKNOWN": [1, 2]})

        with self.assertWarnsRegex(UserWarning, "no catalog metadata.*UNKNOWN"):
            result = clean(frame)

        self.assertEqual(result.to_dict("list"), {"UNKNOWN": [1, 2]})

    def test_unknown_columns_can_be_ignored_silently(self) -> None:
        frame = pd.DataFrame({"UNKNOWN": [1, 2]})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = clean(frame, unknown="ignore")

        self.assertEqual(result.to_dict("list"), {"UNKNOWN": [1, 2]})

    def test_clean_warns_once_and_points_to_codebook_cleaning(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2], "MCQ300C": [7, 9]})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = clean(frame)

        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("MCQ300C", message)
        self.assertNotIn("RIAGENDR,", message.split("only knows")[0])
        self.assertIn("apply_special_codes(df, table_name=...)", message)
        self.assertEqual(caught[0].filename, __file__)
        self.assertEqual(result["MCQ300C"].tolist(), [7, 9])

    def test_clean_does_not_warn_when_all_columns_are_known(self) -> None:
        frame = pd.DataFrame({"SEQN": [1, 2], "RIAGENDR": [1, 2]})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = clean(frame)

        self.assertEqual(result["RIAGENDR"].tolist(), ["Male", "Female"])

    def test_clean_warns_for_requested_column_missing_from_frame(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1]})

        with self.assertWarnsRegex(UserWarning, "not in the DataFrame: RIDAGEYR"):
            clean(frame, variables="RIDAGEYR")

    def test_clean_matches_catalog_variables_regardless_of_column_case(self) -> None:
        frame = pd.DataFrame({"riagendr": [1, 2]})

        result = clean(frame)

        self.assertEqual(result.columns.tolist(), ["riagendr"])
        self.assertEqual(result["riagendr"].tolist(), ["Male", "Female"])

    def test_unknown_requested_metadata_can_raise(self) -> None:
        frame = pd.DataFrame({"UNKNOWN": [1, 2]})

        with self.assertRaises(MetadataNotFoundError):
            clean(frame, variables="UNKNOWN", unknown="raise")

    def test_missing_requested_column_can_raise(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1, 2]})

        with self.assertRaises(KeyError):
            clean(frame, variables="RIDAGEYR", unknown="raise")

    def test_invalid_unknown_action_raises_value_error(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1]})

        with self.assertRaises(ValueError):
            clean(frame, unknown="bogus")

    def test_empty_variable_list_raises_value_error(self) -> None:
        frame = pd.DataFrame({"RIAGENDR": [1]})

        with self.assertRaises(ValueError):
            clean(frame, variables=[])

    def test_top_level_cleaning_exports_are_available(self) -> None:
        self.assertIs(nhanespy.clean, clean)
        self.assertIs(nhanespy.decode_labels, decode_labels)
        self.assertIs(nhanespy.apply_missing_codes, apply_missing_codes)
        self.assertIs(nhanespy.apply_special_codes, apply_special_codes)
        self.assertIs(nhanespy.SpecialCodeRule, SpecialCodeRule)
        self.assertIn("clean", nhanespy.__all__)
        self.assertIn("decode_labels", nhanespy.__all__)
        self.assertIn("apply_missing_codes", nhanespy.__all__)
        self.assertIn("apply_special_codes", nhanespy.__all__)
        self.assertIn("SpecialCodeRule", nhanespy.__all__)


class CodebookCaseMatchingTests(unittest.TestCase):
    """CDC pages write some names in lower case (MCQ300c); XPT columns are upper."""

    def test_fixture_keeps_cdc_lowercase_name(self) -> None:
        names = [variable.name for variable in parsed_fixture("P_MCQ").variables]

        self.assertIn("MCQ300c", names)

    def test_translation_lookup_matches_and_reports_upper_case(self) -> None:
        parsed = parsed_fixture("P_MCQ")

        for requested in ("MCQ300C", "MCQ300c", "mcq300c"):
            with self.subTest(requested=requested):
                lookup = translation_lookup(parsed, variables=requested)
                self.assertEqual(lookup["variable"].unique().tolist(), ["MCQ300C"])
                self.assertEqual(lookup["code"].tolist(), [1, 2, 7, 9, "."])

    def test_translate_lookup_mode_finds_lowercase_codebook_variable(self) -> None:
        lookup = translate(codebook_source=parsed_fixture("P_MCQ"), variable="MCQ300C")

        self.assertEqual(
            lookup["label"].tolist(),
            ["Yes", "No", "Refused", "Don't know", "Missing"],
        )

    def test_translate_frame_matches_lowercase_codebook_variable(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [1, 2, 7, 9]})

        result, report = translate(
            frame,
            codebook_source=parsed_fixture("P_MCQ"),
            cleanse_numeric=True,
            return_report=True,
        )

        self.assertEqual(result["MCQ300C"].tolist()[:2], ["Yes", "No"])
        self.assertTrue(result["MCQ300C"].iloc[2:].isna().all())
        self.assertEqual(result["MCQ300C_raw"].tolist(), [1, 2, 7, 9])
        self.assertEqual(report["variable"].tolist(), ["MCQ300C"])
        self.assertEqual(report.loc[0, "missing_count"], 2)

    def test_translate_can_warn_for_columns_without_codebook_entry(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [1], "RIDRETH3": [7]})

        with self.assertWarnsRegex(UserWarning, "no codebook translation.*RIDRETH3"):
            translate(
                frame,
                codebook_source=parsed_fixture("P_MCQ"),
                columns=["MCQ300C", "RIDRETH3"],
                unknown="warn",
            )


class CodebookSpecialCodeTests(unittest.TestCase):
    """apply_special_codes(table_name=...) sets codebook non-response codes to NaN."""

    def test_issue_reproduction_sets_refused_and_dont_know_to_missing(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [1, 2, 7, 9]})

        result, report = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_MCQ"),
            return_report=True,
        )

        self.assertEqual(result.columns.tolist(), ["MCQ300C"])
        self.assertEqual(result["MCQ300C"].dtype, "float64")
        self.assertEqual(result["MCQ300C"].tolist()[:2], [1.0, 2.0])
        self.assertTrue(result["MCQ300C"].iloc[2:].isna().all())
        self.assertEqual(frame["MCQ300C"].tolist(), [1, 2, 7, 9])
        self.assertEqual(report.to_dict("records"), [
            {
                "variable": "MCQ300C",
                "action": "missing",
                "source": "codebook",
                "codes": [7, 9],
                "meaning": "Refused; Don't know",
                "converted_count": 2,
                "missing_after": 2,
            }
        ])

    def test_table_name_fetches_the_codebook(self) -> None:
        root = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        requested: list[str] = []

        def opener(url: str, timeout: float) -> _FakeResponse:
            del timeout
            requested.append(url)
            return _FakeResponse((DOC_FIXTURES / Path(url).name).read_bytes())

        result = apply_special_codes(
            pd.DataFrame({"MCQ300C": [1, 9]}),
            table_name="P_MCQ",
            cache_dir=root,
            source_base_url="https://fixture.example",
            opener=opener,
        )

        self.assertEqual(Path(requested[0]).name, "P_MCQ.htm")
        self.assertEqual(result["MCQ300C"].isna().tolist(), [False, True])

    def test_codes_follow_each_variables_codebook(self) -> None:
        frame = pd.DataFrame(
            {
                "PAQ605": [1, 2, 7, 9],
                "PAQ610": [7, 3, 77, 99],
                "PAD615": [77, 840, 7777, 9999],
            }
        )

        result, report = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_PAQ"),
            return_report=True,
        )

        self.assertEqual(result["PAQ605"].isna().tolist(), [False, False, True, True])
        # 7 is a valid "days per week" answer in PAQ610; only 77/99 are codes.
        self.assertEqual(result["PAQ610"].tolist()[:2], [7.0, 3.0])
        self.assertTrue(result["PAQ610"].iloc[2:].isna().all())
        # 77 minutes is a real value in PAD615; only 7777/9999 are codes.
        self.assertEqual(result["PAD615"].tolist()[:2], [77.0, 840.0])
        self.assertTrue(result["PAD615"].iloc[2:].isna().all())
        self.assertEqual(
            dict(zip(report["variable"], report["codes"], strict=True)),
            {"PAQ605": [7, 9], "PAQ610": [77, 99], "PAD615": [7777, 9999]},
        )

    def test_real_categories_and_top_codes_are_kept(self) -> None:
        frame = pd.DataFrame(
            {
                "SEQN": [1, 2, 3],
                "RIDRETH3": [7, 6, 1],
                "RIDAGEYR": [80, 79, 0],
                "DMDEDUC2": [5, 7, 9],
            }
        )

        result, report = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_DEMO"),
            return_report=True,
        )

        self.assertEqual(result["RIDRETH3"].tolist(), [7, 6, 1])
        self.assertEqual(result["RIDAGEYR"].tolist(), [80, 79, 0])
        self.assertEqual(result["SEQN"].tolist(), [1, 2, 3])
        # P_DEMO writes "Don't Know" with a capital K.
        self.assertEqual(result["DMDEDUC2"].isna().tolist(), [False, True, True])
        self.assertEqual(report["variable"].tolist(), ["DMDEDUC2"])

    def test_real_nhanes_wordings(self) -> None:
        frame = pd.DataFrame(
            {
                "DID040": [80, 666, 999, 777],
                "DID341": [0, 106, 9999, 7777],
                "BMIWT": [1, 3, 4, 1],
                "AUXR1K1L": [30, 666, 888, 80],
                "FNQ021": [1, 4, 9, 7],
                "AUQ050": [1, 2, 9, 7],
            }
        )

        result = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("MIXED", "special_code_wordings.htm"),
        )

        expected_missing = {
            # "80 years or older" and "Less than 1 year" are real answers.
            "DID040": [False, False, True, True],
            # "None" is a real answer; "Don't know/not sure" is not.
            "DID341": [False, False, True, True],
            # "Could not obtain" is a category of a coded comment variable.
            "BMIWT": [False, False, False, False],
            # In a numeric variable it is not a measurement; "No response"
            # (no response at the loudest tone) is kept as information.
            "AUXR1K1L": [False, False, True, False],
            # FNQ_L writes "Don’t know" with a curly apostrophe.
            "FNQ021": [False, False, True, True],
            # "No / don't know" is a combined answer, not a non-response.
            "AUQ050": [False, False, False, True],
        }
        for column, expected in expected_missing.items():
            with self.subTest(column=column):
                self.assertEqual(result[column].isna().tolist(), expected)

    def test_only_columns_of_the_codebook_are_touched(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [7], "RIDRETH3": [7], "RIAGENDR": [1]})

        result, report = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_MCQ"),
            return_report=True,
        )

        self.assertTrue(pd.isna(result["MCQ300C"].iloc[0]))
        self.assertEqual(result["RIDRETH3"].tolist(), [7])
        self.assertEqual(result["RIAGENDR"].tolist(), [1])
        self.assertEqual(report["source"].tolist(), ["codebook"])

    def test_unknown_columns_can_warn_or_raise(self) -> None:
        # SEQN has no code table but is in the codebook, so it is not unknown.
        frame = pd.DataFrame({"SEQN": [1], "MCQ300C": [7], "RIDRETH3": [7]})
        parsed = parsed_fixture("P_MCQ")

        with self.assertWarnsRegex(UserWarning, r"1 column\(s\).*: RIDRETH3\."):
            apply_special_codes(frame, codebook_source=parsed, unknown="warn")
        with self.assertRaises(MetadataNotFoundError):
            apply_special_codes(frame, codebook_source=parsed, unknown="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            apply_special_codes(frame, codebook_source=parsed)

    def test_variables_limits_codebook_rules(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [7], "MCQ160A": [9]})

        result = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_MCQ"),
            variables="MCQ160A",
        )

        self.assertEqual(result["MCQ300C"].tolist(), [7])
        self.assertTrue(pd.isna(result["MCQ160A"].iloc[0]))

    def test_codebook_rules_combine_with_explicit_rules(self) -> None:
        frame = pd.DataFrame({"MCQ300C": [1, 7], "MCQ025": [5, 0]})

        result, report = apply_special_codes(
            frame,
            codebook_source=parsed_fixture("P_MCQ"),
            rules={"MCQ025": [0]},
            return_report=True,
        )

        self.assertEqual(result["MCQ025"].isna().tolist(), [False, True])
        self.assertEqual(
            report["source"].tolist(),
            ["codebook", "codebook", "explicit"],
        )


class SpecialCodeDescriptionTests(unittest.TestCase):
    """Check which codebook descriptions count as missing."""

    def test_non_response_descriptions_are_missing_everywhere(self) -> None:
        for description in (
            "Refused",
            "REFUSED",
            "Refuse",
            "SP refused",
            "Don't know",
            "Don't Know",
            "DON'T KNOW",
            "Dont Know",
            "Don\u2019t know",
            "Don't know/not sure",
            "Missing",
        ):
            with self.subTest(description=description):
                self.assertEqual(_special_code_action(description), "missing")

    def test_not_ascertained_descriptions_are_missing_only_when_numeric(self) -> None:
        for description in (
            "Could not obtain",
            "Cannot be assessed",
            "Could not assess",
        ):
            with self.subTest(description=description):
                self.assertIsNone(_special_code_action(description))
                self.assertEqual(
                    _special_code_action(description, numeric=True),
                    "missing",
                )

    def test_answers_and_top_codes_are_not_missing(self) -> None:
        for description in (
            "Since birth",
            "Less than 1 year",
            "80 years or older",
            "None",
            "Never",
            "No response",
            "No / don't know",
            "Skin (don't know what kind)",
            "Other Race - Including Multi-Racial",
            "Not MEC Examined",
            "Refusal",
            "Range of Values",
        ):
            with self.subTest(description=description):
                self.assertIsNone(_special_code_action(description, numeric=True))

    def test_generated_metadata_uses_the_same_classification(self) -> None:
        parsed = parsed_fixture("MIXED", "special_code_wordings.htm")
        bundle = build_metadata_bundle(
            [parsed],
            cycle={
                "cycle_id": "test",
                "name": "test",
                "start_year": 2017,
                "end_year": 2018,
                "suffix": "",
            },
            table_sources={
                "MIXED": {"component": "Test", "file_url": "", "doc_url": ""}
            },
            snapshot_id="test",
            generated_at="2026-01-01",
        )
        by_name = {item["name"]: item for item in bundle["variables"]}

        self.assertEqual(
            [item["code"] for item in by_name["AUXR1K1L"]["missing_codes"]],
            [888, "."],
        )
        self.assertIn(
            {"code": 1, "label": "Could not obtain"},
            by_name["BMIWT"]["value_labels"],
        )
        self.assertEqual(
            [item["code"] for item in by_name["FNQ021"]["missing_codes"]],
            [7, 9, "."],
        )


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
