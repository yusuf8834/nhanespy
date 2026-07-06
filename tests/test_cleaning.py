"""Tests for metadata-driven cleaning helpers."""

from __future__ import annotations

import unittest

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
from nhanespy.metadata.models import VariableMetadata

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

    def test_unknown_columns_are_ignored_by_default(self) -> None:
        frame = pd.DataFrame({"UNKNOWN": [1, 2]})

        result = clean(frame)

        self.assertEqual(result.to_dict("list"), {"UNKNOWN": [1, 2]})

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
            clean(frame, unknown="warn")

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


if __name__ == "__main__":
    unittest.main()
