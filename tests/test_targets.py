"""Tests for the general categorical target framework.

Uses a synthetic target (blood-pressure status) to confirm the framework is
disease-agnostic and does not encode a specific study outcome.
"""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.targets import (
    TargetComponent,
    apply_leakage_exclusions,
    derive_categorical_target,
    leakage_exclusions_from_components,
)


def _bp_classifier(frame: pd.DataFrame) -> pd.Series:
    sbp = pd.to_numeric(frame["SBP"], errors="coerce")
    labels = pd.Series(pd.NA, index=frame.index, dtype="string")
    labels.loc[sbp.lt(120)] = "Normal"
    labels.loc[sbp.between(120, 130, inclusive="left")] = "Elevated"
    labels.loc[sbp.ge(130)] = "High"
    return labels


def _components() -> list[TargetComponent]:
    return [TargetComponent(role="systolic_bp", variable="SBP", source_table="P_BPXO")]


class GeneralTargetTests(unittest.TestCase):
    def test_derive_categorical_target_labels_and_metadata(self) -> None:
        frame = pd.DataFrame({"SBP": [110, 125, 140, None]})

        result = derive_categorical_target(
            frame,
            _components(),
            _bp_classifier,
            target_name="bp_status",
            classes=["Normal", "Elevated", "High"],
        )

        self.assertEqual(
            result.target.tolist(), ["Normal", "Elevated", "High", pd.NA]
        )
        self.assertEqual(result.target.name, "bp_status")
        self.assertEqual(result.metadata["resolved_count"], 3)
        self.assertEqual(result.metadata["unresolved_count"], 1)
        self.assertEqual(result.metadata["classes"], ["Normal", "Elevated", "High"])

    def test_missing_component_raises(self) -> None:
        with self.assertRaisesRegex(KeyError, "Missing target component columns"):
            derive_categorical_target(
                pd.DataFrame({"OTHER": [1]}),
                _components(),
                _bp_classifier,
                target_name="bp_status",
            )

    def test_classifier_must_return_series(self) -> None:
        with self.assertRaises(TypeError):
            derive_categorical_target(
                pd.DataFrame({"SBP": [110]}),
                _components(),
                lambda frame: ["Normal"],
                target_name="bp_status",
            )

    def test_classifier_index_must_align(self) -> None:
        frame = pd.DataFrame({"SBP": [110, 140]})

        def misaligned(inner: pd.DataFrame) -> pd.Series:
            return _bp_classifier(inner).iloc[::-1]  # reversed index order

        with self.assertRaisesRegex(ValueError, "aligned to the frame index"):
            derive_categorical_target(
                frame, _components(), misaligned, target_name="bp_status"
            )

    def test_leakage_exclusions_drop_component_columns(self) -> None:
        exclusions = leakage_exclusions_from_components(_components())
        frame = pd.DataFrame({"SEQN": [1.0], "SBP": [125.0], "AGE": [40.0]})

        filtered, records = apply_leakage_exclusions(frame, exclusions)

        self.assertEqual(filtered.columns.tolist(), ["SEQN", "AGE"])
        self.assertEqual(records["reason"].unique().tolist(), ["target_leakage"])
        self.assertEqual(records["relationship"].unique().tolist(), ["systolic_bp"])

    def test_leakage_exclusions_ignore_absent_columns(self) -> None:
        exclusions = leakage_exclusions_from_components(_components())

        filtered, records = apply_leakage_exclusions(
            pd.DataFrame({"SEQN": [1.0], "AGE": [40.0]}),
            exclusions,
        )

        self.assertEqual(filtered.columns.tolist(), ["SEQN", "AGE"])
        self.assertTrue(records.empty)


if __name__ == "__main__":
    unittest.main()
