"""Tests for reusable sklearn helpers."""

from __future__ import annotations

import unittest

import pandas as pd
from sklearn.linear_model import LogisticRegression

from nhanespy.ml import (
    build_tabular_pipeline,
    infer_tabular_feature_spec,
    split_features_target,
    transformed_feature_names,
)


class SklearnHelperTests(unittest.TestCase):
    def test_split_features_target_uses_explicit_features(self) -> None:
        frame = pd.DataFrame(
            {
                "RIDAGEYR": [40, 50],
                "RIAGENDR": [1, 2],
                "target": ["Normal", "Diabetes"],
            }
        )

        features, target = split_features_target(
            frame,
            target="target",
            features=["RIDAGEYR"],
        )

        self.assertEqual(features.columns.tolist(), ["RIDAGEYR"])
        self.assertEqual(target.tolist(), ["Normal", "Diabetes"])

    def test_infer_tabular_feature_spec_splits_by_cardinality(self) -> None:
        frame = pd.DataFrame(
            {
                "RIDAGEYR": [20, 30, 40, 50, 60],
                "RIAGENDR": [1, 2, 1, 2, 1],
                "label": ["a", "b", "a", "b", "a"],
            }
        )

        spec = infer_tabular_feature_spec(frame, categorical_max_unique=2)

        self.assertEqual(spec.numeric, ("RIDAGEYR",))
        self.assertEqual(spec.categorical, ("RIAGENDR", "label"))

    def test_infer_tabular_feature_spec_honors_numeric_overrides(self) -> None:
        frame = pd.DataFrame(
            {
                "DENTITION_IMPLANT_COUNT": [0, 1, 0, 2],
                "RIAGENDR": [1, 2, 1, 2],
            }
        )

        spec = infer_tabular_feature_spec(
            frame,
            categorical_max_unique=3,
            numeric_features=["DENTITION_IMPLANT_COUNT"],
        )

        self.assertEqual(spec.numeric, ("DENTITION_IMPLANT_COUNT",))
        self.assertEqual(spec.categorical, ("RIAGENDR",))

    def test_infer_tabular_feature_spec_rejects_conflicting_overrides(self) -> None:
        frame = pd.DataFrame({"feature": [0, 1, 2]})

        with self.assertRaisesRegex(ValueError, "conflict"):
            infer_tabular_feature_spec(
                frame,
                numeric_features=["feature"],
                categorical_features=["feature"],
            )

    def test_infer_tabular_feature_spec_rejects_missing_overrides(self) -> None:
        frame = pd.DataFrame({"feature": [0, 1, 2]})

        with self.assertRaisesRegex(KeyError, "not present"):
            infer_tabular_feature_spec(frame, numeric_features=["missing"])

    def test_build_tabular_pipeline_exposes_transformed_feature_names(self) -> None:
        frame = pd.DataFrame(
            {
                "RIDAGEYR": [40, 50, 60, 70],
                "RIAGENDR": [1, 2, 1, 2],
            }
        )
        target = pd.Series(["Normal", "Diabetes", "Normal", "Diabetes"])
        spec = infer_tabular_feature_spec(frame, categorical_max_unique=2)
        pipeline = build_tabular_pipeline(
            LogisticRegression(max_iter=200),
            feature_spec=spec,
        )

        pipeline.fit(frame, target)
        names = transformed_feature_names(pipeline)

        self.assertTrue(any("RIDAGEYR" in name for name in names))
        self.assertTrue(any("RIAGENDR" in name for name in names))

    def test_split_features_target_rejects_missing_feature(self) -> None:
        frame = pd.DataFrame({"target": ["Normal"], "RIDAGEYR": [40]})

        with self.assertRaisesRegex(KeyError, "Feature columns"):
            split_features_target(frame, target="target", features=["BMXBMI"])

    def test_transformed_feature_names_without_preprocessor_is_empty(self) -> None:
        pipeline = build_tabular_pipeline(
            LogisticRegression(max_iter=200),
            feature_spec=infer_tabular_feature_spec(
                pd.DataFrame({"RIDAGEYR": [40, 50, 60]})
            ),
        )
        no_preprocessor = pipeline[1:]

        self.assertEqual(transformed_feature_names(no_preprocessor), [])


if __name__ == "__main__":
    unittest.main()
