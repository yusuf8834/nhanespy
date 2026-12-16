"""Tests for reusable sklearn helpers."""

from __future__ import annotations

import pickle
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from nhanespy.ml import (
    TabularFeatureSpec,
    build_native_tabular_pipeline,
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


NUMERIC = ("RIDAGEYR", "BMXBMI")
CATEGORICAL = ("smoking", "SMQ020")
SPEC = TabularFeatureSpec(numeric=NUMERIC, categorical=CATEGORICAL)


def _synthetic_frame(n: int = 800) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Return features with missing values, a binary target, and weights."""

    rng = np.random.default_rng(0)
    smoking = rng.choice(["never", "former", "current"], n).astype(object)
    smq020 = rng.choice([1.0, 2.0, 7.0], n, p=[0.45, 0.45, 0.1])
    age = rng.uniform(20, 80, n)
    bmi = rng.normal(28, 6, n)
    # "former" sits between the others alphabetically and 2.0 between the codes,
    # so an amount-style split cannot isolate them in one step.
    risk = (
        0.04 * (age - 50)
        + 0.08 * (bmi - 28)
        + 1.5 * (smoking == "former")
        - 1.2 * (smq020 == 2.0)
    )
    target = pd.Series((rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int))
    age[rng.random(n) < 0.05] = np.nan
    bmi[rng.random(n) < 0.15] = np.nan
    smoking[rng.random(n) < 0.1] = np.nan
    smq020[rng.random(n) < 0.1] = np.nan
    frame = pd.DataFrame(
        {"smoking": smoking, "RIDAGEYR": age, "SMQ020": smq020, "BMXBMI": bmi}
    )
    return frame, target, rng.uniform(0.1, 5.0, n)


def _tree() -> HistGradientBoostingClassifier:
    # Few rounds: OpenMP makes each one slow when other jobs share the CPU.
    return HistGradientBoostingClassifier(max_iter=20, random_state=30)


def _mark_as_category(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return X.astype({column: "category" for column in columns})


def _hand_built_tree_pipeline() -> Pipeline:
    """Return the workaround pipeline reported in issue #7."""

    return Pipeline(
        [
            (
                "mark_categories",
                FunctionTransformer(
                    _mark_as_category, kw_args={"columns": list(CATEGORICAL)}
                ),
            ),
            ("model", _tree()),
        ]
    )


class NativeTabularPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.target, self.weights = _synthetic_frame()
        self.pipeline = build_native_tabular_pipeline(_tree(), feature_spec=SPEC)

    def test_estimator_receives_raw_numeric_and_category_columns(self) -> None:
        self.pipeline.fit(self.frame, self.target)
        received = self.pipeline[:-1].transform(self.frame)

        names = ["numeric__RIDAGEYR", "numeric__BMXBMI"]
        names += ["categorical__smoking", "categorical__SMQ020"]
        self.assertEqual(received.columns.tolist(), names)
        self.assertEqual(transformed_feature_names(self.pipeline), names)
        for column in NUMERIC:
            pd.testing.assert_series_equal(
                received[f"numeric__{column}"], self.frame[column], check_names=False
            )
        for column in CATEGORICAL:
            result = received[f"categorical__{column}"]
            self.assertIsInstance(result.dtype, pd.CategoricalDtype)
            pd.testing.assert_series_equal(
                result.astype(object),
                self.frame[column].astype(object),
                check_names=False,
            )
        self.assertEqual(
            self.pipeline.named_steps["model"].is_categorical_.tolist(),
            [False, False, True, True],
        )

    def test_matches_hand_built_pipeline(self) -> None:
        for fit_params in ({}, {"model__sample_weight": self.weights}):
            with self.subTest(weighted=bool(fit_params)):
                self.pipeline.fit(self.frame, self.target, **fit_params)
                by_hand = _hand_built_tree_pipeline()
                by_hand.fit(self.frame, self.target, **fit_params)

                np.testing.assert_array_equal(
                    self.pipeline.predict_proba(self.frame),
                    by_hand.predict_proba(self.frame),
                )

    def test_sample_weight_reaches_the_model(self) -> None:
        unweighted = clone(self.pipeline).fit(self.frame, self.target)
        self.pipeline.fit(self.frame, self.target, model__sample_weight=self.weights)

        self.assertFalse(
            np.allclose(
                self.pipeline.predict_proba(self.frame),
                unweighted.predict_proba(self.frame),
            )
        )

    def test_unseen_and_missing_categories_predict_alike(self) -> None:
        self.pipeline.fit(self.frame, self.target)
        row = pd.DataFrame(
            {"smoking": ["never"], "RIDAGEYR": [50], "SMQ020": [1], "BMXBMI": [28.0]}
        )
        for column, missing, unseen in (
            # An all-NaN batch has float dtype, unlike the text seen in fit.
            ("smoking", [np.nan, None], ["cigars", 3.0]),
            ("SMQ020", [np.nan, None], [9.0, "refused"]),
        ):
            expected = self.pipeline.predict_proba(row.assign(**{column: np.nan}))
            for value in missing + unseen:
                with self.subTest(column=column, value=value):
                    changed = row.assign(**{column: [value]})
                    np.testing.assert_array_equal(
                        self.pipeline.predict_proba(changed), expected
                    )

    def test_single_rows_predict_like_the_full_frame(self) -> None:
        self.pipeline.fit(self.frame, self.target)
        together = self.pipeline.predict_proba(self.frame.head(25))
        one_by_one = [
            self.pipeline.predict_proba(self.frame.iloc[[row]])[0] for row in range(25)
        ]

        np.testing.assert_array_equal(np.vstack(one_by_one), together)

    def test_nullable_dtypes_match_numpy_dtypes(self) -> None:
        expected = self.pipeline.fit(self.frame, self.target).predict_proba(self.frame)
        nullable = self.frame.astype(
            {"smoking": "string", "SMQ020": "Int64", "BMXBMI": "Float64"}
        )
        fitted = clone(self.pipeline).fit(nullable, self.target)

        np.testing.assert_array_equal(fitted.predict_proba(nullable), expected)

    def test_single_group_specs(self) -> None:
        numeric_only = TabularFeatureSpec(numeric=NUMERIC, categorical=())
        pipeline = build_native_tabular_pipeline(_tree(), feature_spec=numeric_only)
        pipeline.fit(self.frame, self.target)
        # sklearn reports None, not all-False, when no column is categorical.
        self.assertIsNone(pipeline.named_steps["model"].is_categorical_)

        categorical_only = TabularFeatureSpec(numeric=(), categorical=CATEGORICAL)
        pipeline = build_native_tabular_pipeline(_tree(), feature_spec=categorical_only)
        pipeline.fit(self.frame, self.target)
        self.assertEqual(
            pipeline.named_steps["model"].is_categorical_.tolist(), [True, True]
        )

    def test_fitted_pipeline_survives_pickling(self) -> None:
        self.pipeline.fit(self.frame, self.target)
        restored = pickle.loads(pickle.dumps(self.pipeline))

        np.testing.assert_array_equal(
            restored.predict_proba(self.frame), self.pipeline.predict_proba(self.frame)
        )


class DefaultTabularPipelineTests(unittest.TestCase):
    def test_defaults_still_impute_scale_and_one_hot_encode(self) -> None:
        frame, target, weights = _synthetic_frame()
        for options, scaler in (
            ({}, [("scaler", StandardScaler())]),
            ({"scale_numeric": False}, []),
        ):
            with self.subTest(options=options):
                pipeline = build_tabular_pipeline(
                    LogisticRegression(max_iter=1000), feature_spec=SPEC, **options
                )
                numeric = Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), *scaler]
                )
                categorical = Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                )
                expected = Pipeline(
                    [
                        (
                            "preprocessor",
                            ColumnTransformer(
                                [
                                    ("numeric", numeric, NUMERIC),
                                    ("categorical", categorical, CATEGORICAL),
                                ]
                            ),
                        ),
                        ("model", LogisticRegression(max_iter=1000)),
                    ]
                )

                self.assertEqual(repr(pipeline), repr(expected))
                pipeline.fit(frame, target, model__sample_weight=weights)
                expected.fit(frame, target, model__sample_weight=weights)
                np.testing.assert_array_equal(
                    pipeline.predict_proba(frame), expected.predict_proba(frame)
                )


if __name__ == "__main__":
    unittest.main()
