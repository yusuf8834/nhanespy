"""Tests for reusable sklearn helpers."""

from __future__ import annotations

import pickle
import unittest
import warnings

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


def _released_pipeline(
    model: object, spec: TabularFeatureSpec, *, scale_numeric: bool = True
) -> Pipeline:
    """Return a hand-written copy of ``build_tabular_pipeline`` as of 0.4.0."""

    scaler = [("scaler", StandardScaler())] if scale_numeric else []
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), *scaler])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("numeric", numeric, spec.numeric)]
    transformers.append(("categorical", categorical, spec.categorical))
    preprocessor = ColumnTransformer([step for step in transformers if step[2]])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


class DefaultTabularPipelineTests(unittest.TestCase):
    def assert_same_as_released(
        self,
        frame: pd.DataFrame,
        target: pd.Series,
        spec: TabularFeatureSpec,
        *,
        scale_numeric: bool = True,
        **fit_params: object,
    ) -> None:
        fitted = [
            build(
                LogisticRegression(max_iter=1000), **specs, scale_numeric=scale_numeric
            ).fit(frame, target, **fit_params)
            for build, specs in (
                (build_tabular_pipeline, {"feature_spec": spec}),
                (_released_pipeline, {"spec": spec}),
            )
        ]
        names, expected_names = map(transformed_feature_names, fitted)
        self.assertEqual(names, expected_names)
        probabilities, expected = (pipe.predict_proba(frame) for pipe in fitted)
        np.testing.assert_array_equal(probabilities, expected)

    def test_defaults_still_impute_scale_and_one_hot_encode(self) -> None:
        frame, target, weights = _synthetic_frame()
        for options in ({}, {"scale_numeric": False}):
            with self.subTest(options=options):
                self.assert_same_as_released(
                    frame, target, SPEC, model__sample_weight=weights, **options
                )

    def test_output_is_unchanged_for_dtypes_that_already_worked(self) -> None:
        text = pd.Series(["a", "b", np.nan, "a", "b", "c"] * 5, dtype=object)
        codes = pd.Series([1.0, 2.0, np.nan, 2.0, 1.0, 1.0] * 5)
        full = codes.fillna(7.0)
        columns = {
            "text": text,
            "category": text.astype("category"),
            "string": text.fillna("c").astype("string"),
            "codes": codes,
            "code_category": codes.astype("category"),
            "integer": full.astype("int64"),
            "Int64": codes.astype("Int64"),
            "Int64_full": full.astype("Int64"),
            "boolean": (codes == 1).astype("boolean").mask(codes.isna()),
            "bool": codes == 1,
            "datetime": pd.Series(pd.to_datetime(["2020-01-31", "2020-02-29"] * 15)),
            "empty": pd.Series([np.nan] * 30),
        }
        columns["datetime_category"] = columns["datetime"].astype("category")
        target = pd.Series([0, 1, 0, 1, 1, 0] * 5)
        # The names depend on which dtypes share the block: an Int64 code is
        # "1.0" on its own and "1" next to text.
        rejected_alone = ("bool", "datetime", "datetime_category", "empty")
        blocks = [(name,) for name in columns if name not in rejected_alone]
        blocks += [
            ("text", "codes", "integer", "bool"),
            ("text", "Int64_full"),
            ("string", "integer", "codes"),
            ("category", "codes"),
            ("code_category", "Int64"),
            ("codes", "Int64", "boolean", "bool"),
            ("text", "bool"),
            ("codes", "bool"),
            ("integer", "bool"),
            ("boolean", "bool"),
            ("text", "datetime", "bool"),
            ("codes", "datetime_category"),
            ("text", "empty"),
            ("codes", "empty", "bool"),
        ]
        for block in blocks:
            with self.subTest(categorical=block), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                frame = pd.DataFrame({name: columns[name] for name in block})
                self.assert_same_as_released(
                    frame, target, TabularFeatureSpec(numeric=(), categorical=block)
                )
        for numeric in (
            ("codes", "Int64", "boolean", "integer"),
            ("bool",),
            ("bool", "codes", "empty"),
            ("boolean", "bool"),
            ("datetime",),
        ):
            with self.subTest(numeric=numeric), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.assert_same_as_released(
                    pd.DataFrame(columns),
                    target,
                    TabularFeatureSpec(numeric, ("text",)),
                )


TEXT = ["a", "b", "a", "MISSING", "b", "a"]
CODES = [1, 2, 1, "MISSING", 2, 1]
FLAGS = [True, False, True, "MISSING", False, True]


def _with_marker(values: list, marker: object, dtype: object) -> pd.Series:
    filled = [marker if value == "MISSING" else value for value in values]
    return pd.Series(filled, dtype=dtype)


def _missing_categoricals() -> dict[str, pd.Series]:
    """Return columns that all hold one missing value, in row 3."""

    columns = {
        f"{kind} object {marker}": _with_marker(values, marker, object)
        for kind, values in (("text", TEXT), ("code", CODES), ("flag", FLAGS))
        for marker in (np.nan, None, pd.NA, pd.NaT)
    }
    string = _with_marker(TEXT, pd.NA, "string")
    integer = _with_marker(CODES, pd.NA, "Int64")
    columns |= {
        "default text": pd.Series(_with_marker(TEXT, None, object).tolist()),
        "string": string,
        "category from object": _with_marker(TEXT, None, "category"),
        "category from string": string.astype("category"),
        "category from Int64": integer.astype("category"),
        "Int64": integer,
        "Float64": integer.astype("Float64"),
        "boolean": _with_marker(FLAGS, pd.NA, "boolean"),
        "float": _with_marker(CODES, np.nan, "float64"),
    }
    return columns


class MissingMarkerTests(unittest.TestCase):
    """``None``, ``pd.NA``, and ``pd.NaT`` behave like ``np.nan``."""

    def setUp(self) -> None:
        self.target = [0, 1, 0, 1, 1, 0]
        # Row 3 takes the most frequent value, which rows 0, 2, and 5 hold.
        self.is_mode = np.array([1, 0, 1, 1, 0, 1], dtype=float)

    def _fit(self, frame: pd.DataFrame) -> Pipeline:
        spec = TabularFeatureSpec(numeric=(), categorical=tuple(frame.columns))
        pipeline = build_tabular_pipeline(LogisticRegression(), feature_spec=spec)
        return pipeline.fit(frame, self.target)

    def _assert_imputed(self, frame: pd.DataFrame) -> None:
        pipeline = self._fit(frame)
        encoded = pipeline[:-1].transform(frame)
        names = transformed_feature_names(pipeline)
        self.assertEqual(len(names), 2 * frame.shape[1], names)
        for position in range(0, len(names), 2):
            pair = encoded[:, position : position + 2]
            mode = pair[:, pair[0].argmax()]
            np.testing.assert_array_equal(mode, self.is_mode)
            np.testing.assert_array_equal(pair.sum(axis=1), np.ones(6))

    def test_categorical_marker_is_imputed_with_the_most_frequent_value(self) -> None:
        for label, column in _missing_categoricals().items():
            with self.subTest(column=label):
                self._assert_imputed(pd.DataFrame({"x": column}))

    def test_categorical_marker_is_imputed_next_to_other_dtypes(self) -> None:
        columns = _missing_categoricals()
        for other in ("text object None", "string", "category from object", "Int64"):
            for label, column in columns.items():
                with self.subTest(column=label, other=other):
                    self._assert_imputed(
                        pd.DataFrame({"x": column, "other": columns[other]})
                    )
        self._assert_imputed(pd.DataFrame(columns))

    def test_none_gives_no_category_of_its_own(self) -> None:
        smoking = pd.Series(["never", None, "former", "never", None, "never"])
        pipeline = self._fit(pd.DataFrame({"smoking": smoking.astype(object)}))

        self.assertEqual(
            transformed_feature_names(pipeline),
            ["categorical__smoking_former", "categorical__smoking_never"],
        )

    def test_marker_first_seen_at_prediction_is_imputed(self) -> None:
        complete = {
            "text": pd.Series(["a", "b", "a", "a", "b", "a"], dtype=object),
            "float": pd.Series([1.0, 2.0, 1.0, 1.0, 2.0, 1.0]),
            "Int64": pd.Series([1, 2, 1, 1, 2, 1], dtype="Int64"),
            "boolean": pd.Series([True, False, True, True, False, True]).astype(
                "boolean"
            ),
        }
        markers = [pd.Series([m], dtype=object) for m in (np.nan, None, pd.NA, pd.NaT)]
        markers += [pd.Series([pd.NA], dtype=d) for d in ("string", "Int64")]
        markers.append(pd.Series([np.nan]))
        for label, column in complete.items():
            pipeline = self._fit(pd.DataFrame({"x": column}))
            expected = pipeline[:-1].transform(pd.DataFrame({"x": column.head(1)}))
            for marker in markers:
                with self.subTest(fitted=label, dtype=marker.dtype, marker=marker[0]):
                    np.testing.assert_array_equal(
                        pipeline[:-1].transform(pd.DataFrame({"x": marker})), expected
                    )

    def test_column_without_observed_values_is_dropped(self) -> None:
        for marker in (np.nan, None, pd.NA):
            with self.subTest(marker=marker), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                empty = pd.Series([marker] * 6, dtype=object)
                frame = pd.DataFrame({"empty": empty, "x": ["a", "b"] * 3})
                self.assertEqual(
                    transformed_feature_names(self._fit(frame)),
                    ["categorical__x_a", "categorical__x_b"],
                )

    def test_numeric_marker_is_imputed_with_the_median(self) -> None:
        values = [1.0, 2.0, 4.0, "MISSING", 8.0, 16.0]
        columns = {
            f"object {m}": _with_marker(values, m, object)
            for m in (np.nan, None, pd.NA, pd.NaT)
        }
        for dtype in ("Int64", "Float64"):
            columns[dtype] = _with_marker(values, pd.NA, dtype)
        columns["float"] = _with_marker(values, np.nan, "float64")
        frame = pd.DataFrame(columns)
        for names in [(name,) for name in columns] + [tuple(columns)]:
            with self.subTest(numeric=names):
                pipeline = build_tabular_pipeline(
                    LogisticRegression(),
                    feature_spec=TabularFeatureSpec(numeric=names, categorical=()),
                    scale_numeric=False,
                ).fit(frame, self.target)
                np.testing.assert_array_equal(
                    pipeline[:-1].transform(frame),
                    np.tile([[1.0], [2.0], [4.0], [4.0], [8.0], [16.0]], len(names)),
                )

    def test_set_output_clone_and_pickle_keep_working(self) -> None:
        columns = _missing_categoricals()
        frame = pd.DataFrame({"x": columns["string"], "code": columns["Int64"]})
        pipeline = self._fit(frame)
        expected = pipeline[:-1].transform(frame)
        restored = pickle.loads(pickle.dumps(pipeline))
        np.testing.assert_array_equal(restored[:-1].transform(frame), expected)

        as_pandas = clone(pipeline).set_output(transform="pandas")
        output = as_pandas.fit(frame, self.target)[:-1].transform(frame)
        self.assertEqual(output.columns.tolist(), transformed_feature_names(pipeline))
        np.testing.assert_array_equal(output.to_numpy(), expected)

    def test_native_pipeline_passes_markers_on_as_missing(self) -> None:
        frame, target, _ = _synthetic_frame()
        expected = (
            build_native_tabular_pipeline(_tree(), feature_spec=SPEC)
            .fit(frame, target)
            .predict_proba(frame)
        )
        for marker in (None, pd.NA):
            with self.subTest(marker=marker):
                marked = frame.astype(object)
                marked = marked.where(marked.notna(), marker)
                self.assertTrue(any(value is marker for value in marked["BMXBMI"]))
                pipeline = build_native_tabular_pipeline(_tree(), feature_spec=SPEC)
                pipeline.fit(marked, target)
                received = pipeline[:-1].transform(marked)

                np.testing.assert_array_equal(
                    received.isna().to_numpy(),
                    frame[[*NUMERIC, *CATEGORICAL]].isna().to_numpy(),
                )
                np.testing.assert_array_equal(pipeline.predict_proba(marked), expected)


class BooleanAndDateColumnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = [0, 1, 0, 1, 1, 0]
        self.flag = pd.Series([True, False, True, True, False, True])
        self.encoded_flag = np.column_stack([~self.flag, self.flag]).astype(float)
        self.dates = pd.Series(
            pd.to_datetime(["2020-01-31", "2020-02-29", "2020-01-31"] * 2)
        )

    def _fit(self, frame: pd.DataFrame, spec: TabularFeatureSpec | None = None):
        spec = spec or infer_tabular_feature_spec(frame)
        pipeline = build_tabular_pipeline(LogisticRegression(), feature_spec=spec)
        return pipeline.fit(frame, self.target)

    def test_inferred_spec_with_only_bool_columns_fits(self) -> None:
        frame = pd.DataFrame({"x": self.flag, "z": ~self.flag})
        pipeline = self._fit(frame)

        self.assertEqual(
            transformed_feature_names(pipeline),
            [f"categorical__{name}" for name in ("x_False", "x_True")]
            + [f"categorical__{name}" for name in ("z_False", "z_True")],
        )
        np.testing.assert_array_equal(
            pipeline[:-1].transform(frame),
            np.hstack([self.encoded_flag, self.encoded_flag[:, ::-1]]),
        )
        self.assertEqual(len(pipeline.predict(frame.head(1))), 1)

    def test_bool_feature_names_depend_on_the_neighbouring_columns(self) -> None:
        text = pd.Series(["a", "b"] * 3, dtype=object)
        codes = pd.Series([1.0, 2.0, np.nan] * 2)
        nullable = self.flag.astype("boolean")
        for label, frame, names in (
            ("alone", {"x": self.flag}, ["x_False", "x_True"]),
            ("text", {"x": self.flag, "o": text}, ["x_False", "x_True"]),
            ("codes", {"x": self.flag, "o": codes}, ["x_0.0", "x_1.0"]),
            ("integers", {"x": self.flag, "o": [1, 2] * 3}, ["x_0", "x_1"]),
            ("boolean", {"x": self.flag, "o": nullable}, ["x_0.0", "x_1.0"]),
            ("boolean alone", {"x": nullable}, ["x_0.0", "x_1.0"]),
        ):
            with self.subTest(neighbour=label):
                pipeline = self._fit(pd.DataFrame(frame))
                self.assertEqual(
                    transformed_feature_names(pipeline)[:2],
                    [f"categorical__{name}" for name in names],
                )

    def test_bool_dtype_may_differ_between_fit_and_prediction(self) -> None:
        dtypes = ("bool", "boolean", object, "float64", "category")
        for fitted in dtypes:
            pipeline = self._fit(pd.DataFrame({"x": self.flag.astype(fitted)}))
            for predicted in dtypes:
                with self.subTest(fitted=fitted, predicted=predicted):
                    batch = pd.DataFrame({"x": self.flag.astype(predicted)})
                    np.testing.assert_array_equal(
                        pipeline[:-1].transform(batch), self.encoded_flag
                    )
        # A missing value turns a plain bool column into an object column.
        pipeline = self._fit(pd.DataFrame({"x": self.flag}))
        missing = pd.DataFrame({"x": pd.Series([np.nan, False], dtype=object)})
        np.testing.assert_array_equal(
            pipeline[:-1].transform(missing), [[0.0, 1.0], [1.0, 0.0]]
        )

    def test_numeric_bool_columns_are_zero_and_one(self) -> None:
        spec = TabularFeatureSpec(numeric=("x",), categorical=())
        pipeline = build_tabular_pipeline(
            LogisticRegression(), feature_spec=spec, scale_numeric=False
        )
        frame = pd.DataFrame({"x": self.flag})
        pipeline.fit(frame, self.target)
        np.testing.assert_array_equal(
            pipeline[:-1].transform(frame), self.encoded_flag[:, 1:]
        )

    def test_native_pipeline_passes_bool_columns_as_categories(self) -> None:
        for dtype in ("bool", "boolean"):
            frame = pd.DataFrame({"x": self.flag.astype(dtype)})
            pipeline = build_native_tabular_pipeline(
                _tree(), feature_spec=infer_tabular_feature_spec(frame)
            ).fit(frame, self.target)
            received = pipeline[:-1].transform(frame)["categorical__x"]
            with self.subTest(dtype=dtype):
                self.assertIsInstance(received.dtype, pd.CategoricalDtype)
                self.assertEqual(received.tolist(), self.flag.tolist())

    def test_dates_and_durations_are_encoded_next_to_any_dtype(self) -> None:
        neighbours = {
            "text": pd.Series(["a", "b"] * 3, dtype=object),
            "codes": pd.Series([1.0, 2.0, np.nan] * 2),
            "bool": self.flag,
            "boolean": self.flag.astype("boolean"),
        }
        with_missing = self.dates.copy()
        with_missing[3] = pd.NaT
        columns = {
            "datetime": with_missing,
            "timezone": with_missing.dt.tz_localize("UTC"),
            "category": with_missing.astype("category"),
            "timedelta": with_missing - pd.Timestamp("2020-01-01"),
            "period": with_missing.dt.to_period("D"),
        }
        is_first = np.array([1, 0, 1, 1, 0, 1], dtype=float)
        for label, column in columns.items():
            frames = [pd.DataFrame({"x": column})]
            frames += [pd.DataFrame({"x": column, "o": o}) for o in neighbours.values()]
            first = f"categorical__x_{column[0]}"
            for frame in frames:
                with self.subTest(column=label, block=frame.dtypes.to_dict()):
                    pipeline = self._fit(frame)
                    self.assertEqual(transformed_feature_names(pipeline)[0], first)
                    np.testing.assert_array_equal(
                        pipeline[:-1].transform(frame)[:, :2],
                        np.column_stack([is_first, 1 - is_first]),
                    )

    def test_group_of_entirely_missing_columns_is_dropped(self) -> None:
        age = pd.Series([20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
        empties = {
            "float": pd.Series([np.nan] * 6),
            "Int64": pd.Series([pd.NA] * 6, dtype="Int64"),
            "object": pd.Series([None] * 6, dtype=object),
            "datetime": pd.Series([pd.NaT] * 6, dtype="datetime64[ns]"),
        }
        frame = pd.DataFrame({"age": age, "sex": ["a", "b"] * 3, **empties})
        empty = tuple(empties)
        for spec, names in (
            (TabularFeatureSpec(("age",), empty), ["numeric__age"]),
            (
                TabularFeatureSpec(empty, ("sex",)),
                ["categorical__sex_a", "categorical__sex_b"],
            ),
        ):
            with self.subTest(spec=spec):
                with self.assertWarnsRegex(UserWarning, "float, Int64, object"):
                    pipeline = self._fit(frame, spec)
                self.assertEqual(transformed_feature_names(pipeline), names)
                restored = pickle.loads(pickle.dumps(pipeline))
                np.testing.assert_array_equal(
                    restored.predict_proba(frame), pipeline.predict_proba(frame)
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    clone(pipeline).fit(frame, self.target)

    def test_absent_column_still_raises_the_sklearn_error(self) -> None:
        spec = TabularFeatureSpec(numeric=(), categorical=("absent",))
        with self.assertRaisesRegex(ValueError, "columns? of the dataframe"):
            self._fit(pd.DataFrame({"x": self.flag}), spec)

    def test_set_output_works_with_bool_columns(self) -> None:
        frame = pd.DataFrame({"x": self.flag})
        pipeline = clone(self._fit(frame)).set_output(transform="pandas")
        output = pipeline.fit(frame, self.target)[:-1].transform(frame)
        self.assertEqual(output.columns.tolist(), transformed_feature_names(pipeline))
        np.testing.assert_array_equal(output.to_numpy(), self.encoded_flag)


if __name__ == "__main__":
    unittest.main()
