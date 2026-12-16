"""Scikit-learn helpers for tabular NHANES workflows.

These stable public helpers provide a small bridge between pandas DataFrames
and sklearn estimators. Random seeds and model hyperparameters remain the
responsibility of the estimator or caller configuration.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils import check_array


@dataclass(frozen=True, slots=True)
class TabularFeatureSpec:
    """Numeric and categorical feature split for tabular preprocessing."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]


def split_features_target(
    frame: pd.DataFrame,
    *,
    target: str,
    features: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix and target vector from a model matrix.

    Parameters
    ----------
    frame
        Model matrix containing features and target.
    target
        Target column name.
    features
        Optional ordered feature list. When omitted, all non-target columns are
        used.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series]
        Feature matrix copy and target series copy.
    """

    if target not in frame.columns:
        raise KeyError(f"Target column is not present: {target}")
    if features is None:
        selected = [column for column in frame.columns if column != target]
    else:
        selected = list(dict.fromkeys(features))

    missing = [column for column in selected if column not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Feature columns are not present: {joined}")
    return frame.loc[:, selected].copy(), frame[target].copy()


def infer_tabular_feature_spec(
    frame: pd.DataFrame,
    *,
    categorical_max_unique: int = 20,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> TabularFeatureSpec:
    """Infer categorical and numeric feature groups for sklearn preprocessing.

    Numeric columns with at most ``categorical_max_unique`` observed values are
    treated as categorical unless overridden.

    Raises
    ------
    ValueError
        If numeric and categorical overrides overlap.
    KeyError
        If override columns are missing from ``frame``.
    """

    numeric_overrides = tuple(dict.fromkeys(numeric_features or ()))
    categorical_overrides = tuple(dict.fromkeys(categorical_features or ()))
    overlap = sorted(set(numeric_overrides) & set(categorical_overrides))
    if overlap:
        joined = ", ".join(overlap)
        raise ValueError(f"Feature type overrides conflict: {joined}")

    missing = sorted(
        (set(numeric_overrides) | set(categorical_overrides)) - set(frame.columns)
    )
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Feature type override columns are not present: {joined}")

    numeric: list[str] = []
    categorical: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if column in numeric_overrides:
            numeric.append(column)
        elif column in categorical_overrides:
            categorical.append(column)
        elif pd.api.types.is_bool_dtype(series):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            unique_count = int(series.nunique(dropna=True))
            if unique_count <= categorical_max_unique:
                categorical.append(column)
            else:
                numeric.append(column)
        else:
            categorical.append(column)
    return TabularFeatureSpec(numeric=tuple(numeric), categorical=tuple(categorical))


def _holds_text(dtype: object) -> bool:
    """Return whether a column dtype, or its categories' dtype, is text."""

    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    return pd.api.types.is_string_dtype(dtype)


def _to_array_with_nan(X: object) -> object:
    """Convert columns to one array in which every missing value is ``np.nan``.

    ``SimpleImputer`` looks for a single marker, ``np.nan``. In object data it
    keeps ``None`` as a value and raises ``TypeError`` on ``pd.NA``.

    The conversion is the one ``SimpleImputer`` itself applies, so the values,
    and the one-hot names made from them, are the same as without this step.
    """

    if isinstance(X, pd.DataFrame):
        # check_array tries to cast text to float when it sits next to a
        # nullable or boolean column, unless the text has object dtype.
        X = X.astype({name: object for name in X if _holds_text(X[name].dtype)})
    array = check_array(X, accept_sparse="csc", dtype=None, ensure_all_finite=False)
    if array.dtype == object:
        array = np.where(pd.isna(array), np.nan, array)
    return array


def _categories_to_array_with_nan(X: object) -> object:
    """Convert categorical columns to one array ``SimpleImputer`` accepts.

    ``SimpleImputer`` rejects boolean, datetime, and timedelta arrays, and some
    dtypes, such as datetime and float, have no common NumPy dtype. Those blocks
    are converted value by value instead, as happens to any block that holds a
    text column. Every other block keeps the conversion, and so the one-hot
    names, of ``_to_array_with_nan``.
    """

    try:
        array = _to_array_with_nan(X)
    except (TypeError, ValueError):
        pass
    else:
        if array.dtype.kind not in "bmM":
            return array
    return _to_array_with_nan(X.astype(object))


def _observed_columns(X: pd.DataFrame, *, columns: Sequence[str]) -> list[str]:
    """Return ``columns``, or no columns when all of them are entirely missing.

    ``SimpleImputer`` drops entirely missing columns, and the encoder and scaler
    after it raise an error when none are left.
    """

    if all(name in X and X[name].isna().all() for name in columns):
        warnings.warn(
            "Skipping features without any observed values: "
            + ", ".join(map(str, columns)),
            UserWarning,
            stacklevel=2,
        )
        return []
    return list(columns)


def _replace_na_in_object_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Replace missing values in object columns with ``np.nan``.

    Estimators convert object columns with ``float()``, which rejects ``pd.NA``.
    Columns of any other dtype are returned unchanged.
    """

    columns = [name for name in X if X[name].dtype == object]
    if columns:
        X = X.copy()
        for name in columns:
            X.loc[X[name].isna(), name] = np.nan
    return X


def _missing_to_nan_step(
    convert: Callable[[object], object],
) -> tuple[str, FunctionTransformer]:
    return "missing", FunctionTransformer(convert, feature_names_out="one-to-one")


def build_tabular_pipeline(
    estimator: object,
    *,
    feature_spec: TabularFeatureSpec,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a sklearn pipeline with imputation, encoding, and an estimator.

    Parameters
    ----------
    estimator
        Final sklearn-compatible estimator.
    feature_spec
        Numeric and categorical feature columns.
    scale_numeric
        Whether to standardize numeric features after median imputation.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline with ``preprocessor`` and ``model`` steps.

    See Also
    --------
    build_native_tabular_pipeline
        Skips imputation, scaling, and one-hot encoding, for estimators that
        handle missing values and categories themselves.

    Notes
    -----
    ``np.nan``, ``None``, ``pd.NA``, and ``pd.NaT`` all count as missing. Numeric
    columns are imputed with the median and categorical columns with the most
    frequent value, so a missing value never becomes a category of its own. A
    column with no observed value in ``fit`` is dropped.

    A true/false categorical column ``x`` gives the features ``x_False`` and
    ``x_True``, both on its own and next to text columns. When the categorical
    columns are all numeric, boolean, or nullable ``boolean``, and not all plain
    ``bool``, they are converted to numbers together and the names are ``x_0.0``
    and ``x_1.0`` (``x_0`` and ``x_1`` next to integers without missing values).

    Datetime and timedelta categorical columns get one feature per distinct
    value, such as ``x_2020-01-31 00:00:00``. Convert them to a number, or to a
    coarser value such as the year, when that is not what you want.
    """

    numeric_steps: list[tuple[str, object]] = [
        _missing_to_nan_step(_to_array_with_nan),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, object, Callable[[pd.DataFrame], list[str]]]] = []
    if feature_spec.numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(numeric_steps),
                partial(_observed_columns, columns=feature_spec.numeric),
            )
        )
    if feature_spec.categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        _missing_to_nan_step(_categories_to_array_with_nan),
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                partial(_observed_columns, columns=feature_spec.categorical),
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


class _CategoryDtypeEncoder(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cast columns to pandas ``category`` dtype with categories learned in ``fit``.

    A plain ``astype("category")`` derives the categories from whichever rows it
    is given. A prediction batch whose text column is entirely NaN then becomes a
    float category, which ``HistGradientBoostingClassifier`` cannot compare with
    the text categories it was fitted on. Values not seen in ``fit`` become
    missing.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> _CategoryDtypeEncoder:
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        # Going through object keeps pandas' nullable dtypes from leaving a
        # ``pd.NA`` in the categories' dtype, which sklearn's encoders reject.
        self.categories_ = {
            column: pd.Categorical(X[column].astype(object)).categories
            for column in X.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                column: pd.Categorical.from_codes(
                    categories.get_indexer(X[column].astype(object)),
                    categories=categories,
                )
                for column, categories in self.categories_.items()
            },
            index=X.index,
        )


def build_native_tabular_pipeline(
    estimator: object,
    *,
    feature_spec: TabularFeatureSpec,
) -> Pipeline:
    """Build a pipeline for estimators that handle missing values and categories.

    Numeric columns reach the estimator unchanged, with their missing values
    (written as ``np.nan`` in object columns).
    Categorical columns, whether text or numeric codes, reach it as pandas
    ``category`` columns, with missing values kept. Nothing is imputed, scaled,
    or one-hot encoded. Columns not in ``feature_spec`` are dropped.

    Parameters
    ----------
    estimator
        Final sklearn-compatible estimator. It must accept missing values and
        treat pandas ``category`` columns as categorical, as
        ``HistGradientBoostingClassifier`` and ``HistGradientBoostingRegressor``
        do with their default ``categorical_features="from_dtype"``.
    feature_spec
        Numeric and categorical feature columns.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline with ``preprocessor`` and ``model`` steps.

    See Also
    --------
    build_tabular_pipeline
        Imputes and one-hot encodes, for estimators that need complete numeric
        input.

    Notes
    -----
    Categories are learned when the pipeline is fitted. A category first seen at
    prediction time is passed to the estimator as missing.

    An estimator that ignores the ``category`` dtype, including a histogram
    gradient boosting model with ``categorical_features=None``, would read
    numeric codes as amounts. Use :func:`build_tabular_pipeline` for those.

    Histogram gradient boosting accepts at most ``max_bins`` (255 by default)
    categories per column and raises ``ValueError`` in ``fit`` above that.

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.ensemble import HistGradientBoostingClassifier
    >>> from nhanespy.ml import TabularFeatureSpec, build_native_tabular_pipeline
    >>> X = pd.DataFrame(
    ...     {
    ...         "BMXBMI": [22.5, None, 31.0, 27.4],
    ...         "smoking": ["never", "former", None, "current"],
    ...         "RIAGENDR": [1.0, 2.0, 2.0, None],
    ...     }
    ... )
    >>> y = [0, 0, 1, 1]
    >>> pipe = build_native_tabular_pipeline(
    ...     HistGradientBoostingClassifier(random_state=30),
    ...     feature_spec=TabularFeatureSpec(
    ...         numeric=("BMXBMI",), categorical=("smoking", "RIAGENDR")
    ...     ),
    ... )
    >>> pipe = pipe.fit(X, y, model__sample_weight=[1.0, 2.0, 1.5, 0.5])
    >>> pipe.named_steps["model"].is_categorical_.tolist()
    [False, True, True]
    """

    transformers: list[tuple[str, object, Sequence[str]]] = []
    if feature_spec.numeric:
        replace_na = FunctionTransformer(
            _replace_na_in_object_columns, feature_names_out="one-to-one"
        )
        transformers.append(("numeric", replace_na, feature_spec.numeric))
    if feature_spec.categorical:
        transformers.append(
            ("categorical", _CategoryDtypeEncoder(), feature_spec.categorical)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    # The default NumPy output would lose the ``category`` dtype.
    preprocessor.set_output(transform="pandas")
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Return transformed feature names for a fitted tabular pipeline.

    Returns an empty list when the pipeline has no ``preprocessor`` step or the
    preprocessor does not expose feature names.
    """

    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        return []
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except AttributeError:
        return []


__all__ = [
    "TabularFeatureSpec",
    "build_native_tabular_pipeline",
    "build_tabular_pipeline",
    "infer_tabular_feature_spec",
    "split_features_target",
    "transformed_feature_names",
]
