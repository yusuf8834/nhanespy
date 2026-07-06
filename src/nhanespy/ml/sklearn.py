"""Scikit-learn helpers for tabular NHANES workflows.

These stable public helpers provide a small bridge between pandas DataFrames
and sklearn estimators. Random seeds and model hyperparameters remain the
responsibility of the estimator or caller configuration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
    """

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, object, Sequence[str]]] = []
    if feature_spec.numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), feature_spec.numeric))
    if feature_spec.categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                feature_spec.categorical,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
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
    "build_tabular_pipeline",
    "infer_tabular_feature_spec",
    "split_features_target",
    "transformed_feature_names",
]
