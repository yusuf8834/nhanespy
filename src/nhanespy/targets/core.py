"""General, disease-agnostic categorical target definition.

Declare the variables that define a target (:class:`TargetComponent`), pass a
``classifier`` that turns those columns into class labels, and
:func:`derive_categorical_target` returns the labels plus leakage-exclusion
records for the target-defining variables. Studies supply their own components
and classifier; NHANESPy does not encode any specific outcome.

This is an experimental submodule API. Study repositories can keep
outcome-specific target rules outside NHANESPy; "define your own target" below
shows a minimal example::

    import pandas as pd
    from nhanespy.targets import TargetComponent, derive_categorical_target

    def classify(frame):
        sbp = pd.to_numeric(frame["BPXOSY1"], errors="coerce")
        labels = pd.Series(pd.NA, index=frame.index, dtype="string")
        labels.loc[sbp.lt(120)] = "Normal"
        labels.loc[sbp.ge(120)] = "Elevated"
        return labels

    result = derive_categorical_target(
        frame,
        components=[TargetComponent(role="systolic_bp", variable="BPXOSY1")],
        classifier=classify,
        target_name="bp_status",
        classes=["Normal", "Elevated"],
    )
    # result.target, result.leakage_exclusions, result.metadata
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

Classifier = Callable[[pd.DataFrame], "pd.Series"]


@dataclass(frozen=True, slots=True)
class TargetComponent:
    """A variable that helps define a target (and must be excluded as leakage).

    Parameters
    ----------
    role
        Human-readable role the variable plays in the target definition.
    variable
        Column name in the participant frame.
    source_table
        Optional source table name, recorded for provenance.
    description
        Optional free-text note.
    """

    role: str
    variable: str
    source_table: str | None = None
    description: str | None = None


@dataclass(frozen=True, slots=True)
class LeakageExclusion:
    """A predictor excluded because it defines or leaks the target."""

    variable: str
    source_table: str | None
    reason: str
    relationship: str


@dataclass(frozen=True, slots=True)
class TargetResult:
    """Derived target labels plus derivation metadata and leakage records."""

    target: pd.Series
    metadata: dict[str, Any]
    leakage_exclusions: tuple[LeakageExclusion, ...]


def leakage_exclusions_from_components(
    components: Sequence[TargetComponent],
    *,
    reason: str = "target_leakage",
) -> tuple[LeakageExclusion, ...]:
    """Return one leakage exclusion record per target-defining component."""

    return tuple(
        LeakageExclusion(
            variable=component.variable,
            source_table=component.source_table,
            reason=reason,
            relationship=component.role,
        )
        for component in components
    )


def derive_categorical_target(
    frame: pd.DataFrame,
    components: Sequence[TargetComponent],
    classifier: Classifier,
    *,
    target_name: str,
    classes: Sequence[str] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> TargetResult:
    """Derive a categorical target from declared components and a classifier.

    Parameters
    ----------
    frame
        Participant-level DataFrame containing the component columns.
    components
        The variables that define the target. Each is recorded as a leakage
        exclusion so it can be dropped from predictors.
    classifier
        Callable mapping ``frame`` to a pandas Series of class labels aligned to
        ``frame`` (use a missing value for unresolved rows).
    target_name
        Name assigned to the returned target series.
    classes
        Optional ordered class labels for the metadata. If omitted, the resolved
        labels are inferred (sorted) from the classifier output.
    extra_metadata
        Optional extra key/value pairs merged into the result metadata (for
        example the study-specific rule text).

    Returns
    -------
    TargetResult
        Target series, derivation metadata, and leakage exclusion records.

    Raises
    ------
    KeyError
        If any component variable is absent from ``frame``.
    TypeError
        If ``classifier`` does not return a pandas Series.
    """

    components = tuple(components)
    missing = [c.variable for c in components if c.variable not in frame.columns]
    if missing:
        raise KeyError("Missing target component columns: " + ", ".join(missing))

    labels = classifier(frame)
    if not isinstance(labels, pd.Series):
        raise TypeError("classifier must return a pandas Series of class labels")
    if not labels.index.equals(frame.index):
        raise ValueError(
            "classifier must return a Series aligned to the frame index"
        )

    target = labels.astype("string").rename(target_name)
    counts = {
        ("Unresolved" if pd.isna(label) else str(label)): int(count)
        for label, count in target.value_counts(dropna=False).items()
    }
    if classes is None:
        resolved_classes = sorted(str(x) for x in target.dropna().unique().tolist())
    else:
        resolved_classes = list(classes)

    metadata: dict[str, Any] = {
        "target_name": target_name,
        "classes": resolved_classes,
        "components": [asdict(component) for component in components],
        "counts": counts,
        "resolved_count": int(target.notna().sum()),
        "unresolved_count": int(target.isna().sum()),
    }
    if extra_metadata:
        metadata.update(dict(extra_metadata))

    return TargetResult(
        target=target,
        metadata=metadata,
        leakage_exclusions=leakage_exclusions_from_components(components),
    )


def apply_leakage_exclusions(
    frame: pd.DataFrame,
    exclusions: Sequence[LeakageExclusion],
    *,
    keep: Sequence[str] = ("SEQN",),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop leakage variables from a feature frame and return applied records.

    Parameters
    ----------
    frame
        Feature frame that may contain target-defining variables.
    exclusions
        Leakage records to apply.
    keep
        Variables preserved even if listed as exclusions (defaults to ``SEQN``).

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Filtered feature frame and a table of the exclusion records applied.
    """

    keep_set = set(keep)
    excluded_variables = {exclusion.variable for exclusion in exclusions}
    drop_columns = [
        column
        for column in frame.columns
        if column in excluded_variables and column not in keep_set
    ]
    filtered = frame.drop(columns=drop_columns)
    records = [
        asdict(exclusion)
        for exclusion in exclusions
        if exclusion.variable in frame.columns and exclusion.variable not in keep_set
    ]
    return filtered, pd.DataFrame(records)


__all__ = [
    "Classifier",
    "LeakageExclusion",
    "TargetComponent",
    "TargetResult",
    "apply_leakage_exclusions",
    "derive_categorical_target",
    "leakage_exclusions_from_components",
]
