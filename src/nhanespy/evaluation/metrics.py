"""Reusable classification evaluation tables and binary screening metrics.

These helpers wrap scikit-learn metrics into small dictionaries or DataFrames
for reproducible workflows.

``prediction_metrics``, ``per_class_metrics_table``, ``confusion_matrix_table``
and ``calibration_by_confidence`` are unweighted, sample-level helpers.

``binary_screening_metrics``, ``threshold_for_specificity`` and
``threshold_for_sensitivity`` accept an optional ``sample_weight`` (for example
a pooled NHANES exam weight such as ``WTMEC2YR``) and return *weighted point
estimates*: each person counts by their weight. They do **not** compute
design-based variance (strata/PSU), standard errors, or confidence intervals,
and weighting alone does not make a model-fitting workflow design-correct.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

# Weights at or below this are treated as zero. Defensive: older loads of NHANES
# files can carry zero weights as ~5.4e-79 (see ``apply_special_codes``,
# ``tiny_zero_tolerance``). Weights are scale-free, so no other value is flagged.
_TINY_ZERO_WEIGHT = 1e-70
_TARGET_TOLERANCE = 1e-12

# Class labels may be strings or integers (for example 0/1 codes).
_Labels = Sequence[str | int] | np.ndarray | pd.Series


def prediction_metrics(
    y_true: _Labels,
    y_pred: _Labels,
) -> dict[str, float]:
    """Return common sample-level classification metrics.

    Parameters
    ----------
    y_true, y_pred
        True and predicted labels.

    Returns
    -------
    dict
        ``macro_f1`` and ``balanced_accuracy`` values.
    """

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def per_class_metrics_table(
    y_true: _Labels,
    y_pred: _Labels,
) -> pd.DataFrame:
    """Return per-class precision, recall, F1, and support.

    Returns
    -------
    pandas.DataFrame
        Columns are ``class``, ``precision``, ``recall``, ``f1``, and
        ``support``.
    """

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = []
    for label, metrics in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "class": label,
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1-score"]),
                "support": int(metrics["support"]),
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_table(
    y_true: _Labels,
    y_pred: _Labels,
    *,
    labels: Sequence[str | int] | None = None,
) -> pd.DataFrame:
    """Return a long-form confusion matrix table.

    Parameters
    ----------
    y_true, y_pred
        True and predicted labels.
    labels
        Optional label order. When omitted, labels are sorted from observed
        true and predicted values.

    Returns
    -------
    pandas.DataFrame
        Long-form table with ``true_label``, ``predicted_label``, and ``count``.
    """

    active_labels = list(labels or sorted(set(y_true) | set(y_pred)))
    matrix = confusion_matrix(y_true, y_pred, labels=active_labels)
    rows = []
    for true_index, true_label in enumerate(active_labels):
        for pred_index, predicted_label in enumerate(active_labels):
            rows.append(
                {
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": int(matrix[true_index, pred_index]),
                }
            )
    return pd.DataFrame(rows)


def calibration_by_confidence(
    probabilities: pd.DataFrame,
    y_true: _Labels,
    *,
    bins: int = 10,
) -> pd.DataFrame:
    """Return confidence-bin calibration diagnostics for class probabilities.

    Parameters
    ----------
    probabilities
        DataFrame whose columns are class labels and whose values are predicted
        probabilities.
    y_true
        True class labels, strings or integers, aligned to ``probabilities``
        by position (not by pandas index). Must have one label per row of
        ``probabilities``.
    bins
        Number of confidence bins.

    Returns
    -------
    pandas.DataFrame
        Confidence-bin diagnostics with counts, mean confidence, accuracy, and
        confidence error.

    Raises
    ------
    ValueError
        If ``y_true`` and ``probabilities`` have different numbers of rows.
    """

    if len(y_true) != len(probabilities):
        raise ValueError(
            "y_true and probabilities have different lengths "
            f"({len(y_true)} vs {len(probabilities)})."
        )
    if probabilities.empty:
        return pd.DataFrame(
            columns=[
                "bin",
                "n",
                "mean_confidence",
                "accuracy",
                "confidence_error",
            ]
        )

    true_series = pd.Series(y_true).reset_index(drop=True)
    predicted_label = probabilities.idxmax(axis=1).reset_index(drop=True)
    confidence = probabilities.max(axis=1).reset_index(drop=True)
    correct = predicted_label.eq(true_series)
    bin_ids = pd.cut(confidence, bins=bins, labels=False, include_lowest=True)
    rows = []
    for bin_id in sorted(bin_ids.dropna().unique()):
        mask = bin_ids.eq(bin_id)
        mean_confidence = float(confidence.loc[mask].mean())
        accuracy = float(correct.loc[mask].mean())
        rows.append(
            {
                "bin": int(bin_id),
                "n": int(mask.sum()),
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "confidence_error": accuracy - mean_confidence,
            }
        )
    return pd.DataFrame(rows)


def _prepare_binary_inputs(
    y_true: Any,
    score: Any,
    sample_weight: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Validate binary screening inputs.

    Returns ``(y, score, weight, weighted)`` as aligned 1-D arrays, with rows
    in input order. Inputs are aligned by position, not by pandas index.
    """

    y = np.asarray(y_true)
    scores = np.asarray(score)
    if y.ndim != 1 or scores.ndim != 1:
        raise ValueError("y_true and score must be one-dimensional.")
    if len(y) != len(scores):
        raise ValueError(
            f"y_true and score have different lengths ({len(y)} vs {len(scores)})."
        )
    if len(y) == 0:
        raise ValueError("y_true and score must not be empty.")
    try:
        y = y.astype(float)
        scores = scores.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true and score must be numeric.") from exc
    if np.isnan(y).any():
        raise ValueError("y_true contains missing values; drop them first.")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y_true must be binary with values 0/1 (or False/True).")
    if np.isnan(scores).any():
        raise ValueError("score contains missing values; drop or impute them first.")

    weighted = sample_weight is not None
    if weighted:
        try:
            weight = np.asarray(sample_weight, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("sample_weight must be numeric.") from exc
        if weight.shape != y.shape:
            raise ValueError(
                "sample_weight must be one-dimensional with the same length as y_true."
            )
        if np.isnan(weight).any():
            raise ValueError("sample_weight contains NaN.")
        if not np.isfinite(weight).all():
            raise ValueError("sample_weight contains infinite values.")
        if (weight < 0).any():
            raise ValueError("sample_weight contains negative values.")
        weight = np.where(weight <= _TINY_ZERO_WEIGHT, 0.0, weight)
    else:
        weight = np.ones(len(y), dtype=float)

    used = weight > 0
    if not (y[used] == 1).any() or not (y[used] == 0).any():
        raise ValueError(
            "Both classes need at least one row with positive weight; "
            "binary screening metrics are undefined otherwise."
        )
    return y, scores, weight, weighted


def binary_screening_metrics(
    y_true: Any,
    score: Any,
    *,
    threshold: float | None = None,
    sample_weight: Any | None = None,
) -> dict[str, float | int | bool]:
    """Return AUC, sensitivity, and specificity for a binary screening score.

    A row is called positive when ``score >= threshold``. Pass
    ``sample_weight`` to get survey-weighted point estimates; omit it for
    ordinary unweighted metrics. One call returns one weighting: call it twice
    (with and without weights) and stack the dicts with ``pd.DataFrame`` to
    compare them.

    Parameters
    ----------
    y_true
        Binary truth, coded 0/1 (or ``False``/``True``). Positive = 1.
    score
        Higher means more likely positive: a predicted probability, a decision
        function value, or a risk score such as the ADA points.
    threshold
        Cutoff for calling a row positive (``score >= threshold``). When
        ``None``, 0.5 is used if every score lies in ``[0, 1]``; otherwise a
        ``ValueError`` is raised because there is no sensible default for
        scores on other scales.
    sample_weight
        Optional per-row weights, for example a pooled NHANES exam weight.
        Aligned to ``y_true`` by position (not by pandas index). Negative, NaN,
        or infinite weights raise ``ValueError``. Zero weights are legitimate
        (people not examined) and simply contribute nothing; those rows are
        excluded from ``n_used`` and the class counts. Weights at or below
        ``1e-70`` (for example ~5e-79 zeros from older NHANES loads) are treated as
        zero. Weights are used as given and only their relative size matters,
        so normalized weights (``w / w.mean()``, summing to 1 or to n) are fine
        and rescaling all weights leaves the metrics unchanged.
        Each class must have at least one row with positive weight.

    Returns
    -------
    dict
        ``auc``, ``sensitivity``, ``specificity``, ``threshold`` (the cutoff
        actually used), ``weighted`` (bool), ``n`` (rows supplied), ``n_used``
        (rows with positive weight), ``n_positive`` and ``n_negative`` (among
        used rows), ``sum_weights``, ``sum_weights_positive`` and
        ``sum_weights_negative`` (all equal the plain counts when unweighted).

    Notes
    -----
    Point estimates only; no design-based variance or confidence intervals.
    The weighted AUC is scikit-learn's ``roc_auc_score(..., sample_weight=...)``.
    """

    y, scores, weight, weighted = _prepare_binary_inputs(y_true, score, sample_weight)
    if threshold is None:
        if scores.min() < 0 or scores.max() > 1:
            raise ValueError(
                "threshold is required when score values fall outside [0, 1]."
            )
        threshold = 0.5
    threshold = float(threshold)
    if np.isnan(threshold):
        raise ValueError("threshold must not be NaN.")

    used = weight > 0
    positive = (y == 1) & used
    negative = (y == 0) & used
    called_positive = scores >= threshold
    w_pos = float(weight[positive].sum())
    w_neg = float(weight[negative].sum())
    sensitivity = float(weight[positive & called_positive].sum() / w_pos)
    specificity = float(weight[negative & ~called_positive].sum() / w_neg)
    auc = float(
        roc_auc_score(
            y[used],
            scores[used],
            sample_weight=weight[used] if weighted else None,
        )
    )
    return {
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "threshold": threshold,
        "weighted": weighted,
        "n": int(len(y)),
        "n_used": int(used.sum()),
        "n_positive": int(positive.sum()),
        "n_negative": int(negative.sum()),
        "sum_weights": float(weight[used].sum()),
        "sum_weights_positive": w_pos,
        "sum_weights_negative": w_neg,
    }


def _check_target(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:  # also rejects NaN
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _rates_by_candidate(
    y: np.ndarray, scores: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sensitivity and specificity at each unique score used as cutoff."""

    used = weight > 0
    unique, inverse = np.unique(scores[used], return_inverse=True)
    pos_w = np.bincount(inverse, weights=weight[used] * (y[used] == 1))
    neg_w = np.bincount(inverse, weights=weight[used] * (y[used] == 0))
    below_pos = np.cumsum(pos_w) - pos_w
    below_neg = np.cumsum(neg_w) - neg_w
    sensitivity = 1.0 - below_pos / pos_w.sum()
    specificity = below_neg / neg_w.sum()
    return unique, sensitivity, specificity


def threshold_for_specificity(
    y_true: Any,
    score: Any,
    target_specificity: float,
    *,
    sample_weight: Any | None = None,
) -> float:
    """Return the cutoff with specificity at least a target, maximizing sensitivity.

    Uses the same rule as :func:`binary_screening_metrics`: positive when
    ``score >= threshold``. Candidate cutoffs are the observed scores (plus
    just above the maximum, which gives specificity 1). Among those with
    specificity ``>= target_specificity`` the lowest is returned, which has the
    highest sensitivity. Because scores are discrete, the achieved specificity
    can exceed the target; check it with :func:`binary_screening_metrics`.

    Parameters
    ----------
    y_true, score, sample_weight
        As in :func:`binary_screening_metrics`, including validation and the
        treatment of zero weights.
    target_specificity
        Desired specificity in ``[0, 1]``, for example the specificity of a
        reference score such as ADA.

    Returns
    -------
    float
        The cutoff.
    """

    target = _check_target(target_specificity, "target_specificity")
    y, scores, weight, _ = _prepare_binary_inputs(y_true, score, sample_weight)
    unique, _, specificity = _rates_by_candidate(y, scores, weight)
    candidates = np.append(unique, np.nextafter(unique[-1], np.inf))
    specificity = np.append(specificity, 1.0)
    return float(candidates[np.argmax(specificity >= target - _TARGET_TOLERANCE)])


def threshold_for_sensitivity(
    y_true: Any,
    score: Any,
    target_sensitivity: float,
    *,
    sample_weight: Any | None = None,
) -> float:
    """Return the cutoff with sensitivity at least a target, maximizing specificity.

    Mirror of :func:`threshold_for_specificity`: among observed-score cutoffs
    with sensitivity ``>= target_sensitivity`` the highest is returned, which
    has the highest specificity.

    Parameters
    ----------
    y_true, score, sample_weight
        As in :func:`binary_screening_metrics`.
    target_sensitivity
        Desired sensitivity in ``[0, 1]``.

    Returns
    -------
    float
        The cutoff.
    """

    target = _check_target(target_sensitivity, "target_sensitivity")
    y, scores, weight, _ = _prepare_binary_inputs(y_true, score, sample_weight)
    unique, sensitivity, _ = _rates_by_candidate(y, scores, weight)
    ok = sensitivity >= target - _TARGET_TOLERANCE
    return float(unique[np.flatnonzero(ok)[-1]])


__all__ = [
    "binary_screening_metrics",
    "calibration_by_confidence",
    "confusion_matrix_table",
    "per_class_metrics_table",
    "prediction_metrics",
    "threshold_for_sensitivity",
    "threshold_for_specificity",
]
