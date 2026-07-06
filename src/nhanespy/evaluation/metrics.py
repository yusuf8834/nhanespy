"""Reusable sample-level classification evaluation tables.

These helpers wrap scikit-learn metrics into small dictionaries or DataFrames
for reproducible workflows. They do not implement NHANES survey-weighted model
evaluation or design-based variance estimation.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def prediction_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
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
    y_true: Sequence[str],
    y_pred: Sequence[str],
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


__all__ = [
    "calibration_by_confidence",
    "confusion_matrix_table",
    "per_class_metrics_table",
    "prediction_metrics",
]


def confusion_matrix_table(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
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
    y_true: Sequence[str],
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
        True class labels aligned to ``probabilities``.
    bins
        Number of confidence bins.

    Returns
    -------
    pandas.DataFrame
        Confidence-bin diagnostics with counts, mean confidence, accuracy, and
        confidence error.
    """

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
