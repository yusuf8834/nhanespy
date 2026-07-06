"""Tests for evaluation metric table helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from nhanespy.evaluation import (
    calibration_by_confidence,
    confusion_matrix_table,
    per_class_metrics_table,
    prediction_metrics,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_prediction_metrics_returns_macro_metrics(self) -> None:
        metrics = prediction_metrics(
            ["Normal", "Normal", "Diabetes"],
            ["Normal", "Diabetes", "Diabetes"],
        )

        self.assertIn("macro_f1", metrics)
        self.assertIn("balanced_accuracy", metrics)

    def test_per_class_metrics_table_has_one_row_per_class(self) -> None:
        table = per_class_metrics_table(
            ["Normal", "Normal", "Diabetes"],
            ["Normal", "Diabetes", "Diabetes"],
        )

        self.assertEqual(set(table["class"]), {"Normal", "Diabetes"})
        self.assertTrue({"precision", "recall", "f1", "support"} <= set(table))

    def test_confusion_matrix_table_is_long_form(self) -> None:
        table = confusion_matrix_table(
            ["Normal", "Diabetes"],
            ["Normal", "Normal"],
            labels=["Diabetes", "Normal"],
        )

        self.assertEqual(table.shape[0], 4)
        self.assertEqual(int(table["count"].sum()), 2)

    def test_calibration_by_confidence_bins_probabilities(self) -> None:
        probabilities = pd.DataFrame(
            {
                "Normal": [0.8, 0.3, 0.4],
                "Diabetes": [0.2, 0.7, 0.6],
            }
        )

        table = calibration_by_confidence(
            probabilities,
            ["Normal", "Diabetes", "Normal"],
            bins=2,
        )

        self.assertGreaterEqual(table.shape[0], 1)
        self.assertTrue({"mean_confidence", "accuracy"} <= set(table))

    def test_calibration_by_confidence_empty_probabilities_schema(self) -> None:
        table = calibration_by_confidence(pd.DataFrame(), [], bins=2)

        self.assertTrue(table.empty)
        self.assertEqual(
            table.columns.tolist(),
            ["bin", "n", "mean_confidence", "accuracy", "confidence_error"],
        )


if __name__ == "__main__":
    unittest.main()
