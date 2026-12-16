"""Tests for evaluation metric table helpers."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

from nhanespy.evaluation import (
    binary_screening_metrics,
    calibration_by_confidence,
    confusion_matrix_table,
    per_class_metrics_table,
    prediction_metrics,
    threshold_for_sensitivity,
    threshold_for_specificity,
)

# Hand-computed case. Positives: .35 (w1), .7 (w2), .9 (w3). Negatives: .1 (w1),
# .4 (w2), .6 (w1).
Y = [0, 0, 0, 1, 1, 1]
SCORE = [0.1, 0.4, 0.6, 0.35, 0.7, 0.9]
WEIGHT = [1, 2, 1, 1, 2, 3]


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

    def test_calibration_by_confidence_accepts_integer_labels(self) -> None:
        probabilities = pd.DataFrame({0: [0.8, 0.3, 0.4], 1: [0.2, 0.7, 0.6]})

        table = calibration_by_confidence(probabilities, [0, 1, 1], bins=2)

        self.assertEqual(int(table["n"].sum()), 3)
        # Predicted 0, 1, 1 against true 0, 1, 1: every row is correct.
        self.assertEqual(table["accuracy"].tolist(), [1.0] * len(table))

    def test_calibration_by_confidence_rejects_length_mismatch(self) -> None:
        probabilities = pd.DataFrame(
            {"Normal": [0.8, 0.3, 0.4], "Diabetes": [0.2, 0.7, 0.6]}
        )

        for y_true in (["Normal", "Diabetes"], ["Normal"] * 4, []):
            with self.subTest(n=len(y_true)):
                with self.assertRaisesRegex(ValueError, "different lengths"):
                    calibration_by_confidence(probabilities, y_true)
        with self.assertRaisesRegex(ValueError, "different lengths"):
            calibration_by_confidence(probabilities.iloc[0:0], ["Normal"])

    def test_calibration_by_confidence_empty_probabilities_schema(self) -> None:
        table = calibration_by_confidence(pd.DataFrame(), [], bins=2)

        self.assertTrue(table.empty)
        self.assertEqual(
            table.columns.tolist(),
            ["bin", "n", "mean_confidence", "accuracy", "confidence_error"],
        )


class BinaryScreeningMetricsTests(unittest.TestCase):
    def test_unweighted_hand_computed(self) -> None:
        result = binary_screening_metrics(Y, SCORE, threshold=0.5)

        self.assertAlmostEqual(result["auc"], 7 / 9)
        self.assertAlmostEqual(result["sensitivity"], 2 / 3)
        self.assertAlmostEqual(result["specificity"], 2 / 3)
        self.assertEqual(result["threshold"], 0.5)
        self.assertFalse(result["weighted"])
        self.assertEqual(
            (result["n"], result["n_used"], result["n_positive"], result["n_negative"]),
            (6, 6, 3, 3),
        )
        self.assertEqual(result["sum_weights"], 6.0)

    def test_weighted_hand_computed(self) -> None:
        result = binary_screening_metrics(Y, SCORE, threshold=0.5, sample_weight=WEIGHT)

        self.assertAlmostEqual(result["auc"], 21 / 24)
        self.assertAlmostEqual(result["sensitivity"], 5 / 6)
        self.assertAlmostEqual(result["specificity"], 3 / 4)
        self.assertTrue(result["weighted"])
        self.assertEqual(result["sum_weights"], 10.0)
        self.assertEqual(result["sum_weights_positive"], 6.0)
        self.assertEqual(result["sum_weights_negative"], 4.0)

    def test_matches_scikit_learn_on_random_data(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        score = np.round(rng.normal(size=300) + y, 1)  # ties on purpose
        weight = rng.uniform(1000, 50000, 300)
        for w in (None, weight):
            result = binary_screening_metrics(y, score, threshold=0.5, sample_weight=w)
            pred = (score >= 0.5).astype(int)
            self.assertAlmostEqual(
                result["auc"], roc_auc_score(y, score, sample_weight=w)
            )
            self.assertAlmostEqual(
                result["sensitivity"],
                recall_score(y, pred, pos_label=1, sample_weight=w),
            )
            self.assertAlmostEqual(
                result["specificity"],
                recall_score(y, pred, pos_label=0, sample_weight=w),
            )

    def test_constant_weights_equal_unweighted(self) -> None:
        plain = binary_screening_metrics(Y, SCORE, threshold=0.5)
        scaled = binary_screening_metrics(
            Y, SCORE, threshold=0.5, sample_weight=[7000.0] * 6
        )
        for key in ("auc", "sensitivity", "specificity"):
            self.assertAlmostEqual(plain[key], scaled[key])

    def test_zero_weights_equal_dropping_rows(self) -> None:
        y = Y + [1, 0]
        score = SCORE + [0.01, 0.99]
        weight = WEIGHT + [0, 0]
        with_zero = binary_screening_metrics(
            y, score, threshold=0.5, sample_weight=weight
        )
        dropped = binary_screening_metrics(
            Y, SCORE, threshold=0.5, sample_weight=WEIGHT
        )

        for key in ("auc", "sensitivity", "specificity", "sum_weights"):
            self.assertAlmostEqual(with_zero[key], dropped[key])
        self.assertEqual(with_zero["n"], 8)
        self.assertEqual(with_zero["n_used"], 6)
        self.assertEqual(with_zero["n_positive"], 3)
        self.assertEqual(with_zero["n_negative"], 3)

    def test_zero_and_fractional_weights_do_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            binary_screening_metrics(
                Y, SCORE, threshold=0.5, sample_weight=[0, 2, 1, 1, 2, 3]
            )
            binary_screening_metrics(
                Y, SCORE, threshold=0.5, sample_weight=[0.05, 0.2, 0.1, 0.1, 0.2, 0.3]
            )

    def test_rescaling_weights_leaves_metrics_unchanged(self) -> None:
        base = binary_screening_metrics(Y, SCORE, threshold=0.5, sample_weight=WEIGHT)
        w = np.asarray(WEIGHT, dtype=float)
        for scaled in (w / w.mean(), w / w.sum(), w * 12345.6):
            result = binary_screening_metrics(
                Y, SCORE, threshold=0.5, sample_weight=scaled
            )
            for key in ("auc", "sensitivity", "specificity"):
                self.assertAlmostEqual(result[key], base[key])
            self.assertEqual(
                threshold_for_specificity(Y, SCORE, 0.75, sample_weight=scaled), 0.6
            )

    def test_tiny_nhanes_zeroes_are_treated_as_zero(self) -> None:
        tiny = 5.397605346934028e-79
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with_tiny = binary_screening_metrics(
                Y + [1],
                SCORE + [0.01],
                threshold=0.5,
                sample_weight=WEIGHT + [tiny],
            )
        dropped = binary_screening_metrics(
            Y, SCORE, threshold=0.5, sample_weight=WEIGHT
        )

        self.assertEqual(with_tiny["n_used"], 6)
        self.assertAlmostEqual(with_tiny["sensitivity"], dropped["sensitivity"])

    def test_class_with_only_zero_weight_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Both classes"):
            binary_screening_metrics(
                Y, SCORE, threshold=0.5, sample_weight=[1, 1, 1, 0, 0, 0]
            )
        with self.assertRaisesRegex(ValueError, "Both classes"):
            binary_screening_metrics([1, 1], [0.2, 0.8], threshold=0.5)

    def test_bad_weights_raise(self) -> None:
        for bad, pattern in (
            ([1, 1, 1, 1, 1, -1], "negative"),
            ([1, 1, 1, 1, 1, np.nan], "NaN"),
            ([1, 1, 1, 1, 1, np.inf], "infinite"),
            ([1, 1, 1], "same length"),
        ):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, pattern):
                    binary_screening_metrics(Y, SCORE, threshold=0.5, sample_weight=bad)

    def test_bad_labels_and_scores_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "0/1"):
            binary_screening_metrics([0, 1, 2], [0.1, 0.5, 0.9], threshold=0.5)
        with self.assertRaisesRegex(ValueError, "missing"):
            binary_screening_metrics([0, 1, 0], [0.1, np.nan, 0.9], threshold=0.5)
        with self.assertRaisesRegex(ValueError, "missing"):
            binary_screening_metrics([0, np.nan, 1], [0.1, 0.5, 0.9], threshold=0.5)
        with self.assertRaisesRegex(ValueError, "different lengths"):
            binary_screening_metrics([0, 1], [0.1], threshold=0.5)

    def test_default_threshold_is_half_for_probabilities_only(self) -> None:
        self.assertEqual(binary_screening_metrics(Y, SCORE)["threshold"], 0.5)
        with self.assertRaisesRegex(ValueError, "threshold is required"):
            binary_screening_metrics([0, 1, 0, 1], [1, 6, 3, 7])

    def test_threshold_is_inclusive(self) -> None:
        result = binary_screening_metrics([0, 1, 0, 1], [3, 5, 5, 7], threshold=5)

        self.assertAlmostEqual(result["sensitivity"], 1.0)
        self.assertAlmostEqual(result["specificity"], 0.5)

    def test_accepts_pandas_and_bool_inputs(self) -> None:
        frame = pd.DataFrame(
            {"y": [False, False, False, True, True, True], "s": SCORE, "w": WEIGHT},
            index=list("abcdef"),
        )
        result = binary_screening_metrics(
            frame["y"], frame["s"], threshold=0.5, sample_weight=frame["w"]
        )

        self.assertAlmostEqual(result["sensitivity"], 5 / 6)


class ThresholdSelectionTests(unittest.TestCase):
    def test_specificity_target_hand_computed(self) -> None:
        # Weighted specificity at cutoff: .35/.4 -> 1/4, .6 -> 3/4, .7 -> 1.
        self.assertEqual(
            threshold_for_specificity(Y, SCORE, 0.75, sample_weight=WEIGHT), 0.6
        )
        self.assertEqual(threshold_for_specificity(Y, SCORE, 2 / 3), 0.6)
        self.assertEqual(threshold_for_specificity(Y, SCORE, 0.0), 0.1)
        self.assertEqual(threshold_for_specificity(Y, SCORE, 1.0), 0.7)

    def test_specificity_target_one_when_top_score_is_negative(self) -> None:
        threshold = threshold_for_specificity([1, 0], [0.2, 0.9], 1.0)

        self.assertGreater(threshold, 0.9)
        result = binary_screening_metrics([1, 0], [0.2, 0.9], threshold=threshold)
        self.assertEqual(result["specificity"], 1.0)

    def test_sensitivity_target_hand_computed(self) -> None:
        # Weighted sensitivity at cutoff: .35 -> 1, .7 -> 5/6, .9 -> 1/2.
        self.assertEqual(
            threshold_for_sensitivity(Y, SCORE, 0.8, sample_weight=WEIGHT), 0.7
        )
        self.assertEqual(
            threshold_for_sensitivity(Y, SCORE, 0.5, sample_weight=WEIGHT), 0.9
        )
        # Unweighted, 2/3 of positives are at or above .7, so 0.8 needs .35.
        self.assertEqual(threshold_for_sensitivity(Y, SCORE, 0.8), 0.35)
        self.assertEqual(threshold_for_sensitivity(Y, SCORE, 1.0), 0.35)

    def test_weights_change_the_chosen_threshold(self) -> None:
        self.assertNotEqual(
            threshold_for_specificity(Y, SCORE, 0.7),
            threshold_for_specificity(Y, SCORE, 0.7, sample_weight=[1, 5, 1, 1, 1, 1]),
        )

    def test_matches_brute_force_and_is_extreme(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 200)
        score = np.round(rng.normal(size=200) + y, 1)
        weight = rng.uniform(1000, 9000, 200)
        grid = np.append(np.unique(score), score.max() + 1.0)
        for target in (0.3, 0.5, 0.8, 0.95):
            t_spec = threshold_for_specificity(y, score, target, sample_weight=weight)
            specs = [
                binary_screening_metrics(y, score, threshold=t, sample_weight=weight)[
                    "specificity"
                ]
                for t in grid
            ]
            expected = min(t for t, v in zip(grid, specs, strict=True) if v >= target)
            self.assertEqual(t_spec, expected)
            t_sens = threshold_for_sensitivity(y, score, target, sample_weight=weight)
            senses = [
                binary_screening_metrics(y, score, threshold=t, sample_weight=weight)[
                    "sensitivity"
                ]
                for t in grid
            ]
            expected = max(t for t, v in zip(grid, senses, strict=True) if v >= target)
            self.assertEqual(t_sens, expected)

    def test_zero_weight_rows_do_not_affect_thresholds(self) -> None:
        threshold = threshold_for_specificity(
            Y + [0], SCORE + [0.8], 1.0, sample_weight=WEIGHT + [0]
        )

        self.assertEqual(threshold, 0.7)

    def test_target_out_of_range_and_bad_weights_raise(self) -> None:
        with self.assertRaises(ValueError):
            threshold_for_specificity(Y, SCORE, 1.2)
        with self.assertRaises(ValueError):
            threshold_for_sensitivity(Y, SCORE, float("nan"))
        with self.assertRaisesRegex(ValueError, "negative"):
            threshold_for_sensitivity(Y, SCORE, 0.5, sample_weight=[1, 1, 1, 1, 1, -1])


if __name__ == "__main__":
    unittest.main()
