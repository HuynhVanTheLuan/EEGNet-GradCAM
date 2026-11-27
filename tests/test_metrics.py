import unittest

from src.evaluation.metrics import compute_window_metrics


class WindowMetricsTests(unittest.TestCase):
    def test_compute_window_metrics_counts_each_window(self):
        # TN=2, FP=1, FN=1, TP=2 across six independent windows.
        result = compute_window_metrics([0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1])
        self.assertAlmostEqual(result["sensitivity"], 2 / 3)
        self.assertAlmostEqual(result["specificity"], 2 / 3)
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertAlmostEqual(result["accuracy"], 4 / 6)

    def test_compute_window_metrics_rejects_invalid_labels(self):
        invalid_inputs = [
            ([], []), ([0, 1], [0]), ([[0], [1]], [[0], [1]]), ([0, 2], [0, 1]),
        ]
        for y_true, y_pred in invalid_inputs:
            with self.subTest(y_true=y_true, y_pred=y_pred):
                with self.assertRaises(ValueError):
                    compute_window_metrics(y_true, y_pred)

    def test_compute_window_metrics_handles_missing_class(self):
        result = compute_window_metrics([0, 0], [0, 1])
        self.assertEqual(result["sensitivity"], 0.0)
        self.assertAlmostEqual(result["specificity"], 0.5)
        self.assertEqual(result["f1"], 0.0)
