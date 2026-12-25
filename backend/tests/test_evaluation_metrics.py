import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro.evaluation_metrics import multiclass_metrics_with_abstention


class AbstentionMetricTests(unittest.TestCase):
    def test_unknown_is_a_missed_prediction_in_accuracy_recall_and_matrix(self):
        result = multiclass_metrics_with_abstention(
            [0, 0, 1, 1, 2, 2], [0, 3, 1, 2, 3, 2]
        )
        self.assertAlmostEqual(result["accuracy"], 3.0 / 6.0)
        self.assertAlmostEqual(result["malicious_recall"], 1.0 / 2.0)
        self.assertEqual(result["unknown_count"], 2)
        self.assertTrue(result["unknown_as_error"])
        self.assertEqual(result["confusion_matrix_prediction_order"], [0, 1, 2, 3])
        self.assertEqual(result["confusion_matrix_rows_true_cols_pred"],
                         [[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 1]])

    def test_no_abstentions_preserve_normal_three_class_scores_and_fourth_column(self):
        result = multiclass_metrics_with_abstention([0, 1, 2], [0, 1, 2])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertEqual(result["unknown_count"], 0)
        self.assertEqual(result["confusion_matrix_rows_true_cols_pred"],
                         [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    def test_unknown_is_not_promoted_to_malicious(self):
        result = multiclass_metrics_with_abstention([2, 0], [3, 3])
        self.assertEqual(result["malicious_f1"], 0.0)
        self.assertEqual(result["malicious_recall"], 0.0)
        self.assertEqual(result["accuracy"], 0.0)

    def test_rejects_misaligned_arrays(self):
        with self.assertRaises(ValueError):
            multiclass_metrics_with_abstention([0, 1], [0])

    def test_rejects_invalid_true_or_prediction_codes(self):
        with self.assertRaises(ValueError):
            multiclass_metrics_with_abstention([4], [0])
        with self.assertRaises(ValueError):
            multiclass_metrics_with_abstention([0], [4])

    def test_rejects_overlapping_abstention_and_class_codes(self):
        with self.assertRaises(ValueError):
            multiclass_metrics_with_abstention([0], [0], class_labels=(0, 1, 2), abstain_label=2)


if __name__ == "__main__":
    unittest.main()
