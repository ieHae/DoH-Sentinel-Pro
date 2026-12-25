import unittest
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pro"))
from evaluate_korving_labeled_pcap import confusion_matrix, metrics_from_matrix, source_label


class LabeledPcapEvaluationTests(unittest.TestCase):
    def test_source_specific_port_roles(self):
        self.assertEqual(source_label("TCP", 49152, 443), (2, "malicious_doh_tcp443"))
        self.assertEqual(source_label("TCP", 8053, 49152), (0, "non_doh_http_tcp8053"))
        self.assertEqual(source_label("UDP", 53, 53000), (0, "non_doh_dns_udp53"))

    def test_unknown_ports_fail_closed(self):
        with self.assertRaises(ValueError):
            source_label("TCP", 49152, 8443)
        with self.assertRaises(ValueError):
            source_label("UDP", 5353, 53000)

    def test_unknown_is_an_error_and_malicious_miss(self):
        matrix = confusion_matrix([0, 0, 2, 2], [0, 3, 2, 1])
        metrics = metrics_from_matrix(matrix)
        self.assertEqual(metrics["accuracy_unknown_as_error"], 0.5)
        self.assertEqual(metrics["unknown_rows"], 1)
        self.assertEqual(metrics["malicious_missed_rows_including_unknown"], 1)
        self.assertEqual(metrics["absent_classes"], ["Benign DoH"])
        self.assertAlmostEqual(metrics["macro_f1_supported_classes_only"], 2.0 / 3.0)

    def test_zero_prediction_support_keeps_defined_supported_f1(self):
        matrix = confusion_matrix([0, 0, 2], [2, 2, 0])
        metrics = metrics_from_matrix(matrix)
        self.assertEqual(metrics["macro_f1_supported_classes_only"], 0.0)
        self.assertIsNone(metrics["per_class"]["Benign DoH"]["f1"])

    def test_label_and_prediction_dimensions_must_match(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0], [0, 1])


if __name__ == "__main__":
    unittest.main()
