import pathlib
import json
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pro.evaluate_pcap_cohort import RUN, prepare_output_directory, resolve_capture, select_flows, summarize_metrics
from test_pcap_parser import classic_pcap


class PcapCohortEvaluatorTest(unittest.TestCase):
    def test_unknown_counts_as_malicious_miss_and_confusion_fourth_column(self):
        result = summarize_metrics(
            [2, 2, 2, 2],
            [2, 1, 2, 0],
            [False, True, False, False],
        )
        self.assertEqual(result["true_class_counts"]["Malicious DoH"], 4)
        self.assertEqual(result["malicious_doh_recall_including_unknown_as_miss"], 0.5)
        self.assertEqual(result["unknown_rate"], 0.25)
        self.assertIsNone(result["accuracy_three_class_unknown_is_error"])
        self.assertEqual(result["correct_label_rate_on_observed_cohort_unknown_is_error"], 0.5)
        self.assertEqual(result["confusion_matrix_3x4"][2], [1, 0, 2, 1])
        self.assertFalse(result["three_class_metrics_available"])
        self.assertIsNone(result["macro_f1_three_class_unknown_is_error"])

    def test_full_three_class_metrics_include_unknown_as_error(self):
        result = summarize_metrics(
            [0, 1, 2, 2],
            [0, 1, 2, 2],
            [False, False, False, True],
        )
        self.assertTrue(result["three_class_metrics_available"])
        self.assertEqual(result["accuracy_three_class_unknown_is_error"], 0.75)
        self.assertAlmostEqual(result["macro_f1_three_class_unknown_is_error"], 0.8888888888888888)

    def test_capture_path_must_remain_under_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "data"
            root.mkdir()
            (root / "ok.pcap").write_bytes(b"pcap")
            self.assertEqual(resolve_capture(root, "ok.pcap").name, "ok.pcap")
            with self.assertRaises(ValueError):
                resolve_capture(root, "../escape.pcap")

    def test_explicit_port_filter_does_not_label_other_capture_flows(self):
        flows = [
            {"protocol": "TCP", "source_port": 51000, "destination_port": 443},
            {"protocol": "TCP", "source_port": 8053, "destination_port": 50000},
            {"protocol": "UDP", "source_port": 53000, "destination_port": 53},
        ]
        selected = select_flows(flows, {"kind": "endpoint_port", "ports": [443], "protocols": ["TCP"]})
        self.assertEqual(selected, [flows[0]])
        with self.assertRaises(ValueError):
            select_flows(flows, {"kind": "endpoint_port", "ports": [], "protocols": ["TCP"]})

    def test_existing_output_artifacts_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            prepare_output_directory(output)
            (output / "RESULT.json").write_text("existing", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_output_directory(output)

    @unittest.skipUnless((RUN / "model.joblib").is_file(), "frozen direct3 model is not present")
    def test_synthetic_fixture_runs_through_frozen_cohort_pipeline(self):
        # This label exists only to exercise file-to-result plumbing. The
        # synthetic bytes do not represent a labeled real DoH/HTTPS capture.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            captures = root / "captures"
            captures.mkdir()
            (captures / "synthetic.pcap").write_bytes(classic_pcap())
            manifest = {
                "version": 1,
                "dataset_id": "synthetic-evaluator-plumbing-only",
                "source_url": "https://example.invalid/synthetic-test-fixture",
                "citation": "Synthetic test fixture; no dataset publication",
                "independence_basis": "No source dataset; synthetic bytes used only to test evaluator plumbing.",
                "label_unit": "capture_all_flows",
                "labeling_basis": "Synthetic label for test plumbing only, not protocol ground truth.",
                "captures": [{
                    "path": "synthetic.pcap",
                    "label": "Non-DoH",
                    "label_evidence": "Test-only synthetic label; not externally sourced.",
                    "flow_filter_basis": "Test fixture contains one generated TCP flow; this does not establish DoH semantics.",
                    "flow_filter": {"kind": "all"},
                }],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            script = pathlib.Path(__file__).resolve().parents[1] / "pro" / "evaluate_pcap_cohort.py"
            completed = subprocess.run(
                [sys.executable, str(script), "--manifest", str(manifest_path),
                 "--data-root", str(captures), "--output", str(root / "result")],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            saved = json.loads((root / "result" / "RESULT.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "completed_frozen_model_pcap_cohort")
            self.assertEqual(saved["metrics"]["rows"], 1)
            self.assertEqual(saved["dataset"]["captures"][0]["flows_used"], 1)
            self.assertEqual(saved["dataset"]["captures"][0]["flows_filtered_out"], 0)
            self.assertTrue((root / "result" / "predictions.csv").is_file())


if __name__ == "__main__":
    unittest.main()
