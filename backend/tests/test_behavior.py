import sys
import pathlib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro.behavior import build_investigations


def row(index, prediction, source, when, probability):
    return {"row_index": index, "l1_label": "DoH", "l2_label": prediction,
            "l2_probability": probability,
            "metadata_json": __import__("json").dumps({"SourceIP": source,
                "DestinationIP": "203.0.113.4", "TimeStamp": when})}


class BehaviorClusterTests(unittest.TestCase):
    def test_host_and_time_window_group_related_flows(self):
        rows = [row(0, "Malicious", "10.0.0.1", "2026-01-01T00:00:00Z", .95),
                row(1, "Benign", "10.0.0.1", "2026-01-01T00:05:00Z", .80),
                row(2, "Malicious", "10.0.0.1", "2026-01-01T00:20:00Z", .91)]
        cases = build_investigations(rows, "session-a", "bilstm")
        self.assertEqual(len(cases), 2)
        first = next(case for case in cases if case["related_flow_count"] == 2)
        self.assertEqual(first["alert_flow_count"], 1)
        self.assertEqual(first["prediction_counts"], {"Malicious": 1, "Benign": 1})
        self.assertEqual(first["confidence_max"], .95)
        self.assertIn("not a confirmed compromise", first["claim_boundary"].lower())

    def test_distinct_hosts_do_not_merge(self):
        cases = build_investigations([row(0, "Malicious", "10.0.0.1", None, .9),
                                      row(1, "Malicious", "10.0.0.2", None, .9)], "s", "m")
        self.assertEqual(len(cases), 2)

    def test_missing_endpoint_does_not_merge_unrelated_rows(self):
        rows = [{"row_index": 1, "l2_label": "Malicious", "l2_probability": .8,
                 "metadata_json": "{}"},
                {"row_index": 2, "l2_label": "Malicious", "l2_probability": .8,
                 "metadata_json": "{}"}]
        self.assertEqual(len(build_investigations(rows, "s", "m")), 2)

    def test_notes_are_attached_by_opaque_case_key(self):
        source = "192.0.2.44"
        initial = build_investigations([row(1, "Malicious", source, None, .8)], "s", "m")
        key = initial[0]["case_key"]
        updated = build_investigations([row(1, "Malicious", source, None, .8)], "s", "m",
                                       {key: {"review_status": "investigating", "notes": "check host"}})
        self.assertEqual(updated[0]["review_status"], "investigating")
        self.assertEqual(updated[0]["analyst_notes"], "check host")
        self.assertNotIn(source, key)

    def test_invalid_gap_rejected(self):
        with self.assertRaises(ValueError):
            build_investigations([], "s", "m", gap_seconds=0)


if __name__ == "__main__":
    unittest.main()
