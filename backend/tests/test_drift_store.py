import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pro.drift_store import append_observation, recent_observations


def event(index=1):
    return {
        "created_at": "2026-12-14T12:00:%02d" % index,
        "run_id": "pro-direct3-rf-v1",
        "schema": "cira-28-direct3-v1",
        "rows": index * 10,
        "unknown_rate": 0.01,
        "drift_status": "attention",
        "high_psi_features": 1,
        "attention_psi_features": 3,
        "scored": False,
    }


class DriftStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = pathlib.Path(self.temp.name) / "monitor.sqlite3"

    def tearDown(self):
        self.temp.cleanup()

    def test_empty_or_missing_database_returns_no_events(self):
        self.assertEqual(recent_observations(self.db), [])

    def test_observation_survives_new_database_connection(self):
        observation_id = append_observation(self.db, event())
        self.assertEqual(observation_id, 1)
        events = recent_observations(self.db)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["run_id"], "pro-direct3-rf-v1")
        self.assertEqual(events[0]["rows"], 10)
        self.assertFalse(events[0]["scored"])

    def test_results_are_oldest_to_newest_and_limit_is_bounded(self):
        for index in range(1, 5):
            append_observation(self.db, event(index), retain=3)
        events = recent_observations(self.db, limit=3)
        self.assertEqual([x["rows"] for x in events], [20, 30, 40])
        self.assertEqual(len(recent_observations(self.db, limit=2)), 2)

    def test_storage_is_aggregate_only_and_does_not_echo_unapproved_fields(self):
        value = event()
        value.update({"filename": "private.csv", "source_ip": "192.0.2.1", "raw_rows": [{"x": 1}]})
        append_observation(self.db, value)
        saved = recent_observations(self.db)[0]
        self.assertNotIn("filename", saved)
        self.assertNotIn("source_ip", saved)
        self.assertNotIn("raw_rows", saved)
        self.assertEqual(set(saved), {
            "id", "created_at", "run_id", "schema", "rows", "unknown_rate",
            "drift_status", "high_psi_features", "attention_psi_features", "scored"
        })

    def test_rejects_invalid_rates_counts_and_retention(self):
        for rate in (-0.1, 1.1, float("nan")):
            value = event(); value["unknown_rate"] = rate
            with self.assertRaises(ValueError):
                append_observation(self.db, value)
        value = event(); value["rows"] = -1
        with self.assertRaises(ValueError):
            append_observation(self.db, value)
        with self.assertRaises(ValueError):
            append_observation(self.db, event(), retain=0)


if __name__ == "__main__":
    unittest.main()
