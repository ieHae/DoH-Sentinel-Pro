import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro.live_capture import LiveFlowManager


class LiveFlowManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = LiveFlowManager(max_flows=4, max_observations=16)

    def feed(self, src, dst, sport, dport, proto, flags, t, mono):
        return self.manager.feed(t, 100, (src, dst, proto, sport, dport, 80, b"payload", flags), mono)

    def test_tcp_flow_scored_only_after_observed_handshake_and_two_sided_close(self):
        sequence = [
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x02),
            ("1.1.1.1", "10.0.0.2", 443, 51000, 0x12),
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x10),
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x18),
            ("1.1.1.1", "10.0.0.2", 443, 51000, 0x18),
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x11),
            ("1.1.1.1", "10.0.0.2", 443, 51000, 0x11),
        ]
        completed = []
        for i, (src, dst, sport, dport, flags) in enumerate(sequence):
            rows, stop = self.feed(src, dst, sport, dport, 6, flags, 1000 + i * .01, i * .01)
            self.assertIsNone(stop)
            completed.extend(rows)
        self.assertEqual(len(completed), 1)
        flow = completed[0]
        self.assertTrue(flow["complete"])
        self.assertTrue(flow["model_eligible"])
        self.assertEqual(flow["protocol"], "TCP")
        self.assertEqual(flow["packets_forward"], 4)
        self.assertEqual(flow["packets_reverse"], 3)
        self.assertNotIn("payload", flow)
        self.assertTrue(all(isinstance(packet, tuple) and not any(isinstance(x, bytes) for x in packet)
                            for packet in self.manager.active.values() for packet in packet["packets"]))

    def test_capture_started_midstream_is_unknown(self):
        rows = []
        for i, (src, dst, sport, dport, flags) in enumerate([
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x18),
            ("1.1.1.1", "10.0.0.2", 443, 51000, 0x18),
            ("10.0.0.2", "1.1.1.1", 51000, 443, 0x11),
            ("1.1.1.1", "10.0.0.2", 443, 51000, 0x11),
        ]):
            done, _ = self.feed(src, dst, sport, dport, 6, flags, 1000 + i * .01, i * .01)
            rows.extend(done)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["model_eligible"])
        self.assertEqual(rows[0]["quality_reason"], "tcp_handshake_not_observed")

    def test_udp_flow_is_retained_as_unknown_after_idle_completion(self):
        for i, direction in enumerate([True, False, True, False]):
            if direction:
                src, dst, sport, dport = "10.0.0.2", "8.8.8.8", 55000, 443
            else:
                src, dst, sport, dport = "8.8.8.8", "10.0.0.2", 443, 55000
            self.feed(src, dst, sport, dport, 17, 0, 1000 + i, i)
        rows = self.manager.expire(44)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["model_eligible"])
        self.assertEqual(rows[0]["quality_reason"], "udp_quic_model_unverified")

    def test_session_end_flushes_open_tcp_as_unknown_and_memory_is_bounded(self):
        manager = LiveFlowManager(max_flows=2, max_observations=2)
        row = ("10.0.0.2", "1.1.1.1", 51000, 443, 6, 80, b"payload", 0x02)
        manager.feed(1, 100, row, 1)
        manager.feed(2, 100, row, 2)
        _, stop = manager.feed(3, 100, row, 3)
        self.assertEqual(stop, "packet_observation_memory_limit")
        self.assertLessEqual(manager.stats()["buffered_packet_observations"], 2)
        flushed = manager.expire(4, force_reason="stopped_by_user")
        self.assertEqual(len(flushed), 1)
        self.assertFalse(flushed[0]["model_eligible"])
        self.assertEqual(flushed[0]["completion_reason"], "stopped_by_user")
        self.assertEqual(manager.stats()["buffered_packet_observations"], 0)


if __name__ == "__main__":
    unittest.main()

