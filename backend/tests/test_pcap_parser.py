import struct
import json
import unittest
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pro.pcap import analyze_bytes, FEATURES, _decode_packet
from pro.dohmeter_pcap import analyze_bytes as analyze_dohmeter_bytes, FEATURES as DOHMETER_FEATURES
from pro.live_capture import capture as live_capture


def ipv4_tcp(src, dst, sport, dport, payload=b"hello"):
    tcp = struct.pack("!HHIIHHHH", sport, dport, 1, 0, (5 << 12) | 0x18, 4096, 0, 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 1, 0, 64, 6, 0,
                     bytes(map(int, src.split("."))), bytes(map(int, dst.split("."))))
    eth = b"\x00" * 12 + struct.pack("!H", 0x0800)
    return eth + ip + tcp


def classic_pcap():
    packets = [(100, ipv4_tcp("10.0.0.2", "1.1.1.1", 50000, 443)),
               (100.25, ipv4_tcp("1.1.1.1", "10.0.0.2", 443, 50000, b"response"))]
    out = bytearray(b"\xd4\xc3\xb2\xa1" + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 1))
    for ts, pkt in packets:
        sec = int(ts); usec = int((ts - sec) * 1e6)
        out.extend(struct.pack("<IIII", sec, usec, len(pkt), len(pkt))); out.extend(pkt)
    return bytes(out)


def loopback_pcap():
    ip_packet = ipv4_tcp("127.0.0.1", "127.0.0.1", 50000, 443)[14:]
    packet = struct.pack("<I", 2) + ip_packet  # BSD NULL family AF_INET
    out = bytearray(b"\xd4\xc3\xb2\xa1" + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 0))
    out.extend(struct.pack("<IIII", 100, 250000, len(packet), len(packet)))
    out.extend(packet)
    return bytes(out)


def block(kind, body):
    pad = body + b"\x00" * ((-len(body)) % 4)
    length = 12 + len(pad)
    return struct.pack("<II", kind, length) + pad + struct.pack("<I", length)


def pcapng():
    shb = block(0x0A0D0D0A, b"\x4d\x3c\x2b\x1a" + struct.pack("<HHq", 1, 0, -1))
    idb = block(1, struct.pack("<HHI", 1, 0, 65535) + b"\x00\x00\x00\x00")
    pkt = ipv4_tcp("192.0.2.1", "8.8.8.8", 51000, 443)
    epb = block(6, struct.pack("<IIIII", 0, 0, 1000000, len(pkt), len(pkt)) + pkt)
    return shb + idb + epb


class PcapParserTest(unittest.TestCase):
    def test_optional_tcp_flag_decode_preserves_existing_packet_contract(self):
        raw = ipv4_tcp("10.0.0.2", "1.1.1.1", 51000, 443)
        decoded = _decode_packet(raw, 1)
        detailed = _decode_packet(raw, 1, include_tcp_flags=True)
        self.assertEqual(len(decoded), 7)
        self.assertEqual(len(detailed), 8)
        self.assertEqual(detailed[7], 0x18)

    def test_classic_pcap_bidirectional_flow(self):
        result = analyze_bytes(classic_pcap())
        self.assertEqual(result["packets_seen"], 2)
        self.assertEqual(result["flow_count"], 1)
        f = result["flows"][0]
        self.assertEqual((f["packets_forward"], f["packets_reverse"]), (1, 1))
        self.assertEqual((f["source_ip"], f["destination_ip"]), ("10.0.0.2", "1.1.1.1"))
        self.assertEqual(f["destination_port"], 443)
        self.assertTrue(f["encrypted_dns_candidate"])
        self.assertAlmostEqual(f["duration_seconds"], .25, places=5)
        self.assertEqual(len(FEATURES), 15)
        self.assertEqual(result["classification_status"], "not_run_no_compatible_pcap_model")

    def test_pcapng_enhanced_packet(self):
        result = analyze_bytes(pcapng())
        self.assertEqual(result["packets_seen"], 1)
        self.assertEqual(result["flow_count"], 1)
        self.assertEqual(result["flows"][0]["protocol"], "TCP")

    def test_windows_loopback_null_linktype_parses(self):
        result = analyze_bytes(loopback_pcap())
        self.assertEqual(result["flow_count"], 1)
        self.assertTrue(result["flows"][0]["encrypted_dns_candidate"])

    def test_live_capture_requires_explicit_consent_and_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "consent"):
            live_capture("not-an-interface", 1, False)
        with self.assertRaisesRegex(ValueError, "between 1 and 300"):
            live_capture("not-an-interface", 301, True)

    def test_dohmeter_feature_formulas_match_documented_source(self):
        result = analyze_dohmeter_bytes(classic_pcap())
        self.assertEqual(result["schema"], "dohmeter-cira-28-v1")
        self.assertEqual(result["flow_count"], 1)
        self.assertEqual(len(DOHMETER_FEATURES), 28)
        app_root = pathlib.Path(__file__).resolve().parents[2]
        model_features = json.loads((app_root / "models/layer2/bilstm/preprocessing.json").read_text(encoding="utf-8"))["features"]
        self.assertEqual(DOHMETER_FEATURES, model_features)
        f = result["flows"][0]
        x = f["features"]
        self.assertEqual((x["FlowBytesSent"], x["FlowBytesReceived"]), (59, 62))
        self.assertAlmostEqual(x["FlowSentRate"], 236.0)
        self.assertAlmostEqual(x["FlowReceivedRate"], 248.0)
        self.assertAlmostEqual(x["PacketLengthMean"], 60.5)
        self.assertAlmostEqual(x["PacketLengthVariance"], 2.25)
        self.assertEqual(x["PacketLengthMode"], 59.0)  # smallest value wins a tied mode
        self.assertAlmostEqual(x["PacketTimeMean"], .125)  # elapsed time from first packet
        self.assertAlmostEqual(x["PacketTimeVariance"], .015625)
        self.assertAlmostEqual(x["ResponseTimeTimeMean"], .25)
        self.assertEqual(f["packets_forward"], 1)
        self.assertEqual(f["packets_reverse"], 1)

    def test_dohmeter_segmentation_uses_source_idle_boundary(self):
        packets = [(100, ipv4_tcp("10.0.0.2", "1.1.1.1", 50000, 443)),
                   (140.1, ipv4_tcp("10.0.0.2", "1.1.1.1", 50000, 443)),
                   (140.2, ipv4_tcp("1.1.1.1", "10.0.0.2", 443, 50000, b"r"))]
        out = bytearray(b"\xd4\xc3\xb2\xa1" + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 1))
        for ts, pkt in packets:
            sec = int(ts); usec = int((ts - sec) * 1e6)
            out.extend(struct.pack("<IIII", sec, usec, len(pkt), len(pkt))); out.extend(pkt)
        result = analyze_dohmeter_bytes(bytes(out))
        self.assertEqual(result["flow_count"], 2)
        self.assertEqual((result["flows"][0]["packets_forward"], result["flows"][0]["packets_reverse"]), (1, 0))
        self.assertEqual((result["flows"][1]["packets_forward"], result["flows"][1]["packets_reverse"]), (1, 1))

    def test_dohmeter_segmentation_caps_flow_duration_at_90_seconds(self):
        packet = ipv4_tcp("10.0.0.2", "1.1.1.1", 50000, 443)
        reverse = ipv4_tcp("1.1.1.1", "10.0.0.2", 443, 50000, b"reply")
        packets = [(100.0, packet), (130.0, packet), (160.0, packet),
                   (190.1, packet), (190.2, reverse)]
        out = bytearray(b"\xd4\xc3\xb2\xa1" + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 1))
        for ts, pkt in packets:
            sec = int(ts); usec = int((ts - sec) * 1e6)
            out.extend(struct.pack("<IIII", sec, usec, len(pkt), len(pkt))); out.extend(pkt)
        result = analyze_dohmeter_bytes(bytes(out))
        self.assertEqual(result["flow_count"], 2)
        self.assertEqual((result["flows"][0]["packets_forward"], result["flows"][0]["packets_reverse"]), (4, 0))
        self.assertGreater(result["flows"][0]["duration_seconds"], 90.0)
        self.assertEqual((result["flows"][1]["packets_forward"], result["flows"][1]["packets_reverse"]), (1, 0))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            analyze_bytes(b"invalid")


if __name__ == "__main__":
    unittest.main()
