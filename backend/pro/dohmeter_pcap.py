"""DoHMeter-compatible 28-statistic extraction for offline PCAP replay.

Feature definitions and segmentation follow the public DoHLyzer/DoHMeter
implementation: https://github.com/ahlashkari/DoHLyzer (MIT license).
This is a small dependency-free implementation over the project's bounded
PCAP/PCAPNG decoder. It is kept separate from pcap.py's original v1 schema.
"""
from __future__ import print_function

import collections
import math
import statistics

from .pcap import _classic_packets, _pcapng_packets, _decode_packet

SCHEMA = "dohmeter-cira-28-v1"
IDLE_SECONDS = 40.0
MAX_DURATION_SECONDS = 90.0
MAX_PACKETS = 2000000
MAX_FLOWS = 100000

FEATURES = [
    "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate",
    "PacketLengthVariance", "PacketLengthStandardDeviation", "PacketLengthMean",
    "PacketLengthMedian", "PacketLengthMode", "PacketLengthSkewFromMedian",
    "PacketLengthSkewFromMode", "PacketLengthCoefficientofVariation",
    "PacketTimeVariance", "PacketTimeStandardDeviation", "PacketTimeMean",
    "PacketTimeMedian", "PacketTimeMode", "PacketTimeSkewFromMedian",
    "PacketTimeSkewFromMode", "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeVariance", "ResponseTimeTimeStandardDeviation",
    "ResponseTimeTimeMean", "ResponseTimeTimeMedian", "ResponseTimeTimeMode",
    "ResponseTimeTimeSkewFromMedian", "ResponseTimeTimeSkewFromMode",
    "ResponseTimeTimeCoefficientofVariation",
]


def _mode(values):
    """Numeric SciPy mode convention used by the source-era DoHMeter: smallest tie."""
    if not values:
        return -1.0
    counts = collections.Counter(values)
    highest = max(counts.values())
    return float(min(value for value, count in counts.items() if count == highest))


def _describe(values, empty=False):
    if not values:
        if empty:
            return (-1.0, -1.0, -1.0, None, -1.0, float("nan"), -0.0, 1.0)
        return (0.0, 0.0, 0.0, 0.0, -1.0, -10.0, -10.0, -1.0)
    mean = float(statistics.mean(values))
    median = float(statistics.median(values))
    mode = _mode(values)
    variance = float(statistics.pvariance(values))
    std = math.sqrt(variance)
    skew_median = 3.0 * (mean - median) / std if std else -10.0
    skew_mode = (mean - mode) / std if std else -10.0
    cov = std / mean if mean else -1.0
    return (variance, std, mean, median, mode, skew_median, skew_mode, cov)


def _feature_vector(entry):
    packets = entry["packets"]
    timestamps = [p[0] for p in packets]
    lengths = [p[1] for p in packets]
    directions = [p[2] for p in packets]
    timestamped = all(t is not None for t in timestamps)
    if timestamped and timestamps:
        relative_times = [float(t - timestamps[0]) for t in timestamps]
        duration = max(relative_times) - min(relative_times)
    else:
        relative_times = []
        duration = None
    sent = sum(length for length, forward in zip(lengths, directions) if forward)
    received = sum(length for length, forward in zip(lengths, directions) if not forward)
    length_stats = _describe(lengths)
    time_stats = _describe(relative_times) if relative_times else (None,) * 8
    response_diffs = []
    previous_time = None
    previous_forward = None
    if timestamped:
        for ts, forward in zip(timestamps, directions):
            if previous_forward is True and forward is False:
                response_diffs.append(float(ts - previous_time))
            previous_time, previous_forward = ts, forward
    response_stats = _describe(response_diffs, empty=True)
    if duration is None:
        sent_rate = received_rate = None
    elif duration == 0:
        sent_rate = received_rate = -1.0
    else:
        sent_rate = float(sent / duration)
        received_rate = float(received / duration)
    vector = {
        "FlowBytesSent": int(sent), "FlowSentRate": sent_rate,
        "FlowBytesReceived": int(received), "FlowReceivedRate": received_rate,
        "PacketLengthVariance": length_stats[0],
        "PacketLengthStandardDeviation": length_stats[1],
        "PacketLengthMean": length_stats[2], "PacketLengthMedian": length_stats[3],
        "PacketLengthMode": length_stats[4], "PacketLengthSkewFromMedian": length_stats[5],
        "PacketLengthSkewFromMode": length_stats[6],
        "PacketLengthCoefficientofVariation": length_stats[7],
        "PacketTimeVariance": time_stats[0], "PacketTimeStandardDeviation": time_stats[1],
        "PacketTimeMean": time_stats[2], "PacketTimeMedian": time_stats[3],
        "PacketTimeMode": time_stats[4], "PacketTimeSkewFromMedian": time_stats[5],
        "PacketTimeSkewFromMode": time_stats[6],
        "PacketTimeCoefficientofVariation": time_stats[7],
        "ResponseTimeTimeVariance": response_stats[0],
        "ResponseTimeTimeStandardDeviation": response_stats[1],
        "ResponseTimeTimeMean": response_stats[2], "ResponseTimeTimeMedian": response_stats[3],
        "ResponseTimeTimeMode": response_stats[4],
        "ResponseTimeTimeSkewFromMedian": response_stats[5],
        "ResponseTimeTimeSkewFromMode": response_stats[6],
        "ResponseTimeTimeCoefficientofVariation": response_stats[7],
    }
    # JSON endpoints use null for DoHMeter's empty-array NaN median/skew values.
    for key, value in list(vector.items()):
        if isinstance(value, float) and not math.isfinite(value):
            vector[key] = None
    return vector, duration, timestamped


def analyze_bytes(blob, max_packets=MAX_PACKETS):
    if len(blob) < 4:
        raise ValueError("Capture is empty or too small")
    iterator = _pcapng_packets(blob) if blob[:4] == b"\x0a\x0d\x0d\x0a" else _classic_packets(blob)
    flows = collections.OrderedDict()
    active = {}
    generations = {}
    seen = unsupported = 0
    for ts, raw, linktype, _index in iterator:
        seen += 1
        if seen > max_packets:
            raise ValueError("Capture exceeds packet limit; split the file into smaller parts")
        packet = _decode_packet(raw, linktype)
        if packet is None:
            unsupported += 1
            continue
        src, dst, proto, sport, dport, _ip_length, _payload = packet
        source, destination = (src, sport), (dst, dport)
        if source <= destination:
            base = (src, sport, dst, dport, proto)
        else:
            base = (dst, dport, src, sport, proto)
        key = active.get(base)
        if key is not None and ts is not None:
            prior = flows[key]
            gap = ts - prior["last_timestamp"] if prior["last_timestamp"] is not None else 0.0
            prior_duration = prior["last_timestamp"] - prior["first_timestamp"] if prior["last_timestamp"] is not None and prior["first_timestamp"] is not None else 0.0
            if gap > IDLE_SECONDS or prior_duration > MAX_DURATION_SECONDS:
                generations[base] = generations.get(base, 0) + 1
                key = None
        if key is None:
            generation = generations.get(base, 0)
            key = base + (generation,)
            active[base] = key
            flows[key] = {"packets": [], "initiator": source,
                          "first_timestamp": ts, "last_timestamp": ts}
        entry = flows[key]
        forward = source == entry["initiator"]
        entry["packets"].append((ts, len(raw), forward))
        if ts is not None:
            if entry["first_timestamp"] is None:
                entry["first_timestamp"] = ts
            if entry["last_timestamp"] is None or ts > entry["last_timestamp"]:
                entry["last_timestamp"] = ts
        if len(flows) > MAX_FLOWS:
            raise ValueError("Capture exceeds 100,000 DoHMeter flows; split the file into smaller parts")

    result = []
    for key, entry in flows.items():
        left, left_port, right, right_port, proto, _generation = key
        if entry["initiator"] == (left, left_port):
            src, sport, dst, dport = left, left_port, right, right_port
        else:
            src, sport, dst, dport = right, right_port, left, left_port
        features, duration, timestamped = _feature_vector(entry)
        result.append({
            "source_ip": src, "destination_ip": dst, "source_port": sport,
            "destination_port": dport, "protocol": "TCP" if proto == 6 else "UDP",
            "packets_forward": sum(1 for p in entry["packets"] if p[2]),
            "packets_reverse": sum(1 for p in entry["packets"] if not p[2]),
            "duration_seconds": duration, "timestamp_available": timestamped,
            "first_timestamp": entry["first_timestamp"],
            "encrypted_dns_candidate": bool((sport == 443 or dport == 443) and proto in (6, 17)),
            "features": features,
        })
    return {
        "schema": SCHEMA, "features": FEATURES, "packets_seen": seen,
        "unsupported_packets": unsupported, "flow_count": len(result), "flows": result,
        "segmentation": {"idle_timeout_seconds": IDLE_SECONDS,
                         "maximum_flow_duration_seconds": MAX_DURATION_SECONDS,
                         "direction": "first packet defines forward direction",
                         "packet_length_bytes": "captured link-layer frame length"},
        "notice": "Feature formulas and flow boundaries follow public DoHMeter definitions; this is an offline implementation, not a run of upstream DoHLyzer. Model predictions are experimental until validated on labeled PCAPs from the deployment environment. Port 443 is not proof of DoH.",
    }
