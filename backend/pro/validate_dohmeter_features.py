"""Compare the local 28-feature implementation with an independent formula oracle.

The oracle transcribes the published DoHLyzer feature definitions. It does not
import the local statistical helper, so a local formula regression is visible.
It is a deterministic formula check, not a byte-for-byte run of upstream Scapy.
"""
from __future__ import print_function

import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parents[2]
BACKEND = HERE / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from pro.dohmeter_pcap import FEATURES, _feature_vector

OUT = pathlib.Path(__file__).resolve().parents[2] / "runs" / "feature_extraction_validation"


def oracle_stats(values, empty_response=False):
    if not values and empty_response:
        # DoHLyzer ResponseTime: var/std/mean/mode=-1; median=NaN;
        # skew from median becomes NaN; skew from mode is signed zero; cov=1.
        return (-1.0, -1.0, -1.0, float("nan"), -1.0, float("nan"), -0.0, 1.0)
    if not values:
        return (0.0, 0.0, 0.0, 0.0, -1.0, -10.0, -10.0, -1.0)
    ordered = sorted(values)
    mean = sum(values) / float(len(values))
    median = statistics.median(values)
    counts = {value: values.count(value) for value in set(values)}
    mode = min(value for value, count in counts.items() if count == max(counts.values()))
    variance = sum((value - mean) ** 2 for value in values) / float(len(values))
    std = math.sqrt(variance)
    skew_median = 3.0 * (mean - median) / std if std else -10.0
    skew_mode = (mean - mode) / std if std else -10.0
    cov = std / mean if mean else -1.0
    return (variance, std, mean, median, float(mode), skew_median, skew_mode, cov)


def oracle(packets):
    ts = [p[0] for p in packets]
    lengths = [p[1] for p in packets]
    directions = [p[2] for p in packets]
    rel = [float(t - ts[0]) for t in ts]
    duration = max(rel) - min(rel)
    sent = sum(n for n, fwd in zip(lengths, directions) if fwd)
    received = sum(n for n, fwd in zip(lengths, directions) if not fwd)
    response = []
    for i in range(1, len(packets)):
        if directions[i - 1] and not directions[i]:
            response.append(float(ts[i] - ts[i - 1]))
    ls, pts, rs = oracle_stats(lengths), oracle_stats(rel), oracle_stats(response, True)
    values = [sent, sent / duration if duration else -1.0, received,
              received / duration if duration else -1.0]
    values += list(ls) + list(pts) + list(rs)
    return dict(zip(FEATURES, values))


def compare(name, packets):
    actual, _, _ = _feature_vector({"packets": packets})
    expected = oracle(packets)
    checks = []
    for feature in FEATURES:
        a, e = actual[feature], expected[feature]
        if a is None or (isinstance(a, float) and math.isnan(a)):
            equal = e is None or (isinstance(e, float) and math.isnan(e))
            error = None
        else:
            error = abs(float(a) - float(e))
            equal = error <= max(1e-10, abs(float(e)) * 1e-10)
        actual_json = None if isinstance(a, float) and not math.isfinite(a) else a
        expected_json = None if isinstance(e, float) and not math.isfinite(e) else e
        checks.append({"feature": feature, "actual": actual_json, "reference_formula": expected_json,
                       "absolute_error": error, "passed": bool(equal)})
    return {"fixture": name, "passed": all(x["passed"] for x in checks), "features": checks}


def main():
    # Includes repeated sizes/times, both directions, and multiple forward->reverse pairs.
    packets = [(10.0, 60, True), (10.2, 100, False), (10.5, 70, True),
               (10.9, 100, False), (11.4, 60, True)]
    single_direction = [(2.0, 74, True), (2.1, 74, True)]
    cases = [compare("bidirectional_repeated_values", packets),
             compare("no_response_transition", single_direction)]
    result = {
        "status": "pass" if all(c["passed"] for c in cases) else "fail",
        "schema": "dohmeter-cira-28-v1", "feature_count": len(FEATURES),
        "fixture_count": len(cases), "compared_feature_values": sum(len(c["features"]) for c in cases),
        "max_finite_absolute_error": max((x["absolute_error"] or 0.0 for c in cases for x in c["features"]), default=0.0),
        "cases": cases,
        "scope": "Formula oracle based on the public DoHLyzer source definitions; not a runtime comparison against upstream Scapy.",
        "known_unverified": [
            "Packet decoding equivalence for every PCAP link type, VLAN stacking, IPv6 extension chain, truncation and capture snaplen.",
            "Upstream flow garbage collection runs periodically; a flow can extend past 90 seconds until collection, while local segmentation splits before the next packet after 90 seconds.",
            "Actual distribution of the 90-120 second segmentation difference in the exploratory Korving capture has not been quantified in this report.",
            "Upstream behavior for out-of-order packet timestamps and duplicate/retransmitted TCP segments was not exhaustively compared."
        ]
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Feature extraction validation", "",
             "## Computed check", "",
             "The independent formula oracle compared %d values across %d deterministic fixtures. Status: **%s**; maximum finite absolute error: `%.3g`." % (result["compared_feature_values"], result["fixture_count"], result["status"], result["max_finite_absolute_error"]), "",
             "The fixtures cover all 28 feature positions, repeated packet sizes/timestamps, both directions, forward-to-reverse response intervals, and the no-response sentinel behavior. Expected formulas are transcribed from the public [DoHLyzer Flow](https://raw.githubusercontent.com/ahlashkari/DoHLyzer/master/meter/flow.py), [PacketTime](https://raw.githubusercontent.com/ahlashkari/DoHLyzer/master/meter/features/packet_time.py), [FlowBytes](https://raw.githubusercontent.com/ahlashkari/DoHLyzer/master/meter/features/flow_bytes.py), [PacketLength](https://raw.githubusercontent.com/ahlashkari/DoHLyzer/master/meter/features/packet_length.py), and [ResponseTime](https://raw.githubusercontent.com/ahlashkari/DoHLyzer/master/meter/features/response_time.py) definitions. The harness does not import the local `_describe` helper into its oracle.", "",
             "## Interpretation", "",
             "This verifies formulas on controlled packet-trace fixtures. It does not establish byte-for-byte equivalence with a live DoHLyzer/Scapy run or validate capture decoding for every link type. The local engine uses `len(raw)` as captured frame length; equivalence depends on complete frames and matching link-layer input. Both implementations use 40-second idle expiration and a nominal 90-second maximum, but the upstream implementation invokes collection periodically, including after a flow exceeds 120 seconds; local code segments immediately at the next packet once the prior duration is over 90 seconds. This boundary discrepancy is not treated as exact parity.", "",
             "## Per-feature errors", ""]
    for case in cases:
        lines += ["### %s" % case["fixture"], "", "| Feature | Max absolute error | Result |", "|---|---:|---|"]
        for x in case["features"]:
            err = "null / sentinel" if x["absolute_error"] is None else "%.4g" % x["absolute_error"]
            lines.append("| `%s` | %s | %s |" % (x["feature"], err, "pass" if x["passed"] else "FAIL"))
        lines.append("")
    lines += ["## Remaining validation gaps", ""] + ["- " + item for item in result["known_unverified"]]
    report_text = "\n".join(lines) + "\n"
    (OUT / "FEATURE_EXTRACTION_VALIDATION.md").write_text(report_text, encoding="utf-8")
    (OUT.parent / "FEATURE_EXTRACTION_VALIDATION.md").write_text(report_text, encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "feature_count", "fixture_count", "compared_feature_values", "max_finite_absolute_error")}, indent=2))


if __name__ == "__main__":
    main()
