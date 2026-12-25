"""Structural extractor audit for the already reviewed Korving PCAP.

This computes only flow/packet structure and duration-boundary counts. It does
not compare predictions, optimize a model, assign new labels, or score accuracy.
"""
from __future__ import print_function
import argparse
import hashlib
import json
import pathlib
import sys
import time

APP = pathlib.Path(__file__).resolve().parents[2]
BACKEND = APP / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from pro.dohmeter_pcap import analyze_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=pathlib.Path, help="Existing Korving dns.pcap path; capture is read into memory only")
    args = parser.parse_args()
    read_started = time.perf_counter()
    raw = args.capture.read_bytes()
    read_seconds = time.perf_counter() - read_started
    parse_started = time.perf_counter()
    analysis = analyze_bytes(raw)
    parse_seconds = time.perf_counter() - parse_started
    flows = analysis["flows"]
    durations = [float(x["duration_seconds"]) for x in flows if x["duration_seconds"] is not None]
    ordered = sorted(durations)
    port443 = [x for x in flows if x["encrypted_dns_candidate"]]
    result = {
        "run_id": "korving-extractor-structure-only-v1",
        "status": "computed_no_quality_score",
        "source_capture_sha256": hashlib.sha256(raw).hexdigest(),
        "capture_bytes": len(raw), "packets_seen": analysis["packets_seen"],
        "read_seconds": read_seconds, "flow_extraction_seconds": parse_seconds,
        "extraction_mib_per_second": (len(raw) / (1024.0 * 1024.0)) / parse_seconds if parse_seconds else None,
        "unsupported_packets": analysis["unsupported_packets"], "flow_count": len(flows),
        "port_443_candidate_flows": len(port443),
        "duration_seconds": {
            "count_with_timestamps": len(ordered),
            "minimum": ordered[0] if ordered else None,
            "median": ordered[len(ordered) // 2] if ordered else None,
            "maximum": ordered[-1] if ordered else None,
            "over_90_seconds": sum(x > 90.0 for x in ordered),
            "over_120_seconds": sum(x > 120.0 for x in ordered),
            "between_90_and_120_seconds_inclusive": sum(90.0 < x <= 120.0 for x in ordered)
        },
        "segmentation_contract": analysis["segmentation"],
        "interpretation": "This structural audit finds whether local output contains long flows affected by the nominal 90-second boundary. It does not compare against an upstream extraction, infer per-flow truth, or score predictions.",
        "label_warning": "The Korving source describes a DNS2TCP scenario; the capture does not establish verified per-flow labels. Port 443 is only a candidate indicator."
    }
    out = APP / "research" / "pro" / "external_evaluations" / "korving_real_pcap_v1" / "EXTRACTOR_STRUCTURE_DIAGNOSTIC.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": result["run_id"], "packets_seen": result["packets_seen"],
        "flow_count": result["flow_count"], "port_443_candidates": result["port_443_candidate_flows"],
        "duration_seconds": result["duration_seconds"], "quality_score": None}, indent=2))


if __name__ == "__main__":
    main()
