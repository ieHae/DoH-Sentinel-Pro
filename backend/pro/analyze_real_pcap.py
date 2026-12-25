#!/usr/bin/env python3
"""Submit a real local PCAP to the Pro API and save an IP-free audit summary.

This records packet/flow parsing and experimental predictions. It deliberately
does not calculate Accuracy/F1 because the capture has no verified flow labels.
"""
from __future__ import print_function

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import secrets
import time


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_OUTPUT = os.path.join(ROOT, "research", "pro", "external_evaluations",
                              "korving_real_pcap_v1", "PCAP_ANALYSIS.json")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap", required=True)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--capture-scenario", required=True)
    parser.add_argument("--max-bytes", type=int, default=100 * 1024 * 1024)
    args = parser.parse_args()
    pcap_path = os.path.abspath(args.pcap)
    out_path = os.path.abspath(args.output)
    if os.path.exists(out_path):
        raise SystemExit("Refusing to overwrite existing analysis artifact: " + out_path)
    actual_hash = sha256(pcap_path)
    if actual_hash.lower() != args.capture_sha256.lower():
        raise SystemExit("PCAP SHA-256 does not match the extraction provenance manifest")
    if os.path.getsize(pcap_path) <= 0 or os.path.getsize(pcap_path) > args.max_bytes:
        raise SystemExit("PCAP size is outside the configured upload bounds")
    with open(pcap_path, "rb") as stream:
        blob = stream.read(args.max_bytes + 1)
    if len(blob) > args.max_bytes:
        raise SystemExit("PCAP exceeded the read cap")

    boundary = "----DoHSentinelPro" + secrets.token_hex(16)
    filename = os.path.basename(pcap_path).replace('"', "_").replace("\r", "_").replace("\n", "_")
    body = (b"--" + boundary.encode("ascii") + b"\r\n" +
            ("Content-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n" % filename).encode("utf-8") +
            b"Content-Type: application/vnd.tcpdump.pcap\r\n\r\n" + blob +
            b"\r\n--" + boundary.encode("ascii") + b"--\r\n")
    started = time.perf_counter()
    connection = http.client.HTTPConnection("127.0.0.1", 8766, timeout=180)
    connection.request("POST", "/api/pcap/analyze", body=body,
                       headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                                "Content-Length": str(len(body)), "Host": "127.0.0.1:8766"})
    response = connection.getresponse()
    raw_response = response.read()
    elapsed = time.perf_counter() - started
    connection.close()
    if response.status != 200:
        raise SystemExit("PCAP analysis API returned HTTP %d: %s" %
                         (response.status, raw_response[:1000].decode("utf-8", "replace")))
    result = json.loads(raw_response.decode("utf-8"))
    pcap_model = result.get("pcap_model") or {}
    # The exported per-flow output is consumed only in memory. Persist only
    # counts for the port-443 candidate subset; never retain IPs or rows.
    export_path = result.get("dohmeter_download_url")
    if not export_path:
        raise SystemExit("API did not provide the DoHMeter prediction export")
    export_connection = http.client.HTTPConnection("127.0.0.1", 8766, timeout=180)
    export_connection.request("GET", export_path, headers={"Host": "127.0.0.1:8766"})
    export_response = export_connection.getresponse()
    export_bytes = export_response.read()
    export_connection.close()
    if export_response.status != 200:
        raise SystemExit("Could not read DoHMeter export (HTTP %d)" % export_response.status)
    candidate_counts = {}
    candidate_rows = 0
    with io.StringIO(export_bytes.decode("utf-8", "replace"), newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("protocol") in ("TCP", "UDP") and (
                    row.get("source_port") == "443" or row.get("destination_port") == "443"):
                candidate_rows += 1
                name = row.get("prediction") or "Unknown"
                candidate_counts[name] = candidate_counts.get(name, 0) + 1
    # Store only aggregate values. The API's preview contains addresses and is
    # intentionally not copied into this persistent report.
    summary = {
        "run_id": "korving-real-pcap-api-analysis-v1",
        "status": "completed_real_capture_analysis_experimental_predictions",
        "source": {"dataset": "Korving-F-DoH-Tunnel-Dataset-PCAP",
                   "repository": args.source_url,
                   "archive_sha256": args.archive_sha256.lower(),
                   "capture_scenario_from_source_path": args.capture_scenario,
                   "capture_sha256": actual_hash,
                   "capture_bytes": len(blob),
                   "capture_filename": filename},
        "analysis": {
            "api_http_status": response.status,
            "api_end_to_end_seconds": float(elapsed),
            "pcap_schema": result.get("schema"),
            "packets_seen": int(result.get("packets_seen", 0)),
            "unsupported_packets": int(result.get("unsupported_packets", 0)),
            "transport_flow_count": int(result.get("flow_count", 0)),
            "port_443_candidate_flow_count": int(result.get("doh_candidate_count", 0)),
            "port_443_candidate_prediction_counts": candidate_counts,
            "port_443_candidate_unknown_rows": int(candidate_counts.get("Unknown / Needs Review", 0)),
            "dohmeter_flow_count": int(pcap_model.get("rows", 0)),
            "model_run_id": pcap_model.get("run_id"),
            "model_schema": pcap_model.get("schema"),
            "model_state": pcap_model.get("state"),
            "experimental_prediction_counts": pcap_model.get("prediction_counts", {}),
            "unknown_rows": int(pcap_model.get("unknown_rows", 0)),
            "model_inference_seconds": float(pcap_model.get("inference_seconds", 0.0)),
            "dohmeter_segmentation": result.get("dohmeter_segmentation"),
            "global_feature_importance_top10": pcap_model.get("explainability", {}).get("top_features", []),
        },
        "evaluation": {
            "flow_level_ground_truth_verified": False,
            "accuracy": None, "precision": None, "recall": None, "f1": None,
            "reason": "The source capture is scenario-associated, but the PCAP contains no verified per-flow labels or proof that every captured flow is labeled DoH. Port 443 is only a candidate indicator. Predictions are exploratory and are not a model-quality score.",
        },
        "privacy": {
            "raw_pcap_copied_to_report": False,
            "ip_addresses_or_flow_previews_persisted": False,
            "capture_persisted_by_server": False,
            "note": "The local API holds capture bytes and exports in process memory only. This report retains aggregate counts, source hashes and prediction distribution only. Restarting the server clears in-memory exports.",
        },
        "provenance": {
            "offline_only": True,
            "pcap_replayed_to_network": False,
            "source_license_note": "Repository declares MIT; dataset artifact use is for this non-commercial academic research/demo. Cite the source and recheck current repository terms before redistribution.",
        },
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    temporary = out_path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, out_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
