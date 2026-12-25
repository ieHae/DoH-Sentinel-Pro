#!/usr/bin/env python3
"""Verify source/capture hashes and guard the real-PCAP claim boundary."""
from __future__ import print_function

import hashlib
import json
import os


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ANALYSIS = os.path.join(ROOT, "research", "pro", "external_evaluations",
                        "korving_real_pcap_v1", "PCAP_ANALYSIS_WITH_PORT443_BREAKDOWN.json")
ACQUISITION = os.path.join(ROOT, "research", "pro", "EXTERNAL_PCAP_ACQUISITION.json")
EXTRACTION = os.path.join(ROOT, "data", "external_pcap", "extracted",
                          "korving-dns2tcp-v1", "EXTRACTION_MANIFEST.json")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    analysis = read_json(ANALYSIS)
    extraction = read_json(EXTRACTION)
    acquisition = read_json(ACQUISITION)
    capture = extraction["pcap_files"][0]
    capture_path = os.path.join(ROOT, "data", "external_pcap", "extracted",
                                "korving-dns2tcp-v1", *capture["relative_path"].split("/"))
    archive = acquisition["sources"][0]
    archive_path = os.path.join(ROOT, archive["path"].replace("/", os.sep))
    checks = {
        "capture_hash_matches_extraction_manifest": digest(capture_path) == capture["sha256"] == analysis["source"]["capture_sha256"],
        "archive_hash_matches_acquisition_manifest": digest(archive_path) == archive["sha256"] == analysis["source"]["archive_sha256"],
        "actual_capture_packets_parsed": analysis["analysis"]["packets_seen"] > 0,
        "actual_flows_extracted": analysis["analysis"]["transport_flow_count"] > 0,
        "model_prediction_distribution_sums_to_all_flows": sum(analysis["analysis"]["experimental_prediction_counts"].values()) == analysis["analysis"]["dohmeter_flow_count"],
        "port_443_candidate_counts_sum": sum(analysis["analysis"]["port_443_candidate_prediction_counts"].values()) == analysis["analysis"]["port_443_candidate_flow_count"],
        "unknowns_retained_as_review": analysis["analysis"]["experimental_prediction_counts"].get("Unknown / Needs Review", 0) == analysis["analysis"]["unknown_rows"],
        "no_accuracy_or_f1_without_verified_flow_truth": analysis["evaluation"]["flow_level_ground_truth_verified"] is False and all(analysis["evaluation"][k] is None for k in ("accuracy", "precision", "recall", "f1")),
        "persistent_report_does_not_include_per_flow_previews": "sample_flows" not in analysis and "dohmeter_sample_flows" not in analysis,
    }
    if not all(checks.values()):
        raise AssertionError("Real-PCAP analysis verification failed: " + repr(checks))
    report = {
        "status": "pass",
        "run_id": analysis["run_id"],
        "checks": checks,
        "capture_sha256": digest(capture_path),
        "archive_sha256": digest(archive_path),
        "analysis_json_sha256": digest(ANALYSIS),
        "provenance": "real external PCAP bytes; no synthetic fixture",
        "evaluation_claim": "aggregate parser and exploratory prediction counts only; no per-flow ground-truth metrics",
    }
    output = os.path.join(os.path.dirname(ANALYSIS), "VERIFICATION.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
