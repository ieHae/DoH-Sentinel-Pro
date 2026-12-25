#!/usr/bin/env python3
"""Verify aggregate metrics and provenance for one labeled Korving PCAP cohort."""
from __future__ import print_function

import argparse
import hashlib
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evaluate_korving_labeled_pcap import (APP, CLASSES, DIRECT3, EXPECTED_CAPTURE_SHA256,
                                           MODEL_ID, PREDICTIONS, RUN_ID, metrics_from_matrix,
                                           sha256_file)


def near(left, right):
    if left is None or right is None:
        return left is right
    return abs(float(left) - float(right)) <= 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", default=str(APP / "research/pro/external_evaluations/korving_labeled_pcap_v1/RESULT.json"))
    parser.add_argument("--capture", default=None, help="Optional local source capture; checks the pinned source hash when supplied")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result_path = pathlib.Path(args.result).resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    errors, checks = [], []

    def check(name, ok, detail=None):
        entry = {"name": name, "passed": bool(ok)}
        if detail is not None:
            entry["detail"] = detail
        checks.append(entry)
        if not ok:
            errors.append(name)

    source = result.get("source", {})
    protocol = result.get("protocol", {})
    model = result.get("model", {})
    metrics = result.get("metrics", {})
    matrix = metrics.get("confusion_matrix_true_rows_pred_columns", [])
    check("run_id", result.get("run_id") == RUN_ID)
    check("pinned_capture_hash", source.get("capture_sha256") == EXPECTED_CAPTURE_SHA256)
    check("source_specific_scenario", source.get("source_scenario") == "DNS2TCP file transfer over a DoH tunnel")
    check("label_contract_scope", source.get("source_label_contract", {}).get("benign_doh_present") is False)
    check("checkpoint_run_id", model.get("model_id") == MODEL_ID and model.get("source_training_run") == MODEL_ID)
    registry = json.loads((APP / "research/pro/model_registry.json").read_text(encoding="utf-8"))
    item = next((entry for entry in registry.get("candidate_models", []) if entry.get("model_id") == MODEL_ID), None)
    checkpoint = (APP / item["checkpoint"]).resolve() if item else None
    actual_model_hash = sha256_file(checkpoint) if checkpoint and checkpoint.is_file() else None
    check("checkpoint_hash_matches_registry", bool(item and actual_model_hash == item.get("checkpoint_sha256") == model.get("checkpoint_sha256")))
    check("confusion_matrix_shape", len(matrix) == len(CLASSES) and all(len(row) == len(PREDICTIONS) for row in matrix))
    if len(matrix) == len(CLASSES) and all(len(row) == len(PREDICTIONS) for row in matrix):
        recomputed = metrics_from_matrix(matrix)
        scalar_keys = ["n", "accuracy_unknown_as_error", "macro_f1_supported_classes_only",
                       "malicious_recall", "malicious_f1", "malicious_missed_rows_including_unknown",
                       "malicious_false_negative_rate_including_unknown",
                       "malicious_false_positive_rate_on_known_nonmalicious", "unknown_rows"]
        metrics_match = all(near(metrics.get(key), recomputed.get(key)) for key in scalar_keys)
        metrics_match = metrics_match and metrics.get("per_class") == recomputed.get("per_class")
        check("metrics_recomputed_from_confusion_matrix", metrics_match)
        check("unknown_counted_as_malicious_miss", metrics.get("malicious_missed_rows_including_unknown") == (
            sum(matrix[2]) - matrix[2][2]))
        check("benign_doh_support_zero", sum(matrix[1]) == 0 and "Benign DoH" in metrics.get("absent_classes", []))
        role_counts = protocol.get("source_role_counts_all_flows", {})
        overlap = protocol.get("cira_exact_vector_overlap_excluded_by_source_role", {})
        evaluated_non_doh = (role_counts.get("non_doh_http_tcp8053", 0) - overlap.get("non_doh_http_tcp8053", 0) +
                             role_counts.get("non_doh_dns_udp53", 0) - overlap.get("non_doh_dns_udp53", 0))
        evaluated_malicious = role_counts.get("malicious_doh_tcp443", 0) - overlap.get("malicious_doh_tcp443", 0)
        count_match = (sum(matrix[0]) == evaluated_non_doh and sum(matrix[1]) == 0
                       and sum(matrix[2]) == evaluated_malicious
                       and sum(sum(row) for row in matrix) == protocol.get("evaluated_flow_count_after_overlap_exclusion"))
        check("source_labels_and_overlap_counts_reconcile", count_match)
        check("source_roles_cover_parser_flows", sum(role_counts.values()) == protocol.get("flow_count_from_export")
              == protocol.get("flow_count_from_parser"))
        check("prediction_vector_digest_present", len(protocol.get("prediction_vector_sha256", "")) == 64)
        check("no_test_selection", protocol.get("test_used_for_model_selection") is False)
        check("no_flow_rows_or_ips_persisted", result.get("privacy", {}).get("per_flow_rows_persisted") is False
              and result.get("privacy", {}).get("ip_addresses_persisted") is False)
    else:
        check("metrics_recomputed_from_confusion_matrix", False, "matrix shape invalid")

    if args.capture:
        try:
            actual_capture = sha256_file(pathlib.Path(args.capture).resolve())
            check("local_capture_hash_matches", actual_capture == source.get("capture_sha256") == EXPECTED_CAPTURE_SHA256)
        except OSError as exc:
            check("local_capture_hash_matches", False, str(exc))

    result_hash = hashlib.sha256(result_path.read_bytes()).hexdigest()
    verification = {"run_id": RUN_ID, "status": "pass" if not errors else "fail",
                    "result_json_sha256": result_hash, "source_capture_sha256": source.get("capture_sha256"),
                    "model_checkpoint_sha256": model.get("checkpoint_sha256"), "checks": checks,
                    "errors": errors,
                    "scope": "Aggregate metrics/provenance consistency. Re-running the evaluator with the pinned PCAP reproduces per-flow predictions; this verifier does not claim the withheld PCAP bytes were inspected when --capture is omitted."}
    out_path = pathlib.Path(args.output).resolve() if args.output else result_path.with_name("VERIFICATION.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verification, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
