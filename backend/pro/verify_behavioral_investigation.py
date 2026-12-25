"""Verify aggregate evidence from an actual demo CSV-to-investigation run."""
import hashlib
import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULT = ROOT / "runs/behavioral_investigation_v1/E2E_RESULT.json"
DEMO = ROOT / "data/demo/demo_mixed.csv"
OUTPUT = RESULT.with_name("VERIFICATION.json")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    errors, checks = [], []

    def check(name, passed):
        checks.append({"name": name, "passed": bool(passed)})
        if not passed:
            errors.append(name)

    with DEMO.open("r", encoding="utf-8-sig", newline="") as stream:
        import csv
        row_count = sum(1 for _ in csv.DictReader(stream))
    check("run_id", result.get("run_id") == "behavioral-investigation-demo-e2e-v1")
    check("source_hash_matches", result.get("input_sha256") == digest(DEMO))
    check("source_row_count_matches", result.get("rows_inferred") == row_count)
    check("actual_model_inference_recorded", result.get("model_id") == "bilstm_shared_improved"
          and result.get("malicious_predictions", 0) > 0)
    check("alerts_reconcile_to_investigation_clusters", result.get("alert_rows_reconciled_to_clusters")
          == result.get("malicious_predictions") and result.get("investigation_clusters", 0) > 0)
    check("session_was_deleted", result.get("session_deleted_after_test") is True)
    check("aggregate_only_evidence", result.get("per_flow_rows_persisted_in_evidence") is False
          and result.get("source_ip_addresses_persisted_in_evidence") is False)
    check("claim_boundary_present", "not an external evaluation" in result.get("claim_boundary", ""))
    evidence = {"run_id": result.get("run_id"), "status": "pass" if not errors else "fail",
                "result_json_sha256": digest(RESULT), "input_csv_sha256": result.get("input_sha256"),
                "checks": checks, "errors": errors,
                "scope": "Real application/model inference on the project demo CSV and session-scoped case aggregation. This does not measure model quality on an independent or external test set."}
    OUTPUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
