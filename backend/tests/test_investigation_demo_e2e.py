"""Real product-model CSV -> SQLite -> behavior cluster -> deletion exercise."""
import os
import hashlib
import json
import pathlib
import urllib.request
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8766").rstrip("/")


def multipart(model, filename, raw):
    boundary = "----DoHInvestigationDemoE2E"
    parts = [
        ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n" + model + "\r\n").encode("ascii"),
        ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" + filename + "\"\r\nContent-Type: text/csv\r\n\r\n").encode("ascii"),
        raw,
        ("\r\n--" + boundary + "--\r\n").encode("ascii"),
    ]
    return b"".join(parts), boundary


def request(path, data=None, content_type=None, method=None):
    headers = {"Origin": BASE}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=240) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    source = ROOT / "data" / "demo" / "demo_mixed.csv"
    raw = source.read_bytes()
    body, boundary = multipart("bilstm_shared_improved", source.name, raw)
    result = request("/api/analyze", body, "multipart/form-data; boundary=" + boundary, "POST")
    sid = result["session_id"]
    try:
        assert result["rows"] == 540
        assert result["layer2"]["malicious"] > 0
        encoded = __import__("urllib.parse", fromlist=["quote"]).quote(sid)
        investigation = request("/api/investigations?session_id=" + encoded + "&limit=100")
        cases = list(investigation["cases"])
        for offset in range(100, investigation["total_cases"], 100):
            page = request("/api/investigations?session_id=" + encoded + "&limit=100&offset=" + str(offset))
            cases.extend(page["cases"])
        flagged = sum(case["alert_flow_count"] for case in cases)
        assert flagged == result["layer2"]["malicious"]
        assert investigation["total_cases"] > 0
        assert all(case["session_id"] == sid and case["model_version"] == "bilstm_shared_improved"
                   and case["related_flow_count"] >= case["alert_flow_count"]
                   for case in cases)
        print("Actual demo E2E passed: rows=%d, model_alerts=%d, correlated_cases=%d, model=%s" %
              (result["rows"], result["layer2"]["malicious"], investigation["total_cases"], result["model"]))
    finally:
        request("/api/session/" + sid, method="DELETE")
    output = ROOT / "runs" / "behavioral_investigation_v1"
    output.mkdir(parents=True, exist_ok=True)
    evidence = {"run_id": "behavioral-investigation-demo-e2e-v1",
                "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
                "input_dataset": "data/demo/demo_mixed.csv",
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "model_id": result["model"], "rows_inferred": result["rows"],
                "malicious_predictions": result["layer2"]["malicious"],
                "investigation_clusters": investigation["total_cases"],
                "alert_rows_reconciled_to_clusters": flagged,
                "session_deleted_after_test": True,
                "per_flow_rows_persisted_in_evidence": False,
                "source_ip_addresses_persisted_in_evidence": False,
                "claim_boundary": "Actual model predictions and session-scoped correlation plumbing only; demo input is not an external evaluation or security-quality benchmark."}
    (output / "E2E_RESULT.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved aggregate E2E evidence:", output / "E2E_RESULT.json")


if __name__ == "__main__":
    main()
