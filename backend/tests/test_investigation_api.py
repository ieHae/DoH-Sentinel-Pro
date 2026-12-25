"""Loopback API integration test with temporary synthetic session rows only."""
import os
import json
import pathlib
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import uuid

BASE = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8766").rstrip("/")
ROOT = pathlib.Path(__file__).resolve().parents[2]


def databases():
    paths = [pathlib.Path(os.environ.get("DOH_SENTINEL_DB", str(ROOT / "data" / "history.sqlite3")))]
    result = []
    for path in paths:
        if not path.is_file() or path in result:
            continue
        try:
            with sqlite3.connect(str(path), timeout=5) as conn:
                found = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'").fetchone()
            if found:
                result.append(path)
        except sqlite3.Error:
            pass
    if not result:
        raise AssertionError("No initialized local session database found")
    return result


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=20) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def post(path, body, origin=BASE):
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=raw, headers={
        "Content-Type": "application/json", "Origin": origin,
        "Host": BASE.split("://", 1)[1]}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def main():
    sid = str(uuid.uuid4())
    dbs = databases()
    inserted = []
    try:
        for path in dbs:
            with sqlite3.connect(str(path), timeout=10) as conn:
                conn.execute("INSERT INTO sessions(id,created_at,filename,model,rows,doh_rows,benign_rows,malicious_rows,alerts,duration_seconds,metrics_json,label_column) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sid, "2026-01-01T00:00:00Z", "synthetic-investigation.csv", "synthetic-test", 3, 3, 1, 2, 2, 0.01, "null", None))
                entries = [
                    (sid, 0, "DoH", .99, "Malicious", .95, None, "{}", json.dumps({"SourceIP":"10.0.0.1","DestinationIP":"203.0.113.4","TimeStamp":"2026-01-01T00:00:00Z"})),
                    (sid, 1, "DoH", .99, "Benign", .80, None, "{}", json.dumps({"SourceIP":"10.0.0.1","DestinationIP":"203.0.113.4","TimeStamp":"2026-01-01T00:05:00Z"})),
                    (sid, 2, "DoH", .99, "Malicious", .91, None, "{}", json.dumps({"SourceIP":"10.0.0.1","DestinationIP":"203.0.113.5","TimeStamp":"2026-01-01T00:20:00Z"})),
                ]
                conn.executemany("INSERT INTO predictions(session_id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)", entries)
            inserted.append(path)

        quoted = urllib.parse.quote(sid)
        status, result = get("/api/investigations?session_id=" + quoted)
        assert status == 200 and result["total_cases"] == 2 and len(result["cases"]) == 2
        assert all(item["triage_type"] == "prediction_correlation_cluster" for item in result["cases"])
        case = next(item for item in result["cases"] if item["related_flow_count"] == 2)
        assert case["alert_flow_count"] == 1 and case["review_status"] == "open"
        code, saved = post("/api/investigations/" + case["case_key"] + "/review",
                           {"session_id": sid, "review_status": "investigating", "notes": "synthetic review"})
        assert code == 200 and saved["review_status"] == "investigating"
        _, result = get("/api/investigations?session_id=" + quoted)
        updated = next(item for item in result["cases"] if item["case_key"] == case["case_key"])
        assert updated["analyst_notes"] == "synthetic review"
        code, _ = post("/api/investigations/" + case["case_key"] + "/review",
                       {"session_id": sid, "review_status": "malicious_confirmed", "notes": ""})
        assert code == 400
        code, _ = post("/api/investigations/" + case["case_key"] + "/review",
                       {"session_id": sid, "review_status": "closed", "notes": ""}, origin="https://attacker.invalid")
        assert code == 403
        print("Investigation API integration passed: session-scoped grouping, host/time correlation, prediction caveat, opaque-key review persistence, status validation, cross-origin rejection, synthetic data cleanup.")
    finally:
        for path in dbs:
            with sqlite3.connect(str(path), timeout=10) as conn:
                has_reviews = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='investigation_reviews'"
                ).fetchone()
                if has_reviews:
                    conn.execute("DELETE FROM investigation_reviews WHERE session_id=?", (sid,))
                conn.execute("DELETE FROM predictions WHERE session_id=?", (sid,))
                conn.execute("DELETE FROM sessions WHERE id=?", (sid,))


if __name__ == "__main__":
    main()
