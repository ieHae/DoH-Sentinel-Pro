"""Loopback-only smoke for async capture start/progress/stop lifecycle; not DoH."""
import json
import os
import pathlib
import socket
import threading
import time
import urllib.error
import urllib.request

APP = pathlib.Path(__file__).resolve().parents[2]
BASE = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8766")


def request_json(url, data=None):
    req = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    inventory = request_json(BASE + "/api/live/interfaces")
    loopback = next((x for x in inventory["interfaces"] if x.get("loopback")), None)
    if loopback is None:
        raise RuntimeError("No loopback capture interface reported")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 443))
    except OSError as exc:
        listener.close()
        raise RuntimeError("Could not bind temporary loopback-only HTTP listener on 127.0.0.1:443") from exc
    listener.listen(1)
    listener.settimeout(4)

    def serve_one():
        try:
            client, _ = listener.accept()
            client.settimeout(2)
            client.recv(512)
            client.sendall(b"HTTP/1.0 204 No Content\r\nContent-Length: 0\r\n\r\n")
            client.close()
        except OSError:
            pass
    threading.Thread(target=serve_one, daemon=True).start()

    started = request_json(BASE + "/api/live/start", json.dumps({
        "interface": loopback["name"], "max_duration_seconds": 30,
        "model_id": "pro-direct3-rf-v1", "consent": True
    }).encode("utf-8"))
    session_id = started["session_id"]
    result = {}
    errors = []
    try:
        client = socket.create_connection(("127.0.0.1", 443), timeout=2)
        client.sendall(b"GET /async-loopback-check HTTP/1.0\r\nHost: localhost\r\n\r\n")
        client.recv(256)
        client.close()
        # Model loading happens before pcap_open_live; wait for capture progress rather
        # than stopping during warm-up and falsely treating that as a capture failure.
        capture_deadline = time.time() + 8
        while time.time() < capture_deadline:
            state = request_json(BASE + "/api/live/session?id=" + session_id)
            if (state.get("progress") or {}).get("packets_captured", 0) > 0:
                break
            if state.get("state") == "failed":
                raise RuntimeError("Live capture failed before observing loopback traffic: " + str(state.get("error")))
            time.sleep(.1)
        request_json(BASE + "/api/live/stop?id=" + session_id, b"{}")
        deadline = time.time() + 10
        while time.time() < deadline:
            state = request_json(BASE + "/api/live/session?id=" + session_id)
            if state["state"] == "completed":
                result = state["result"]
                break
            if state["state"] == "failed":
                errors.append(state.get("error", "capture failed"))
                break
            time.sleep(.1)
    finally:
        listener.close()

    if errors or not result:
        raise RuntimeError("Async loopback capture did not complete: " + repr(errors))
    saved = request_json(BASE + "/api/session/" + session_id + "?limit=100&sort=newest")
    session_alerts = request_json(BASE + "/api/alerts?session_id=" + session_id)
    checks = {
        "async_session_created": started.get("status") == "started",
        "session_stop_requested": result.get("stopped_by_user") is True,
        "captured_local_test_packets": result.get("packets_captured", 0) > 0,
        "parsed_transport_flow": result.get("completed_flows", 0) > 0,
        "bounded_nonpromiscuous_capture": result.get("promiscuous") is False,
        "raw_capture_not_persisted": result.get("raw_capture_persisted") is False,
        "loopback_flow_retained_as_unknown": result.get("prediction_counts", {}).get("Unknown", 0) == result.get("completed_flows", 0),
        "no_raw_packet_persistence": result.get("raw_capture_persisted") is False,
        "throughput_reported": isinstance(result.get("capture_rate_packets_per_second"), (int, float)),
        "live_session_saved_in_history": saved.get("session", {}).get("source_kind") == "live" and saved.get("session", {}).get("id") == session_id,
        "persisted_rows_match_flow_count": len(saved.get("predictions", [])) == saved.get("total") == result.get("completed_flows"),
        "session_alerts_are_queryable": isinstance(session_alerts, list),
    }
    output = {
        "run_id": "async-live-loopback-smoke-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "interface_description": loopback["description"],
        "duration_limit_seconds": 30,
        "packets_captured": result.get("packets_captured"),
        "captured_frame_bytes_observed_only": result.get("captured_frame_bytes"),
        "transport_flows": result.get("transport_flows"),
        "capture_rate_packets_per_second": result.get("capture_rate_packets_per_second"),
        "prediction_counts": result.get("prediction_counts"),
        "history_rows": saved.get("total"),
        "session_alert_rows": len(session_alerts),
        "stopped_by_user": result.get("stopped_by_user"),
        "promiscuous": result.get("promiscuous"),
        "raw_capture_persisted": result.get("raw_capture_persisted"),
        "scope": "Local loopback HTTP/TCP plumbing only; this is not DoH, physical-interface capture, external validation, or a model-quality test.",
    }
    output_dir = APP / "runs" / "live_capture_async_smoke_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "RESULT.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if output["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
