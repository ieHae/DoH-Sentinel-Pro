"""Repeatable loopback-only live-capture plumbing check; no external traffic."""
from __future__ import print_function
import json
import os
import pathlib
import socket
import threading
import time
import urllib.request

APP = pathlib.Path(__file__).resolve().parents[2]
BASE_URL = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8768")


def request_json(url, data=None):
    req = urllib.request.Request(url, data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    inventory = request_json(BASE_URL + "/api/live/interfaces")
    loopbacks = [x for x in inventory["interfaces"] if x.get("loopback")]
    if not loopbacks:
        raise RuntimeError("Npcap did not report a loopback interface")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 443))
    except OSError as exc:
        listener.close()
        raise RuntimeError("Could not bind temporary loopback-only test listener on port 443") from exc
    listener.listen(1)
    listener.settimeout(5)
    def serve_one():
        try:
            client, _ = listener.accept()
            client.settimeout(1)
            client.recv(512)
            client.sendall(b"HTTP/1.0 204 No Content\r\nContent-Length: 0\r\n\r\n")
            client.close()
        except OSError:
            pass
    threading.Thread(target=serve_one, daemon=True).start()
    result = {}
    capture_error = {}
    def capture_once():
        body = {"interface": loopbacks[0]["name"], "duration_seconds": 3,
                "model_id": "pro-direct3-rf-v1", "consent": True}
        try:
            result.update(request_json(BASE_URL + "/api/live/analyze", json.dumps(body).encode("utf-8")))
        except Exception as exc:
            capture_error["error"] = str(exc)
    thread = threading.Thread(target=capture_once)
    thread.start()
    time.sleep(0.4)
    client = socket.create_connection(("127.0.0.1", 443), timeout=2)
    client.sendall(b"GET /capture-plumbing-check HTTP/1.0\r\nHost: localhost\r\n\r\n")
    client.recv(256)
    client.close()
    thread.join(timeout=12)
    listener.close()
    if thread.is_alive():
        raise RuntimeError("Capture request did not finish")
    if capture_error:
        raise RuntimeError(capture_error["error"])
    checks = {
        "loopback_interface_selected": result.get("interface") == loopbacks[0]["name"],
        "captured_test_packets": int(result.get("packets_captured", 0)) > 0,
        "flow_parsed": int(result.get("transport_flows", 0)) > 0,
        "raw_capture_not_persisted": result.get("raw_capture_persisted") is False,
        "non_promiscuous": result.get("promiscuous") is False,
        "loopback_linktype_abstains": result.get("model_state") == "unknown_review_only_linktype_feature_contract_unverified",
        "all_loopback_flows_unknown": result.get("prediction_counts", {}).get("Unknown / Needs Review") == result.get("transport_flows")
    }
    output = {"run_id": "live-loopback-capture-plumbing-v1",
        "status": "pass" if all(checks.values()) else "fail", "checks": checks,
        "interface_description": loopbacks[0]["description"],
        "duration_seconds": result.get("duration_seconds"), "linktype": result.get("linktype"),
        "packets_captured": result.get("packets_captured"), "captured_frame_bytes": result.get("capture_bytes_in_memory"),
        "transport_flows": result.get("transport_flows"), "prediction_counts": result.get("prediction_counts"),
        "capture_filter": result.get("capture_filter"), "promiscuous": result.get("promiscuous"),
        "raw_capture_persisted": result.get("raw_capture_persisted"),
        "scope": "Loopback plumbing only, using one locally generated HTTP connection. This is not DoH traffic, a physical-interface test, a labeled PCAP benchmark, or a detection-quality result."}
    out = APP / "research" / "pro" / "live_capture_smoke_v1" / "RESULT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if output["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
