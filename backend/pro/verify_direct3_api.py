"""End-to-end API/offline prediction parity check for registered direct3 models."""
from __future__ import print_function
import csv
import hashlib
import io
import json
import os
import pathlib
import sys
import urllib.request
import uuid

import numpy as np
import pandas as pd

APP = pathlib.Path(__file__).resolve().parents[2]
BACKEND = APP / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from pro.model_integrity import resolve_verified_checkpoint, validate_bundle_compatibility
import joblib

BASE_URL = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8768")
INPUT = APP / "data" / "demo" / "demo_mixed.csv"
MODEL_IDS = ["pro-direct3-rf-v1", "pro-direct3-benign-priorweighted-v1"]


def upload(model_id, raw):
    boundary = "----DoHSentinel" + uuid.uuid4().hex
    body = b""
    if model_id is not None:
        body += ("--%s\r\nContent-Disposition: form-data; name=\"model_id\"\r\n\r\n%s\r\n" % (boundary, model_id)).encode("utf-8")
    body += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"demo_mixed.csv\"\r\nContent-Type: text/csv\r\n\r\n" % boundary).encode("ascii")
    body += raw + ("\r\n--%s--\r\n" % boundary).encode("ascii")
    request = urllib.request.Request(BASE_URL + "/api/pro/direct3", body,
        {"Content-Type": "multipart/form-data; boundary=" + boundary}, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    raw = INPUT.read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), low_memory=False)
    results = []
    for model_id in MODEL_IDS:
        payload = upload(model_id, raw)
        summary = payload["summary"]
        checkpoint, entry = resolve_verified_checkpoint(APP, model_id)
        bundle = joblib.load(str(checkpoint))
        validate_bundle_compatibility(bundle, entry)
        x = frame[bundle["features"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        probs = bundle["model"].predict_proba(x)
        raw_pred = probs.argmax(axis=1)
        pred = raw_pred.copy()
        threshold = bundle.get("benign_threshold")
        if threshold is not None:
            pred[probs[:, 1] >= float(threshold)] = 1
        scores = bundle["ood_detector"].score_samples(np.nan_to_num(x, nan=0., posinf=0., neginf=0.))
        unknown = scores < float(bundle["ood_threshold"])
        expected_pred = np.where(unknown, "Unknown / Needs Review", np.asarray(bundle["class_names"])[pred])
        expected_raw = np.asarray(bundle["class_names"])[raw_pred]
        with urllib.request.urlopen(BASE_URL + summary["download_url"], timeout=30) as response:
            rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))
        actual_pred = np.asarray([r["predicted_class"] for r in rows])
        actual_raw = np.asarray([r["raw_argmax_class"] for r in rows])
        actual_conf = np.asarray([float(r["confidence"]) for r in rows])
        expected_conf = probs[np.arange(len(pred)), pred]
        if len(rows) != len(frame):
            raise AssertionError("API export row count mismatch for %s" % model_id)
        if not np.array_equal(actual_pred, expected_pred):
            raise AssertionError("API final prediction mismatch for %s" % model_id)
        if not np.array_equal(actual_raw, expected_raw):
            raise AssertionError("API raw argmax mismatch for %s" % model_id)
        if not np.allclose(actual_conf, expected_conf, rtol=1e-7, atol=1e-8):
            raise AssertionError("API chosen-class confidence mismatch for %s" % model_id)
        results.append({"model_id": model_id, "run_id": summary["run_id"],
            "rows": len(rows), "final_prediction_parity": True, "raw_argmax_parity": True,
            "chosen_class_confidence_parity": True, "unknown_rows": summary["unknown_rows"],
            "decision_policy": summary["decision_policy"],
            "metrics": summary.get("metrics"), "elapsed_seconds": summary["elapsed_seconds"]})

    # An omitted model_id must remain the baseline route.
    default_payload = upload(None, raw)
    if default_payload["summary"]["run_id"] != "pro-direct3-rf-v1":
        raise AssertionError("API baseline default has changed")
    result = {"status": "pass", "api_base": BASE_URL,
        "input": {"name": INPUT.name, "sha256": hashlib.sha256(raw).hexdigest(), "rows": len(frame)},
        "checks": results, "baseline_default_preserved": True,
        "note": "Demo fixture is an integration smoke input; these metrics are not model selection or an independent evaluation."}
    output = APP / "runs" / "direct3_api_smoke_v1" / "API_SMOKE.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "input_rows": len(frame),
        "model_ids": [x["model_id"] for x in results], "baseline_default_preserved": True}, indent=2))


if __name__ == "__main__":
    main()
