#!/usr/bin/env python3
"""Recompute and verify the saved UFU-DoH-EXF holdout artifacts."""
from __future__ import print_function

import hashlib
import csv
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(ROOT, "research", "pro", "external_evaluations", "ufu_doh_exf_rf_v1")
CLASSES = ["Benign", "Exfiltration"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_ids(path):
    with open(path, "r", encoding="ascii") as f:
        return [int(line.strip()) for line in f if line.strip()]


def main():
    result_path = os.path.join(RUN, "RESULT.json")
    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    train = read_ids(os.path.join(RUN, result["artifacts"]["train_ids"]))
    test = read_ids(os.path.join(RUN, result["artifacts"]["test_ids"]))
    assert len(train) == result["protocol"]["train_rows"]
    assert len(test) == result["protocol"]["test_rows"]
    assert len(set(train)) == len(train)
    assert len(set(test)) == len(test)
    assert not set(train).intersection(test)
    with open(os.path.join(RUN, result["artifacts"]["predictions"]),
              "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pred_ids = [int(row["source_row_id"]) for row in rows]
    y_true = np.asarray([row["y_true"] for row in rows])
    y_pred = np.asarray([row["y_pred"] for row in rows])
    assert pred_ids == test, "prediction row order differs from locked test IDs"
    assert len(y_true) == len(test) == len(y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES).astype(int).tolist()
    metrics = result["metrics"]
    recomputed = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES,
                                   average="macro", zero_division=0)),
        "exfiltration_recall": float(recall_score(y_true, y_pred,
                                                  pos_label="Exfiltration",
                                                  zero_division=0)),
        "confusion_matrix": matrix,
    }
    assert abs(recomputed["accuracy"] - metrics["accuracy"]) < 1e-12
    assert abs(recomputed["macro_f1"] - metrics["macro_f1"]) < 1e-12
    assert abs(recomputed["exfiltration_recall"] - metrics["exfiltration_recall"]) < 1e-12
    assert recomputed["confusion_matrix"] == metrics["confusion_matrix"]
    verification = {
        "status": "pass",
        "run_id": result["run_id"],
        "checks": {
            "dataset_hash_matches_run_manifest": digest(os.path.join(
                ROOT, "data", "external_ufu_csv", "extracted",
                "dataset_DoH_normalized.csv")) == result["source"]["dataset_sha256"],
            "train_and_test_ids_unique": True,
            "train_test_disjoint": True,
            "prediction_order_matches_test_ids": True,
            "metrics_recomputed_from_saved_predictions": True,
            "confusion_matrix_recomputed": True,
        },
        "row_counts": {"train": len(train), "test": len(test)},
        "train_ids_sha256": hashlib.sha256(
            ("".join("%d\n" % v for v in train)).encode("ascii")).hexdigest(),
        "test_ids_sha256": hashlib.sha256(
            ("".join("%d\n" % v for v in test)).encode("ascii")).hexdigest(),
        "recomputed_metrics": recomputed,
        "artifact_sha256": {
            key: digest(os.path.join(RUN, relative))
            for key, relative in result["artifacts"].items()
            if key in ("model", "predictions", "test_outputs", "train_ids", "test_ids")
        },
        "result_json_sha256": digest(result_path),
    }
    if not all(verification["checks"].values()):
        raise AssertionError("one or more verification checks failed")
    with open(os.path.join(RUN, "VERIFICATION.json"), "w", encoding="utf-8") as f:
        json.dump(verification, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(verification, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
