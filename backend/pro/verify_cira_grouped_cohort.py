"""Verify the grouped-cohort run, its identity partitions, predictions and provenance hashes."""
from __future__ import print_function

import hashlib
import json
import pathlib
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = ROOT / "research/pro/cira_grouped_cohort_v1"
RESULT = RUN / "RESULT.json"
OUTPUT = RUN / "test_predictions.npz"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity_file(name):
    values = (RUN / name).read_text(encoding="ascii").splitlines()
    if len(values) != len(set(values)):
        raise AssertionError("Duplicate identity in %s" % name)
    return values


def close(actual, expected):
    return abs(float(actual) - float(expected)) <= 1e-12


def main():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    with np.load(OUTPUT, allow_pickle=False) as data:
        identities = data["identity"].astype(str).tolist()
        y_true = data["y_true"].astype(np.int64)
        y_pred = data["y_pred"].astype(np.int64)
        probabilities = data["probabilities"]
        unknown = data["unknown"].astype(bool)
    fit = identity_file("fit_identities.txt")
    validation = identity_file("validation_identities.txt")
    test = identity_file("test_identities.txt")
    intersections = {
        "fit_validation": len(set(fit) & set(validation)),
        "fit_test": len(set(fit) & set(test)),
        "validation_test": len(set(validation) & set(test)),
    }
    if any(intersections.values()):
        raise AssertionError("Identity partitions overlap: %r" % intersections)
    if intersections != result["protocol"]["fit_validation_test_identity_intersections"]:
        raise AssertionError("Stored identity intersection counts do not match the identity lists")
    if identities != test:
        raise AssertionError("Prediction identity order differs from the locked test identity file")
    if len(y_true) != len(test) or len(y_pred) != len(test) or len(unknown) != len(test):
        raise AssertionError("Prediction arrays do not align to test identities")
    if probabilities.shape != (len(test), 3):
        raise AssertionError("Expected 3-class calibrated probabilities")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError("Probability rows must be finite and sum to one")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    metrics = result["metrics"]
    malicious = y_true == 2
    malicious_alerted = malicious & (y_pred == 2) & (~unknown)
    if matrix != metrics["confusion_matrix_rows_true_cols_pred"]:
        raise AssertionError("Confusion matrix differs from stored result")
    if not close(accuracy_score(y_true, y_pred), metrics["accuracy"]):
        raise AssertionError("Accuracy does not recompute")
    if not close(f1_score(y_true, y_pred, average="macro"), metrics["macro_f1"]):
        raise AssertionError("Macro-F1 does not recompute")
    recall = float(malicious_alerted.sum() / max(1, int(malicious.sum())))
    if not close(recall, metrics["malicious_operating_metrics"]["malicious_recall_after_unknown_abstention"]):
        raise AssertionError("Malicious recall after abstention does not recompute")
    if result["protocol"]["test_used_for_model_selection"] or result["protocol"]["test_used_for_threshold_selection"]:
        raise AssertionError("Test use policy flags must remain false")
    provenance_checks = []
    for source in result["provenance"]:
        path = pathlib.Path(source["file"])
        if not path.is_file() or path.stat().st_size != source["bytes"]:
            raise AssertionError("Provenance file absent or changed size: %s" % path)
        current_sha = sha256_file(path)
        if current_sha != source["sha256"]:
            raise AssertionError("Provenance SHA-256 mismatch: %s" % path)
        provenance_checks.append({"file": str(path), "sha256_verified": True, "bytes": source["bytes"]})
    report = {
        "status": "pass",
        "verified_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": result["run_id"],
        "checks": {
            "unique_fit_validation_test_identities": True,
            "fit_validation_test_intersections": intersections,
            "prediction_identity_order_matches_test_list": True,
            "confusion_matrix_recomputed": True,
            "accuracy_recomputed": True,
            "macro_f1_recomputed": True,
            "malicious_recall_after_abstention_recomputed": True,
            "test_not_used_for_model_or_threshold_selection": True,
        },
        "counts": {"fit": len(fit), "validation": len(validation), "test": len(test)},
        "provenance_sha256": provenance_checks,
        "claim_scope": result["claim_scope"],
        "note": "This verifies artifact integrity and within-CIRA capture/tool-group separation. It does not establish independent cross-dataset generalization.",
    }
    output = ROOT / "runs" / "verify_cira_grouped_cohort.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
