"""Derive Unknown-as-error decision metrics from frozen test predictions."""
from __future__ import print_function

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:
    from .evaluation_metrics import multiclass_metrics_with_abstention
except (ImportError, ValueError):
    from evaluation_metrics import multiclass_metrics_with_abstention

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = ROOT / "research" / "pro" / "direct3_rf_v1"
DEFAULT_OUTPUT = RUN / "OPERATIONAL_METRICS.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(result_path, prediction_path):
    result_path = pathlib.Path(result_path).resolve(strict=True)
    prediction_path = pathlib.Path(prediction_path).resolve(strict=True)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    with np.load(str(prediction_path), allow_pickle=False) as saved:
        y_true = saved["y_true"].copy()
        y_pred = saved["y_pred"].copy()
        unknown = saved["unknown"].astype(bool, copy=True)
        identities = saved["identity"].copy()
    if not (len(y_true) == len(y_pred) == len(unknown) == len(identities)):
        raise ValueError("Frozen test arrays have inconsistent lengths")
    if len(set(identities.tolist())) != len(identities):
        raise ValueError("Frozen test identity list contains duplicates")
    if len(y_true) != int(result["metrics"]["n"]):
        raise ValueError("Prediction row count does not match the published run metrics")
    raw_accuracy = float(accuracy_score(y_true, y_pred))
    raw_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if abs(raw_accuracy - float(result["metrics"]["accuracy"])) > 1e-12:
        raise ValueError("Raw accuracy does not match the preserved RESULT.json")
    if abs(raw_macro_f1 - float(result["metrics"]["macro_f1"])) > 1e-12:
        raise ValueError("Raw Macro-F1 does not match the preserved RESULT.json")

    final_pred = y_pred.copy()
    final_pred[unknown] = 3
    decision_metrics = multiclass_metrics_with_abstention(
        y_true, final_pred, class_labels=(0, 1, 2), abstain_label=3, malicious_label=2
    )
    decision_metrics["unknown_rate"] = float(unknown.mean())
    decision_metrics["coverage"] = float((~unknown).mean())
    return {
        "schema_version": "pro-direct3-operational-metrics-v1",
        "run_id": result["run_id"],
        "scope": "same-source locked CIRA identity test; derived from frozen predictions; not external generalization",
        "test_rows": int(len(y_true)),
        "test_used_for_selection": bool(result["protocol"]["test_used_for_selection"]),
        "class_order": result["protocol"]["classes"],
        "prediction_order": result["protocol"]["classes"] + ["Unknown / Needs Review"],
        "raw_argmax_metrics_before_abstention": {
            "accuracy": raw_accuracy,
            "macro_f1": raw_macro_f1,
            "note": "Preserved metrics from RESULT.json; raw classifier argmax before the OOD abstention rule.",
        },
        "decision_metrics_unknown_as_error": decision_metrics,
        "provenance": {
            "result_json_sha256": sha256_file(result_path),
            "test_outputs_npz_sha256": sha256_file(prediction_path),
            "unknown_mask_source": "test_outputs.npz:unknown; validation-derived threshold unchanged",
            "test_identity_count": int(len(identities)),
            "test_identity_unique": True,
            "test_used_for_selection": False,
        },
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "This is a derived operational view of the unchanged test predictions. Unknown contributes to accuracy errors and to the false-negative count of the true class. The raw research metrics remain preserved in RESULT.json.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", default=str(RUN / "RESULT.json"))
    parser.add_argument("--predictions", default=str(RUN / "test_outputs.npz"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--replace", action="store_true", help="Explicitly replace an existing derived metrics file")
    args = parser.parse_args()
    output = pathlib.Path(args.output).resolve()
    if output.exists() and not args.replace:
        raise SystemExit("Refusing to overwrite existing operational metrics: " + str(output))
    result = build(args.result, args.predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": "written", "output": str(output),
                      "test_rows": result["test_rows"],
                      "unknown_count": result["decision_metrics_unknown_as_error"]["unknown_count"],
                      "accuracy_unknown_as_error": result["decision_metrics_unknown_as_error"]["accuracy"],
                      "raw_argmax_accuracy": result["raw_argmax_metrics_before_abstention"]["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
