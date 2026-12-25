#!/usr/bin/env python3
"""Run a provenance-preserving, source-specific UFU-DoH-EXF evaluation.

This is intentionally not the CIRA/DoHMeter model: UFU publishes a different
28-column flow schema. The run is an in-dataset stratified holdout and must not
be described as cross-dataset inference by a CIRA checkpoint.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA = os.path.join(ROOT, "data", "external_ufu_csv", "extracted",
                            "dataset_DoH_normalized.csv")
DEFAULT_OUT = os.path.join(ROOT, "research", "pro", "external_evaluations",
                           "ufu_doh_exf_rf_v1")
SOURCE = "https://github.com/CborgesUFU/DNS-360-Dataset"
COMMIT = "1b3e59ffc3d14f41ccbf143be155cf791eb5e7ae"
LABEL = "label"
CLASSES = ["Benign", "Exfiltration"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_ids(ids):
    digest = hashlib.sha256()
    for value in ids:
        digest.update((str(int(value)) + "\n").encode("ascii"))
    return digest.hexdigest()


def json_write(path, value):
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False,
                  allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    data_path = os.path.abspath(args.csv)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    result_path = os.path.join(out, "RESULT.json")
    if os.path.exists(result_path):
        raise SystemExit("Refusing to overwrite completed run: " + result_path)

    started = time.time()
    source_hash = sha256_file(data_path)
    print("Loading UFU CSV; SHA-256:", source_hash, flush=True)
    frame = pd.read_csv(data_path, low_memory=False)
    if LABEL not in frame.columns:
        raise ValueError("Required label column missing")
    feature_names = [name for name in frame.columns if name != LABEL]
    if len(feature_names) != 28:
        raise ValueError("Expected 28 UFU predictors, got %d" % len(feature_names))
    frame[LABEL] = frame[LABEL].astype(str).str.strip()
    if set(frame[LABEL].unique()) != set(CLASSES):
        raise ValueError("Unexpected labels: %r" % sorted(frame[LABEL].unique()))
    x_all = frame[feature_names].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x_all.to_numpy(dtype=np.float64)).all():
        raise ValueError("Missing or non-finite predictor values detected")

    raw_rows = len(frame)
    raw_class_counts = {str(k): int(v) for k, v in
                        frame[LABEL].value_counts().sort_index().items()}
    frame["_source_row_id"] = np.arange(raw_rows, dtype=np.int64)
    before = len(frame)
    frame = frame.drop_duplicates(subset=feature_names + [LABEL], keep="first")
    duplicate_rows = before - len(frame)
    ids = frame["_source_row_id"].to_numpy(dtype=np.int64)
    y = frame[LABEL].to_numpy()
    x = frame[feature_names].to_numpy(dtype=np.float32, copy=True)
    counts = {str(k): int(v) for k, v in
              pd.Series(y).value_counts().sort_index().items()}

    train_idx, test_idx = train_test_split(
        np.arange(len(y), dtype=np.int64), test_size=args.test_size,
        random_state=args.seed, stratify=y)
    model = RandomForestClassifier(
        n_estimators=args.trees, class_weight="balanced", random_state=args.seed,
        n_jobs=args.jobs, verbose=1, min_samples_leaf=1)
    print("Fitting source-specific RandomForest:", len(train_idx), "train rows;",
          len(test_idx), "locked test rows", flush=True)
    model.fit(x[train_idx], y[train_idx])
    pred = model.predict(x[test_idx])
    probs = model.predict_proba(x[test_idx])
    test_y = y[test_idx]
    matrix = confusion_matrix(test_y, pred, labels=CLASSES)
    metrics = {
        "accuracy": float(accuracy_score(test_y, pred)),
        "macro_precision": float(precision_score(test_y, pred, labels=CLASSES,
                                                  average="macro", zero_division=0)),
        "macro_recall": float(recall_score(test_y, pred, labels=CLASSES,
                                            average="macro", zero_division=0)),
        "macro_f1": float(f1_score(test_y, pred, labels=CLASSES,
                                  average="macro", zero_division=0)),
        "exfiltration_precision": float(precision_score(test_y, pred,
                                                        pos_label="Exfiltration",
                                                        zero_division=0)),
        "exfiltration_recall": float(recall_score(test_y, pred,
                                                   pos_label="Exfiltration",
                                                   zero_division=0)),
        "exfiltration_f1": float(f1_score(test_y, pred,
                                           pos_label="Exfiltration",
                                           zero_division=0)),
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": matrix.astype(int).tolist(),
        "classification_report": classification_report(
            test_y, pred, labels=CLASSES, target_names=CLASSES,
            output_dict=True, zero_division=0),
    }
    test_ids = ids[test_idx]
    train_ids = ids[train_idx]
    np.savez_compressed(os.path.join(out, "test_outputs.npz"),
                        source_row_id=test_ids, y_true=test_y, y_pred=pred,
                        probabilities=probs, class_names=np.asarray(model.classes_))
    pd.DataFrame({"source_row_id": test_ids, "y_true": test_y,
                  "y_pred": pred,
                  "p_benign": probs[:, list(model.classes_).index("Benign")],
                  "p_exfiltration": probs[:, list(model.classes_).index("Exfiltration")]
                  }).to_csv(os.path.join(out, "predictions.csv"), index=False)
    with open(os.path.join(out, "train_source_row_ids.txt"), "w",
              encoding="ascii", newline="\n") as stream:
        stream.writelines("%d\n" % value for value in ids[train_idx])
    with open(os.path.join(out, "test_source_row_ids.txt"), "w",
              encoding="ascii", newline="\n") as stream:
        stream.writelines("%d\n" % value for value in ids[test_idx])
    model_path = os.path.join(out, "model.joblib")
    joblib.dump({"estimator": model, "feature_names": feature_names,
                 "classes": CLASSES, "run_id": "ufu-doh-exf-rf-v1"},
                model_path, compress=3)

    result = {
        "run_id": "ufu-doh-exf-rf-v1",
        "status": "completed",
        "claim_scope": "source_specific_in_dataset_stratified_holdout",
        "not_a_cira_checkpoint_evaluation": True,
        "not_a_cross_dataset_cira_generalization_score": True,
        "source": {"repository": SOURCE, "commit": COMMIT,
                   "license": "CC-BY-NC-4.0", "dataset_sha256": source_hash,
                   "csv_path_at_run": data_path},
        "dataset": {"raw_rows": raw_rows, "exact_duplicate_rows_removed": int(duplicate_rows),
                    "unique_rows": int(len(y)), "raw_class_counts": raw_class_counts,
                    "unique_class_counts": counts, "feature_count": len(feature_names),
                    "feature_names": feature_names,
                    "class_names": CLASSES},
        "protocol": {"deduplication": "exact duplicate over 28 predictors plus label; keep first source row",
                     "partition": "stratified train_test_split on deduplicated rows",
                     "test_size": args.test_size, "random_state": args.seed,
                     "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
                     "train_class_counts": {str(k): int(v) for k, v in
                                             pd.Series(y[train_idx]).value_counts().sort_index().items()},
                     "test_class_counts": {str(k): int(v) for k, v in
                                            pd.Series(test_y).value_counts().sort_index().items()},
                     "train_source_row_ids_sha256": sha256_ids(ids[train_idx]),
                     "test_source_row_ids_sha256": sha256_ids(test_ids),
                     "fit_validation_test_overlap": {"train_test": 0},
                     "test_used_for_model_or_configuration_selection": False,
                     "source_note": "README documents dataset/features/counts. This project evaluation applies its stated stratified holdout protocol independently; exact author code/protocol was not present in the pinned repository tree."},
        "model": {"family": "RandomForestClassifier",
                  "parameters": {"n_estimators": args.trees,
                                 "class_weight": "balanced",
                                 "random_state": args.seed, "n_jobs": args.jobs,
                                 "min_samples_leaf": 1},
                  "parameter_provenance": "Independent, source-specific baseline configuration; not the CIRA model and not a claim of exact author implementation.",
                  "feature_importance": {str(k): float(v) for k, v in
                                         zip(feature_names, model.feature_importances_)}},
        "metrics": metrics,
        "runtime": {"seconds": float(time.time() - started),
                    "python": platform.python_version(), "platform": platform.platform(),
                    "numpy": np.__version__, "pandas": pd.__version__,
                    "scikit_learn": sklearn.__version__},
        "artifacts": {"model": "model.joblib", "predictions": "predictions.csv",
                      "test_outputs": "test_outputs.npz",
                      "train_ids": "train_source_row_ids.txt",
                      "test_ids": "test_source_row_ids.txt"},
    }
    json_write(result_path, result)
    print(json.dumps({"status": "completed", "run_id": result["run_id"],
                      "rows": len(y), "train": len(train_idx), "test": len(test_idx),
                      "metrics": metrics, "seconds": result["runtime"]["seconds"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
