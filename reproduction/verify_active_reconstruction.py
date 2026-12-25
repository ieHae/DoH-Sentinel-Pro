"""Independent artifact, ID, label, metric, and split-overlap acceptance checks."""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from audit_dataset import STAT28
from preprocess import read_layer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "active_reconstruction"
DATA = Path(__file__).resolve().parents[1] / "data" / "Total_CSVs"
MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]


def digest_ids(ids):
    h = hashlib.sha256()
    for value in ids:
        h.update(str(value).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def metrics(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1])
    return {"rows": int(len(y)), "accuracy": float(accuracy_score(y, p)),
            "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
            "precision_binary_class0": float(precision_score(y, p, average="binary", pos_label=0, zero_division=0)),
            "recall_binary_class0": float(recall_score(y, p, average="binary", pos_label=0, zero_division=0)),
            "f1_binary_class0": float(f1_score(y, p, average="binary", pos_label=0, zero_division=0)),
            "precision_binary_class1": float(precision_score(y, p, average="binary", pos_label=1, zero_division=0)),
            "recall_binary_class1": float(recall_score(y, p, average="binary", pos_label=1, zero_division=0)),
            "f1_binary_class1": float(f1_score(y, p, average="binary", pos_label=1, zero_division=0)),
            "confusion_matrix": cm.tolist(),
            "class_counts": {str(c): int(np.sum(y == c)) for c in (0, 1)}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",type=Path,default=DATA)
    args=ap.parse_args()
    meta, numeric, _ = read_layer(args.data_dir.resolve(), 2, "table28")
    y_all = meta["_y"].to_numpy(dtype=np.int8)
    all_ids = meta["_row_id"].astype(str).to_numpy()
    id_to_ix = {rid: i for i, rid in enumerate(all_ids)}
    selections = pd.read_csv(OUT / "tables" / "selected_by_validation.csv", encoding="utf-8-sig")
    test_results = pd.read_csv(OUT / "tables" / "locked_test_results.csv", encoding="utf-8-sig")
    trials = pd.read_csv(OUT / "tables" / "validation_trials.csv", encoding="utf-8-sig")
    report = {"status": "passed", "models": {}, "checks": [], "exact_reproduction_status": "not_verified",
              "tensorflow_version": tf.__version__,
              "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")]}
    overlap_audit = {}
    for row in selections.to_dict("records"):
        model_name, protocol = row["model"], row["protocol"]
        mpath = OUT / "splits" / f"{protocol}_locked_split.csv.gz"
        manifest = pd.read_csv(mpath, compression="gzip")
        ids = manifest["row_id"].astype(str).to_numpy()
        if len(ids) != len(set(ids)):
            raise AssertionError(f"Duplicate row IDs in cohort manifest {protocol}")
        ix = np.asarray([id_to_ix[rid] for rid in ids], dtype=np.int64)
        if not np.array_equal(y_all[ix], manifest["label"].to_numpy(dtype=np.int8)):
            raise AssertionError(f"Label mismatch against original CSV for {model_name}")
        parts = manifest["partition"].astype(str).to_numpy()
        test_ids = ids[parts == "test"]
        test_path = Path(str(test_results.loc[test_results.model == model_name, "test_prediction_csv"].iloc[0]))
        if not test_path.is_absolute():
            test_path = ROOT / test_path
        pred = pd.read_csv(test_path, encoding="utf-8-sig")
        expected_test_ids = test_ids
        if pred["row_id"].astype(str).tolist() != expected_test_ids.tolist():
            raise AssertionError(f"Prediction row order/identity differs from locked test IDs for {model_name}")
        if not np.array_equal(pred["y_true"].to_numpy(dtype=np.int8), y_all[ix[parts == "test"]]):
            raise AssertionError(f"Test prediction labels changed for {model_name}")
        mt = metrics(pred["y_true"].to_numpy(dtype=np.int8), pred["y_pred"].to_numpy(dtype=np.int8))
        stored = test_results.loc[test_results.model == model_name].iloc[0]
        if int(stored["test_rows"]) != mt["rows"]:
            raise AssertionError(f"Stored test count differs for {model_name}")
        if json.loads(stored["test_confusion_matrix"]) != mt["confusion_matrix"]:
            raise AssertionError(f"Stored confusion matrix differs from recomputed predictions for {model_name}")
        for col, key in [("test_accuracy", "accuracy"), ("test_precision_macro", "precision_macro"),
                         ("test_recall_macro", "recall_macro"), ("test_f1_macro", "f1_macro")]:
            if abs(float(stored[col]) - mt[key]) > 1e-12:
                raise AssertionError(f"Stored {col} differs from prediction recomputation for {model_name}")
        selected_dir = OUT / "selected" / model_name
        model_path = selected_dir / "best_validation_model.h5"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        tf.keras.backend.clear_session()
        trained_model = tf.keras.models.load_model(str(model_path), compile=False)
        feature_count = int(row["feature_count"])
        if int(trained_model.count_params()) <= 0:
            raise AssertionError(f"No trainable parameters in selected model {model_name}")
        if trained_model.input_shape[-1] != feature_count:
            raise AssertionError(f"Selected architecture feature count mismatch for {model_name}")
        # Hash exact predictor rows per partition to expose repeated feature
        # vectors that survive a row-ID split. This is diagnostic, not a change
        # to or selection criterion for the test.
        relevant_features = list(STAT28)
        if feature_count == 26:
            relevant_features = [f for f in STAT28 if f not in {"PacketTimeMode", "PacketTimeStandardDeviation"}]
        hashes = pd.util.hash_pandas_object(numeric.iloc[ix][relevant_features], index=False).to_numpy(dtype=np.uint64)
        group_hashes = {p: set(map(int, hashes[parts == p])) for p in ("fit", "validation", "test")}
        overlap = {"fit_validation_unique_hash_intersection": len(group_hashes["fit"] & group_hashes["validation"]),
                   "fit_test_unique_hash_intersection": len(group_hashes["fit"] & group_hashes["test"]),
                   "validation_test_unique_hash_intersection": len(group_hashes["validation"] & group_hashes["test"]),
                   "scope": "exact selected input-feature vector hashes; rows retain distinct source IDs"}
        overlap_audit[model_name] = overlap
        report["models"][model_name] = {
            "protocol": protocol, "selected_trial_id": row["trial_id"],
            "selected_feature_set": row["feature_set"], "feature_count": feature_count,
            "input_shape": str(trained_model.input_shape), "parameter_count": int(trained_model.count_params()),
            "split_counts": {p: int(np.sum(parts == p)) for p in ("fit", "validation", "test")},
            "split_class_counts": {p: {str(c): int(np.sum(y_all[ix[parts == p]] == c)) for c in (0, 1)}
                                   for p in ("fit", "validation", "test")},
            "test_ids_sha256": digest_ids(test_ids), "test_metrics_recomputed_from_predictions": mt,
            "checkpoint": str(model_path), "test_predictions": str(test_path),
            "validation_trials_for_model": int(np.sum(trials.model == model_name)),
            "artifact_integrity": "passed"}
        report["checks"].extend([f"{model_name}: source IDs unique and labels match original CSV",
                                 f"{model_name}: prediction IDs/order equal locked test manifest",
                                 f"{model_name}: confusion matrix and metrics recomputed from saved prediction",
                                 f"{model_name}: selected checkpoint loads and input shape is consistent"])
    (OUT / "tables" / "partition_feature_overlap_audit.json").write_text(
        json.dumps(overlap_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    report["feature_vector_overlap_across_partitions"] = overlap_audit
    report["complete"] = len(report["models"]) == 5
    (OUT / "ACCEPTANCE.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "models": {
        name: {"n": info["test_metrics_recomputed_from_predictions"]["rows"],
               "macro_f1": round(info["test_metrics_recomputed_from_predictions"]["f1_macro"], 6),
               "cm": info["test_metrics_recomputed_from_predictions"]["confusion_matrix"]}
        for name, info in report["models"].items()}, "overlap": overlap_audit,
        "gpu_devices": report["gpu_devices"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
