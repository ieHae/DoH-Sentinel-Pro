"""Validation-only hyperparameter search for Layer-2 models on frozen tests.

The four Phase-5 Layer-2 test cohorts are frozen by their saved ID manifests.
Fresh models are trained on the candidate training rows, with a new stratified
validation split. Test IDs and labels are not used until all trial choices have
been made. Existing checkpoints/predictions are read only as the frozen
baseline and split provenance; no old model checkpoint is loaded for tuning.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import os
import random
import shutil
import time
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from models import build_model
from preprocess import read_layer


ROOT = Path(__file__).resolve().parent
TUNED_MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
PAPER_MODEL_ORDER = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
L2_ROOT = ROOT / "output" / "phase5" / "paper_test_only_tf241"
REFERENCE_METRICS = ROOT / "reported_results.csv"
BASELINE_RUNS = ROOT / "output" / "final_reconstruction" / "experiment_results"


TRIALS = [
    {"name": "adam_balanced_minmax", "optimizer": "adam", "learning_rate": .001,
     "batch_size": 64, "dropout": .5, "balance": "undersample", "target": None,
     "scaler": "minmax_iqr"},
    {"name": "adam_weighted_minmax", "optimizer": "adam", "learning_rate": .0003,
     "batch_size": 128, "dropout": .3, "balance": "class_weight", "target": None,
     "scaler": "minmax_iqr"},
    {"name": "nadam_oversample", "optimizer": "nadam", "learning_rate": .001,
     "batch_size": 64, "dropout": .3, "balance": "oversample", "target": 6000,
     "scaler": "minmax_iqr"},
    {"name": "adam_low_lr", "optimizer": "adam", "learning_rate": .0001,
     "batch_size": 32, "dropout": .1, "balance": "undersample", "target": 5000,
     "scaler": "minmax_iqr"},
    {"name": "nadam_weighted", "optimizer": "nadam", "learning_rate": .0005,
     "batch_size": 64, "dropout": .5, "balance": "class_weight", "target": None,
     "scaler": "robust_iqr"},
    {"name": "adam_no_clip", "optimizer": "adam", "learning_rate": .0003,
     "batch_size": 128, "dropout": .1, "balance": "undersample", "target": None,
     "scaler": "minmax_no_iqr"},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict, np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    data = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_binary_class0": float(precision_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)),
        "recall_binary_class0": float(recall_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)),
        "f1_binary_class0": float(f1_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0)),
        "precision_binary_class1": float(precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)),
        "recall_binary_class1": float(recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)),
        "f1_binary_class1": float(f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)),
        "precision_class0": float(precision_score(y_true, y_pred, labels=[0], average="micro", zero_division=0)),
        "recall_class0": float(recall_score(y_true, y_pred, labels=[0], average="micro", zero_division=0)),
        "f1_class0": float(f1_score(y_true, y_pred, labels=[0], average="micro", zero_division=0)),
        "precision_class1": float(precision_score(y_true, y_pred, labels=[1], average="micro", zero_division=0)),
        "recall_class1": float(recall_score(y_true, y_pred, labels=[1], average="micro", zero_division=0)),
        "f1_class1": float(f1_score(y_true, y_pred, labels=[1], average="micro", zero_division=0)),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        "support_class0": int(np.sum(y_true == 0)), "support_class1": int(np.sum(y_true == 1)),
        "rows": int(len(y_true)),
    }
    return data, cm


def prepare_transform(numeric: pd.DataFrame, fit_ix: np.ndarray, val_ix: np.ndarray,
                      test_ix: np.ndarray, scaler_name: str):
    """Fit imputation, clipping, and scaling on the fit partition only."""
    xfit = numeric.iloc[fit_ix].copy()
    xval = numeric.iloc[val_ix].copy()
    modes = xfit.mode(dropna=True)
    fill = modes.iloc[0] if len(modes) else pd.Series(0., index=xfit.columns)
    fill = fill.reindex(xfit.columns).fillna(0.)
    xfit = xfit.fillna(fill).replace([np.inf, -np.inf], 0.)
    xval = xval.fillna(fill).replace([np.inf, -np.inf], 0.)
    q1 = q3 = None
    if scaler_name != "minmax_no_iqr":
        q1, q3 = xfit.quantile(.25), xfit.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        xfit = xfit.clip(lower=lo, upper=hi, axis="columns")
        xval = xval.clip(lower=lo, upper=hi, axis="columns")
    if scaler_name == "robust_iqr":
        scaler = RobustScaler(quantile_range=(10., 90.))
    elif scaler_name == "minmax_iqr":
        scaler = MinMaxScaler((0., 1.), clip=True)
    else:
        scaler = MinMaxScaler((0., 1.), clip=True)
    xtr = scaler.fit_transform(xfit).astype(np.float32)
    xva = scaler.transform(xval).astype(np.float32)
    state = {"fill_values": fill.to_dict(), "q1": None if q1 is None else q1.to_dict(),
             "q3": None if q3 is None else q3.to_dict(), "scaler_name": scaler_name,
             "scaler": scaler, "feature_names": list(numeric.columns)}
    return xtr, xva, state


def transform_rows(numeric: pd.DataFrame, indices: np.ndarray, state: dict) -> np.ndarray:
    x = numeric.iloc[indices].copy()
    fill = pd.Series(state["fill_values"]).reindex(x.columns).fillna(0.)
    x = x.fillna(fill).replace([np.inf, -np.inf], 0.)
    if state["q1"] is not None:
        q1, q3 = pd.Series(state["q1"]), pd.Series(state["q3"])
        iqr = q3 - q1
        x = x.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr, axis="columns")
    return state["scaler"].transform(x).astype(np.float32)


def resample_fit(x: np.ndarray, y: np.ndarray, ids: np.ndarray,
                 config: dict, seed: int):
    rng = np.random.RandomState(seed)
    class_indices = {c: np.flatnonzero(y == c) for c in (0, 1)}
    counts = [len(class_indices[c]) for c in (0, 1)]
    balance = config["balance"]
    weights = None
    if balance == "class_weight":
        total = float(len(y))
        weights = {c: total / (2. * max(1, counts[c])) for c in (0, 1)}
        selected = np.arange(len(y))
    else:
        if balance == "undersample":
            target = min(counts)
            if config.get("target") is not None:
                target = min(target, int(config["target"]))
        elif balance == "oversample":
            target = int(config["target"] or max(counts))
        else:
            raise ValueError(balance)
        pieces = []
        for c in (0, 1):
            replace = len(class_indices[c]) < target
            pieces.append(rng.choice(class_indices[c], size=target, replace=replace))
        selected = np.concatenate(pieces)
        rng.shuffle(selected)
    return x[selected], y[selected], ids[selected], weights, {
        "method": balance, "requested_target_per_class": config.get("target"),
        "class_counts_before": {str(c): counts[c] for c in (0, 1)},
        "class_counts_after": {str(c): int(np.sum(y[selected] == c)) for c in (0, 1)},
        "class_weight": weights,
    }


def build_trial_model(name: str, n_features: int, config: dict):
    model = build_model(name, 2, n_features, legacy_tf241_rnn_defaults=True)
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = float(config["dropout"])
    opt_class = tf.keras.optimizers.Adam if config["optimizer"] == "adam" else tf.keras.optimizers.Nadam
    model.compile(optimizer=opt_class(learning_rate=float(config["learning_rate"])),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "CSVs" / "CSVs" / "Total_CSVs")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output" / "phase6_l2_tuning")
    ap.add_argument("--baseline-l2-root", type=Path, default=L2_ROOT,
                    help="Layer-2 run tree containing frozen manifests and seed_1 baseline predictions.")
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--models", default=",".join(TUNED_MODELS))
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=41, help="Validation/train resampling seed; frozen test IDs do not depend on this seed.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    data_dir, out = args.data_dir.resolve(), args.output_dir.resolve()
    baseline_l2_root = args.baseline_l2_root.resolve()
    models = [v.strip().lower() for v in args.models.split(",") if v.strip()]
    trials_n = args.trials if args.trials is not None else (2 if args.mode == "quick" else len(TRIALS))
    epochs = args.epochs if args.epochs is not None else (20 if args.mode == "quick" else 80)
    patience = args.patience if args.patience is not None else (4 if args.mode == "quick" else 9)
    chosen_trials = TRIALS[:trials_n]
    if any(m not in TUNED_MODELS for m in models):
        raise ValueError(f"Supported optimization targets: {TUNED_MODELS}")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass

    # Load the raw CSV-derived feature matrix once. These labels are file/source
    # labels, matching the four released exports; no synthetic labels created.
    meta, numeric, features = read_layer(data_dir, 2, "table28")
    all_ids = meta["_row_id"].astype(str).to_numpy()
    id_to_index = {rid: i for i, rid in enumerate(all_ids)}
    y_all = meta["_y"].to_numpy(dtype=np.int8)
    trial_records, fixed_rows, selected_contexts = [], [], {}
    model_seed_ids = {name: args.seed + i * 101 for i, name in enumerate(models)}

    for model_name in models:
        baseline_dir = baseline_l2_root / model_name / "seed_1"
        manifest_path = baseline_dir / "aligned_test_only_manifest.csv.gz"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Frozen baseline split manifest is required to keep the test fixed: {manifest_path}")
        manifest = pd.read_csv(manifest_path, usecols=["l2_row_id", "partition"])
        candidate_ids = manifest["l2_row_id"].astype(str).tolist()
        missing_ids = [rid for rid in candidate_ids if rid not in id_to_index]
        if missing_ids:
            raise ValueError(f"Frozen manifest has rows not present in current CSV, e.g. {missing_ids[:3]}")
        candidate_ix = np.array([id_to_index[rid] for rid in candidate_ids], dtype=np.int64)
        partitions = manifest["partition"].astype(str).to_numpy()
        test_ix = candidate_ix[partitions == "test"]
        trainval_ix = candidate_ix[partitions != "test"]
        split_seed = model_seed_ids[model_name]
        fit_ix, val_ix = train_test_split(trainval_ix, test_size=.2,
                                         random_state=split_seed,
                                         stratify=y_all[trainval_ix])
        if len(set(fit_ix) & set(val_ix)) or len(set(fit_ix) & set(test_ix)) or len(set(val_ix) & set(test_ix)):
            raise AssertionError("Fit, validation, and frozen test partitions overlap")
        fit_set, val_set = set(fit_ix.tolist()), set(val_ix.tolist())
        fixed_rows.extend({"model": model_name, "row_id": str(meta["_row_id"].iloc[ix]),
                           "partition": "fit" if ix in fit_set else "validation" if ix in val_set else "test"}
                          for ix in candidate_ix)
        y_fit_raw, y_val = y_all[fit_ix], y_all[val_ix]
        fit_ids_raw = all_ids[fit_ix]
        model_trial_records = []
        model_seed = split_seed
        best_trial, best_key, best_context = None, None, None
        print(f"[L2/{model_name}] frozen candidates={len(candidate_ix):,}; fit={len(fit_ix):,}; validation={len(val_ix):,}; test={len(test_ix):,}", flush=True)
        for trial_num, config in enumerate(chosen_trials, start=1):
            tf.keras.backend.clear_session()
            random.seed(model_seed + trial_num)
            np.random.seed(model_seed + trial_num)
            tf.random.set_seed(model_seed + trial_num)
            xfit, xval, prep_state = prepare_transform(numeric, fit_ix, val_ix, test_ix, config["scaler"])
            xfit_bal, yfit_bal, fit_ids, class_weights, balance_audit = resample_fit(
                xfit, y_fit_raw, fit_ids_raw, config, model_seed + trial_num)
            if model_name != "fcn":
                xfit_bal = xfit_bal.reshape((-1, 1, len(features)))
                xval_model = xval.reshape((-1, 1, len(features)))
            else:
                xval_model = xval
            trial_dir = out / "trials" / model_name / f"trial_{trial_num:02d}_{config['name']}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            best_path = trial_dir / "best.h5"
            model = build_trial_model(model_name, len(features), config)
            callbacks = [
                tf.keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss",
                                                   save_best_only=True, save_weights_only=False,
                                                   verbose=0),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                 restore_best_weights=True, verbose=0),
                tf.keras.callbacks.CSVLogger(str(trial_dir / "training_log.csv"), append=False),
            ]
            start = time.perf_counter()
            history = model.fit(
                xfit_bal, tf.keras.utils.to_categorical(yfit_bal, 2),
                validation_data=(xval_model, tf.keras.utils.to_categorical(y_val, 2)),
                epochs=epochs, batch_size=int(config["batch_size"]), shuffle=True,
                class_weight=class_weights, callbacks=callbacks, verbose=0)
            seconds = time.perf_counter() - start
            # Explicitly reload the checkpoint with the lowest validation loss.
            model = tf.keras.models.load_model(str(best_path))
            val_prob = model.predict(xval_model, batch_size=4096, verbose=0)
            val_pred = val_prob.argmax(axis=1).astype(np.int8)
            val_metrics, val_cm = metrics_for(y_val, val_pred)
            val_loss = float(np.min(history.history["val_loss"]))
            result = {
                "layer": 2, "model": model_name, "trial": trial_num,
                "config_name": config["name"], **config,
                "train_seed": model_seed + trial_num,
                "epochs_requested": epochs, "epochs_ran": len(history.history["loss"]),
                "best_epoch_by_val_loss": int(np.argmin(history.history["val_loss"])) + 1,
                "best_val_loss": val_loss, "selection_metric": "validation_macro_f1",
                "validation_rows": len(y_val), **{"validation_" + k: v for k, v in val_metrics.items()},
                "validation_cm": json.dumps(val_cm.tolist()), "train_seconds": seconds,
                "balance_audit": json.dumps(balance_audit), "checkpoint": str(best_path),
            }
            model_trial_records.append(result)
            trial_records.append(result)
            write_csv(out / "tables" / "trial_search_validation.csv", trial_records)
            key = (val_metrics["f1_macro"], -val_loss)
            if best_key is None or key > best_key:
                best_key = key
                final_dir = out / "selected" / model_name
                final_dir.mkdir(parents=True, exist_ok=True)
                final_checkpoint = final_dir / "best_validation.h5"
                shutil.copy2(best_path, final_checkpoint)
                best_context = {
                    "model": tf.keras.models.load_model(str(final_checkpoint)),
                    "config": dict(config), "trial": trial_num,
                    "val_metrics": val_metrics, "val_loss": val_loss,
                    "best_epoch": result["best_epoch_by_val_loss"],
                    "train_seconds": seconds,
                    "final_checkpoint": final_checkpoint,
                    "prep_state": prep_state, "xfit_bal": xfit_bal,
                    "yfit_bal": yfit_bal, "fit_ids": fit_ids,
                    "balance_audit": balance_audit,
                    "val_ids": all_ids[val_ix], "y_val": y_val,
                    "xval_model": xval_model,
                }
            print(f"  trial {trial_num}/{len(chosen_trials)} {config['name']}: val_macro_f1={val_metrics['f1_macro']:.5f}; best_val_loss={val_loss:.5f}; epochs={len(history.history['loss'])}", flush=True)
        if best_context is None:
            raise RuntimeError(f"No successful validation trial for {model_name}")
        # Store selected validation/training predictions. The selected checkpoint
        # has best-val-loss weights; test features/labels remain untouched here.
        ctx = best_context
        xfit_model = ctx["xfit_bal"]
        if model_name != "fcn":
            xfit_model = xfit_model.reshape((-1, 1, len(features)))
        fit_pred = ctx["model"].predict(xfit_model, batch_size=4096, verbose=0).argmax(axis=1).astype(np.int8)
        train_metrics, train_cm = metrics_for(ctx["yfit_bal"], fit_pred)
        write_csv(out / "selected" / model_name / "training_predictions.csv",
                  [{"row_id": rid, "y_true": int(y), "y_pred": int(p)}
                   for rid, y, p in zip(ctx["fit_ids"], ctx["yfit_bal"], fit_pred)])
        val_prob = ctx["model"].predict(ctx["xval_model"], batch_size=4096, verbose=0)
        val_pred = val_prob.argmax(axis=1).astype(np.int8)
        write_csv(out / "selected" / model_name / "validation_predictions.csv",
                  [{"row_id": rid, "y_true": int(y), "y_pred": int(p), "p0": float(pr[0]), "p1": float(pr[1])}
                   for rid, y, p, pr in zip(ctx["val_ids"], ctx["y_val"], val_pred, val_prob)])
        prep_state = ctx["prep_state"]
        joblib.dump(prep_state["scaler"], out / "selected" / model_name / "scaler.joblib")
        prep_json = {k: v for k, v in prep_state.items() if k != "scaler"}
        (out / "selected" / model_name / "preprocessing.json").write_text(
            json.dumps(prep_json, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx["training_metrics"] = train_metrics
        ctx["training_cm"] = train_cm.tolist()
        ctx["train_pred"] = fit_pred
        ctx["candidate_rows"] = len(candidate_ix)
        ctx["fit_rows"] = len(fit_ix)
        ctx["validation_rows"] = len(val_ix)
        ctx["test_ix"] = test_ix
        ctx["test_ids"] = all_ids[test_ix]
        selected_contexts[model_name] = ctx
        del model

    # Hyperparameter selection is complete for all four models. Only now use
    # the held-out test features/labels for final prediction and reporting.
    tuned_rows, baseline_rows, comparison_rows = [], [], []
    paper_refs = pd.read_csv(REFERENCE_METRICS)
    for model_name in models:
        ctx = selected_contexts[model_name]
        y_test = y_all[ctx["test_ix"]]
        x_test = transform_rows(numeric, ctx["test_ix"], ctx["prep_state"])
        if model_name != "fcn":
            x_test = x_test.reshape((-1, 1, len(features)))
        start = time.perf_counter()
        probs = ctx["model"].predict(x_test, batch_size=4096, verbose=0)
        inference_seconds = time.perf_counter() - start
        pred = probs.argmax(axis=1).astype(np.int8)
        after, cm_after = metrics_for(y_test, pred)
        test_dir = out / "selected" / model_name
        pred_frame = pd.DataFrame({"row_id": ctx["test_ids"], "y_true": y_test,
                                   "y_pred": pred, "p0": probs[:, 0], "p1": probs[:, 1]})
        pred_frame.to_csv(test_dir / "test_predictions.csv", index=False)
        np.savez_compressed(test_dir / "confusion_matrix.npz", matrix=cm_after,
                            labels=np.array([0, 1]))
        baseline_path = baseline_l2_root / model_name / "seed_1" / "predictions.csv"
        base = pd.read_csv(baseline_path)
        base = base.set_index("row_id").loc[list(ctx["test_ids"])].reset_index()
        if not np.array_equal(base["y_true"].to_numpy(dtype=np.int8), y_test):
            raise ValueError(f"Baseline/test truth mismatch for fixed Layer-2 rows: {model_name}")
        before, cm_before = metrics_for(base["y_true"].to_numpy(dtype=np.int8),
                                        base["y_pred"].to_numpy(dtype=np.int8))
        before["model"] = model_name
        before["prediction_source"] = str(baseline_path)
        after["model"] = model_name
        after["prediction_source"] = str(test_dir / "test_predictions.csv")
        baseline_rows.append({"model": model_name, **before, "cm": json.dumps(cm_before.tolist())})
        tuned_rows.append({"model": model_name, **after, "cm": json.dumps(cm_after.tolist()),
                           "selected_trial": ctx["trial"], "selected_config": json.dumps(ctx["config"]),
                           "best_val_macro_f1": ctx["val_metrics"]["f1_macro"],
                           "best_val_loss": ctx["val_loss"], "best_epoch": ctx["best_epoch"],
                           "epochs_checkpoint_saved": ctx["best_epoch"],
                           "inference_seconds": inference_seconds,
                           "train_seconds": ctx["train_seconds"],
                           "test_ids_sha256": hashlib.sha256("\n".join(ctx["test_ids"]).encode("utf-8")).hexdigest(),
                           "test_ids_unchanged_from_baseline": True,
                           "train_metrics": json.dumps(ctx["training_metrics"]),
                           "train_cm": json.dumps(ctx["training_cm"])})
        for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                       "precision_weighted", "recall_weighted", "f1_weighted",
                       "precision_binary_class0", "recall_binary_class0", "f1_binary_class0",
                       "precision_binary_class1", "recall_binary_class1", "f1_binary_class1"]:
            ref_rows = paper_refs[(paper_refs.layer == 2) &
                                 (paper_refs.model.str.lower().str.replace(" ", "") == model_name) &
                                 (paper_refs.phase == "testing")]
            paper_value = float(ref_rows.iloc[0][metric.replace("_macro", "").replace("_weighted", "").replace("_binary_class0", "").replace("_binary_class1", "")]) if len(ref_rows) and metric in ("precision_macro", "recall_macro", "f1_macro") else None
            comparison_rows.append({"layer": 2, "model": model_name, "metric_definition": metric,
                                    "baseline_fixed_test": before.get(metric), "optimized_fixed_test": after.get(metric),
                                    "delta_optimized_minus_baseline": after.get(metric) - before.get(metric),
                                    "paper_reported_value": paper_value,
                                    "paper_metric_aggregation_and_positive_label_specified": False,
                                    "paper_comparison_status": "Not directly comparable; article omits pos_label/averaging and averages five runs",
                                    "test_rows": after["rows"], "same_test_row_ids_before_after": True})
    write_csv(out / "tables" / "baseline_layer2_seed1_fixed_test.csv", baseline_rows)
    write_csv(out / "tables" / "optimized_layer2_fixed_test.csv", tuned_rows)
    write_csv(out / "tables" / "before_after_paper_comparison.csv", comparison_rows)
    write_csv(out / "tables" / "fixed_test_membership.csv.gz", fixed_rows)

    definition_audit = [{
        "source": "Gonzalez Casanova & Lin (2023), Section 5, lines on metrics and Tables 12-15",
        "precision_text_definition": "correct predictions among predicted positive instances",
        "recall_text_definition": "actual positive instances predicted correctly",
        "f1_text_definition": "balance of precision and recall",
        "class_codes": "Layer 2: benign=0, malicious=1",
        "number_of_runs": "five runs, then average each performance metric",
        "positive_label_specified": False,
        "multiclass_averaging_specified": False,
        "rounding_precision": "three decimals in Tables 12-15",
        "valid_direct_macro_weighted_binary_comparison": "No: averaging and positive label are not stated",
        "project_primary_tuning_metric": "macro F1 on a fixed validation split; both classes weighted equally",
        "project_secondary_metrics": "binary class 0 and class 1, weighted averages, accuracy, per-class metrics",
    }]
    write_csv(out / "tables" / "paper_metric_definition_audit.csv", definition_audit)
    input_hashes = {p.name: hash_file(p) for p in [data_dir / "l2-benign.csv", data_dir / "l2-malicious.csv"]}
    chosen_rows = []
    for model_name, ctx in selected_contexts.items():
        chosen_rows.append({"layer": 2, "model": model_name, "seed": model_seed_ids[model_name],
                            "selected_trial": ctx["trial"], "selected_config": json.dumps(ctx["config"]),
                            "validation_macro_f1": ctx["val_metrics"]["f1_macro"],
                            "validation_binary_class0_f1": ctx["val_metrics"]["f1_binary_class0"],
                            "validation_binary_class1_f1": ctx["val_metrics"]["f1_binary_class1"],
                            "validation_loss": ctx["val_loss"], "best_epoch": ctx["best_epoch"],
                            "test_rows": len(ctx["test_ix"]), "train_resampling": json.dumps(ctx["balance_audit"])})
    write_csv(out / "tables" / "selected_configurations.csv", chosen_rows)
    manifest = {
        "objective": "Validation-only tuning of Layer-2 FCN/LSTM/GRU/deepRNN with frozen baseline test rows",
        "mode": args.mode, "models": models, "trials_per_model": len(chosen_trials),
        "epochs_max": epochs, "early_stopping_patience": patience,
        "data_csv_sha256": input_hashes,
        "baseline_test_manifest_source": str(baseline_l2_root),
        "old_model_checkpoint_loaded_for_tuning": False,
        "baseline_prediction_used_only_after_selection_for_test_comparison": True,
        "test_id_membership_fixed": True, "test_rows_resampled": False,
        "test_labels_used_for_tuning_or_selection": False,
        "selection_rule": "highest validation macro-F1; tie break by lower best validation cross-entropy",
        "best_epoch_weights_restored": True,
        "checkpoint_policy": "ModelCheckpoint(best val_loss, save_best_only) + EarlyStopping(restore_best_weights), explicit load of best checkpoint",
        "preprocessing_fit_on_fit_partition_only": True,
        "class_resampling_or_class_weights_fit_only": True,
        "metrics_recomputed_from_new_predictions": True,
        "paper_metric_averaging_unpublished": True,
        "test_id_hashes": {r["model"]: r["test_ids_sha256"] for r in tuned_rows},
        "selected_models": chosen_rows,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase-6 L2 tuning complete: {len(models)} models x {len(chosen_trials)} trials; output={out}", flush=True)


if __name__ == "__main__":
    main()
