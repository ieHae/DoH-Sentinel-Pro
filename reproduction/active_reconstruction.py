"""Evidence-led active reconstruction experiments for the DT027 cascade.

Two distinct Layer-2 evaluation cohorts are run:
  * FCN: identity-preserving, Layer-1-predicted-DoH rows, with its existing
    Phase-5 test IDs frozen.
  * RNN: a full Layer-2, identity-valid cohort, balanced by random
    undersampling without replacement before a one-time stratified 10% holdout.

The RNN cohort is a count-supported alternative, not a claim about author code.
The test manifest is created and locked before training. Validation alone
selects feature/configuration candidates. Test predictions are produced only
for each model's selected candidate. Output is isolated under
output/active_reconstruction and does not overwrite earlier phases or FINAL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from audit_dataset import STAT28
from models import build_model
from phase6_tune_l2 import metrics_for
from preprocess import read_layer

ROOT = Path(__file__).resolve().parent
OUT_DEFAULT = ROOT / "output" / "active_reconstruction"
PHASE5_L2 = ROOT / "output" / "phase5" / "paper_test_only_tf241"
MODEL_NAMES = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def id_digest(ids) -> str:
    h = hashlib.sha256()
    for value in ids:
        h.update(str(value).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_state(out: Path, state: dict) -> None:
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "EXECUTION_STATE.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def build_cohort(data_dir: Path, out: Path, protocol: str, seed: int,
                 meta: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    all_ids = meta["_row_id"].astype(str).to_numpy()
    id_to_ix = {rid: i for i, rid in enumerate(all_ids)}
    manifest_path = out / "splits" / f"{protocol}_locked_split.csv.gz"
    protocol_dir = out / "protocols" / protocol
    protocol_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        m = pd.read_csv(manifest_path, compression="gzip")
        candidate_ids = m["row_id"].astype(str).tolist()
        missing = [rid for rid in candidate_ids if rid not in id_to_ix]
        if missing:
            raise ValueError(f"Frozen split references missing source rows: {missing[:3]}")
        ix = np.asarray([id_to_ix[rid] for rid in candidate_ids], dtype=np.int64)
        part = m["partition"].astype(str).to_numpy()
        candidate_hash = m["cohort_candidate"].astype(str).to_numpy()
        if len(set(candidate_hash)) != 1:
            raise AssertionError("Split manifest contains multiple cohort identifiers")
        return ix, part, {"manifest": str(manifest_path), "cohort_id": candidate_hash[0],
                          "candidate_rows": len(ix), "test_rows": int(np.sum(part == "test")),
                          "test_ids_sha256": id_digest(m.loc[part == "test", "row_id"].astype(str))}

    if protocol == "fcn_l1_identity_gate":
        source_manifest = PHASE5_L2 / "fcn" / "seed_1" / "aligned_test_only_manifest.csv.gz"
        if not source_manifest.is_file():
            raise FileNotFoundError(source_manifest)
        source = pd.read_csv(source_manifest, compression="gzip")
        candidate_ids = source["l2_row_id"].astype(str).tolist()
        # The source manifest is the row-identity proof and frozen FCN test
        # cohort from the already accepted Phase-5 protocol.
        base_parts = source["partition"].astype(str).to_numpy()
        candidate_ix = np.asarray([id_to_ix[rid] for rid in candidate_ids], dtype=np.int64)
        if not np.array_equal(y[candidate_ix], source["layer2_label"].to_numpy(dtype=np.int8)):
            raise AssertionError("FCN source manifest labels do not match CSV provenance")
        is_test = base_parts == "test"
        non_test = np.flatnonzero(~is_test)
        tr_local, va_local = train_test_split(non_test, test_size=.20, random_state=2026,
                                               stratify=y[candidate_ix[non_test]])
        parts = np.full(len(candidate_ix), "fit", dtype=object)
        parts[va_local] = "validation"
        parts[is_test] = "test"
        ix = candidate_ix
        cohort_id = "fcn_identity_joined_l1_test_source_manifest_seed1"
        extra = {"source_manifest": str(source_manifest),
                 "source_test_manifest_sha256": sha256(source_manifest),
                 "candidate_test_ids_sha256": id_digest(all_ids[ix[parts == "test"]]),
                 "protocol_evidence": "Existing FCN Layer-1 heldout predictions; exact 34-predictor row identities retained; source test IDs reused; fit/validation split only among prior non-test rows."}
    elif protocol == "rnn_l2_full_balanced_10pct":
        minority = np.flatnonzero(y == 0)
        majority = np.flatnonzero(y == 1)
        if len(minority) > len(majority):
            raise AssertionError("Expected benign DoH to be minority in the released Layer-2 CSVs")
        rng = np.random.RandomState(seed)
        keep_majority = rng.choice(majority, size=len(minority), replace=False)
        candidate_ix = np.concatenate([minority, keep_majority])
        rng.shuffle(candidate_ix)
        trainval_ix, test_ix = train_test_split(candidate_ix, test_size=.10, random_state=seed,
                                                stratify=y[candidate_ix])
        fit_ix, val_ix = train_test_split(trainval_ix, test_size=(.10 / .90), random_state=seed + 1,
                                          stratify=y[trainval_ix])
        ix = np.concatenate([fit_ix, val_ix, test_ix])
        parts = np.concatenate([np.repeat("fit", len(fit_ix)),
                                np.repeat("validation", len(val_ix)),
                                np.repeat("test", len(test_ix))])
        cohort_id = "rnn_full_l2_undersample_without_replacement_then_10pct_holdout_seed2026"
        extra = {"source_manifest": "four released CSVs; all source labels retained",
                 "balanced_cohort_class_counts": {str(c): int(np.sum(y[candidate_ix] == c)) for c in (0, 1)},
                 "sampling": "Keep every benign row; sample equal malicious rows without replacement; split stratified 90/10; carve validation only from the 90% development partition.",
                 "protocol_evidence": "Alternative inferred from published RNN Layer-2 N near 10% of 2*19,807 and stated 3,269/class fit resampling. Not author-verified."}
    else:
        raise ValueError(protocol)

    mrows = []
    for local, source_ix in enumerate(ix):
        mrows.append({"cohort_candidate": cohort_id, "row_id": str(all_ids[source_ix]),
                      "source_file": str(meta["_source_file"].iloc[source_ix]),
                      "source_row": int(meta["_source_row"].iloc[source_ix]),
                      "label": int(y[source_ix]), "partition": str(parts[local]),
                      "seed_used_once_for_split": seed})
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mrows).to_csv(manifest_path, index=False, compression="gzip", encoding="utf-8")
    test_ids = [r["row_id"] for r in mrows if r["partition"] == "test"]
    record = {"protocol": protocol, "cohort_id": cohort_id,
              "candidate_rows": len(ix), "class_counts": {str(c): int(np.sum(y[ix] == c)) for c in (0, 1)},
              "partition_rows": {p: int(np.sum(parts == p)) for p in ("fit", "validation", "test")},
              "partition_class_counts": {p: {str(c): int(np.sum(y[ix[parts == p]] == c)) for c in (0, 1)}
                                         for p in ("fit", "validation", "test")},
              "test_ids_sha256": id_digest(test_ids), "test_ids_locked_before_training": True,
              "seed_used_once": seed, **extra}
    (protocol_dir / "locked_protocol.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return ix, parts, {"manifest": str(manifest_path), **record}


def preprocess_fit_val_test(numeric: pd.DataFrame, fit_ix: np.ndarray,
                            val_ix: np.ndarray, test_ix: np.ndarray,
                            feature_names: list[str], method: str):
    xfit = numeric.iloc[fit_ix][feature_names].copy()
    xval = numeric.iloc[val_ix][feature_names].copy()
    xtest = numeric.iloc[test_ix][feature_names].copy()
    modes = xfit.mode(dropna=True)
    fill = modes.iloc[0].reindex(feature_names).fillna(0.) if len(modes) else pd.Series(0., index=feature_names)
    xfit = xfit.replace([np.inf, -np.inf], np.nan).fillna(fill)
    xval = xval.replace([np.inf, -np.inf], np.nan).fillna(fill)
    xtest = xtest.replace([np.inf, -np.inf], np.nan).fillna(fill)
    if method == "paper_minmax_mode":
        scaler = MinMaxScaler(feature_range=(0., 1.), clip=True)
    elif method == "phase6_iqr_minmax":
        q1, q3 = xfit.quantile(.25), xfit.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        xfit = xfit.clip(lower=lo, upper=hi, axis="columns")
        xval = xval.clip(lower=lo, upper=hi, axis="columns")
        xtest = xtest.clip(lower=lo, upper=hi, axis="columns")
        scaler = MinMaxScaler(feature_range=(0., 1.), clip=True)
    else:
        raise ValueError(method)
    return (scaler.fit_transform(xfit).astype(np.float32),
            scaler.transform(xval).astype(np.float32),
            scaler.transform(xtest).astype(np.float32),
            {"fill_values": fill.to_dict(), "feature_names": feature_names,
             "preprocessing": method, "scaler": scaler})


def make_model(name: str, n_features: int, cfg: dict):
    model = build_model(name, 2, n_features, legacy_tf241_rnn_defaults=True)
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = float(cfg["dropout"])
    optimizer_cls = tf.keras.optimizers.Adam if cfg["optimizer"] == "adam" else tf.keras.optimizers.Nadam
    model.compile(optimizer=optimizer_cls(learning_rate=float(cfg["lr"])),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_balance(x: np.ndarray, y: np.ndarray, ids: np.ndarray, cfg: dict, seed: int):
    rng = np.random.RandomState(seed)
    weights = None
    if cfg["balance"] == "class_weight":
        counts = {c: int(np.sum(y == c)) for c in (0, 1)}
        weights = {c: len(y) / (2. * counts[c]) for c in (0, 1)}
        selected = np.arange(len(y))
    else:
        target = int(cfg["target"])
        chosen = []
        for cls in (0, 1):
            members = np.flatnonzero(y == cls)
            replace = len(members) < target
            chosen.append(rng.choice(members, size=target, replace=replace))
        selected = np.concatenate(chosen); rng.shuffle(selected)
    result = {"method": cfg["balance"], "target_per_class": cfg.get("target"),
              "pre_counts": {str(c): int(np.sum(y == c)) for c in (0, 1)},
              "post_counts": {str(c): int(np.sum(y[selected] == c)) for c in (0, 1)},
              "class_weight": weights,
              "sampling_with_replacement": cfg["balance"] != "class_weight" and any(
                  int(np.sum(y == c)) < int(cfg["target"]) for c in (0, 1))}
    return x[selected], y[selected], ids[selected], weights, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "Total_CSVs")
    ap.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    invalid = sorted(set(models) - set(MODEL_NAMES))
    if invalid:
        raise ValueError(f"Unsupported models: {invalid}")

    state_path = out / "EXECUTION_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "project": "DT027-2023-Reproduction", "status": "in_progress",
        "objective": "active evidence-led reconstruction; test rows locked before candidate fitting",
        "completed_trials": [], "test_evaluations": [], "preserved_paths": ["output/final_audit_branch/FINAL"]}
    state["status"] = "in_progress"; state["phase"] = "active_reconstruction"
    state["exact_reproduction_status"] = "not_verified"
    state["device_detection"] = {"tf_version": tf.__version__,
                                  "visible_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
                                  "execution_note": "TF 2.4.1 GPU unavailable if CUDA/cuDNN DLLs cannot load; CPU remains enabled."}
    state["active_task"] = "build_and_run_locked_cohort_candidate_experiments"
    save_state(out, state)

    # CSV provenance checks and cohort manifests are completed before model fitting.
    meta, numeric, features28 = read_layer(args.data_dir.resolve(), 2, "table28")
    y_all = meta["_y"].to_numpy(dtype=np.int8)
    all_ids = meta["_row_id"].astype(str).to_numpy()
    source_hashes = {p.name: sha256(p) for p in [args.data_dir / "l2-benign.csv", args.data_dir / "l2-malicious.csv"]}
    protocols = {}
    protocol_specs = {
        "fcn": "fcn_l1_identity_gate",
        "lstm": "rnn_l2_full_balanced_10pct", "bilstm": "rnn_l2_full_balanced_10pct",
        "gru": "rnn_l2_full_balanced_10pct", "deeprnn": "rnn_l2_full_balanced_10pct"}
    cohorts = {}
    for name in models:
        protocol = protocol_specs[name]
        if protocol not in cohorts:
            cix, cparts, cinfo = build_cohort(args.data_dir, out, protocol, args.seed, meta, y_all)
            cohorts[protocol] = (cix, cparts, cinfo)
        protocols[name] = protocol

    registry_path = out / "trial_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"trials": {}}
    validation_rows = read_rows(out / "tables" / "validation_trials.csv")
    # Two explicitly labeled feature interpretations; table counts support 28,
    # while prose supports a 26-feature variant. Both share identical row IDs.
    feature_sets = {
        "table28": list(STAT28),
        "prose26_drop_packet_mode_and_packet_std": [f for f in STAT28 if f not in
                                                       {"PacketTimeMode", "PacketTimeStandardDeviation"}],
    }
    results_by_model = {m: [] for m in models}
    seed_offsets = {"fcn": 11, "lstm": 23, "bilstm": 37, "gru": 53, "deeprnn": 71}
    for model_name in models:
        protocol = protocols[model_name]
        cohort_ix, parts, cohort_info = cohorts[protocol]
        fit_ix, val_ix, test_ix = (cohort_ix[parts == p] for p in ("fit", "validation", "test"))
        y_fit, y_val, y_test = y_all[fit_ix], y_all[val_ix], y_all[test_ix]
        model_base = out / "trials" / model_name
        configs = [
            {"name": "paper_target_3269_paper_minmax", "optimizer": "adam", "lr": .001,
             "batch_size": {"fcn": 64, "lstm": 10, "bilstm": 80, "gru": 80, "deeprnn": 64}[model_name],
             "dropout": .5, "balance": "oversample" if model_name == "fcn" else "undersample",
             "target": 3269, "preprocessing": "paper_minmax_mode"},
            {"name": "class_weight_paper_minmax", "optimizer": "adam", "lr": .001,
             "batch_size": {"fcn": 64, "lstm": 10, "bilstm": 80, "gru": 80, "deeprnn": 64}[model_name],
             "dropout": .5, "balance": "class_weight", "target": None,
             "preprocessing": "paper_minmax_mode"},
            {"name": "paper_target_3269_iqr_minmax", "optimizer": "adam", "lr": .001,
             "batch_size": {"fcn": 64, "lstm": 10, "bilstm": 80, "gru": 80, "deeprnn": 64}[model_name],
             "dropout": .5, "balance": "oversample" if model_name == "fcn" else "undersample",
             "target": 3269, "preprocessing": "phase6_iqr_minmax"},
            {"name": "class_weight_iqr_minmax", "optimizer": "adam", "lr": .001,
             "batch_size": {"fcn": 64, "lstm": 10, "bilstm": 80, "gru": 80, "deeprnn": 64}[model_name],
             "dropout": .5, "balance": "class_weight", "target": None,
             "preprocessing": "phase6_iqr_minmax"},
        ]
        for feature_name, feature_list in feature_sets.items():
            # Stable feature order and source-column assertion.
            missing_features = [f for f in feature_list if f not in numeric.columns]
            if missing_features:
                raise ValueError(f"Missing feature columns: {missing_features}")
            for ci, cfg in enumerate(configs):
                trial_key = f"{model_name}|{protocol}|{feature_name}|{cfg['name']}"
                trial_id = hashlib.sha1(trial_key.encode("utf-8")).hexdigest()[:12]
                trial_dir = model_base / f"{feature_name}__{cfg['name']}"
                trial_dir.mkdir(parents=True, exist_ok=True)
                val_csv = trial_dir / "validation_predictions.csv"
                checkpoint = trial_dir / "best_val_loss.h5"
                done_record = registry["trials"].get(trial_id)
                if done_record and checkpoint.exists() and val_csv.exists():
                    record = done_record
                    validation_rows.append(record)
                    results_by_model[model_name].append(record)
                    continue
                x_fit, x_val, x_test, prep = preprocess_fit_val_test(
                    numeric, fit_ix, val_ix, test_ix, feature_list, cfg["preprocessing"])
                seed = args.seed + seed_offsets[model_name] + ci + (0 if feature_name == "table28" else 1000)
                random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
                x_bal, y_bal, ids_bal, class_weights, balance_audit = fit_balance(
                    x_fit, y_fit, all_ids[fit_ix], cfg, seed)
                if model_name != "fcn":
                    x_train_model = x_bal.reshape((-1, 1, len(feature_list)))
                    x_val_model = x_val.reshape((-1, 1, len(feature_list)))
                else:
                    x_train_model, x_val_model = x_bal, x_val
                tf.keras.backend.clear_session()
                model = make_model(model_name, len(feature_list), cfg)
                callbacks = [
                    tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss",
                                                       save_best_only=True, save_weights_only=False),
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                     restore_best_weights=True),
                    tf.keras.callbacks.CSVLogger(str(trial_dir / "training_log.csv"), append=False),
                ]
                tic = time.perf_counter()
                history = model.fit(x_train_model, tf.keras.utils.to_categorical(y_bal, 2),
                                    validation_data=(x_val_model, tf.keras.utils.to_categorical(y_val, 2)),
                                    epochs=args.epochs, batch_size=cfg["batch_size"], shuffle=True,
                                    class_weight=class_weights, callbacks=callbacks, verbose=0)
                elapsed = time.perf_counter() - tic
                model = tf.keras.models.load_model(str(checkpoint))
                val_prob = model.predict(x_val_model, batch_size=2048, verbose=0)
                val_pred = val_prob.argmax(axis=1).astype(np.int8)
                met, cm = metrics_for(y_val, val_pred)
                val_loss = float(np.min(history.history["val_loss"]))
                record = {"trial_id": trial_id, "model": model_name, "protocol": protocol,
                          "protocol_status": "inferred_count_supported_alternative" if protocol.startswith("rnn_") else "identity_valid_phase5_holdout_protocol",
                          "feature_set": feature_name, "feature_count": len(feature_list),
                          "config_name": cfg["name"], "optimizer": cfg["optimizer"],
                          "learning_rate": cfg["lr"], "batch_size": cfg["batch_size"],
                          "dropout": cfg["dropout"], "balance": cfg["balance"],
                          "target_per_class": cfg["target"], "preprocessing": cfg["preprocessing"],
                          "seed": seed, "epochs_max": args.epochs,
                          "epochs_ran": len(history.history["loss"]),
                          "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
                          "best_validation_loss": val_loss,
                          "selection_metric": "macro_f1_on_untouched_validation",
                          "validation_rows": int(len(y_val)), **{"val_" + k: v for k, v in met.items()},
                          "validation_confusion_matrix": json.dumps(cm.tolist()),
                          "train_seconds": elapsed, "training_balance_audit": json.dumps(balance_audit),
                          "fit_ids_sha256": id_digest(ids_bal),
                          "validation_ids_sha256": id_digest(all_ids[val_ix]),
                          "test_ids_sha256": cohort_info["test_ids_sha256"],
                          "checkpoint": str(checkpoint), "status": "validation_complete"}
                pd.DataFrame({"row_id": all_ids[val_ix], "y_true": y_val,
                              "y_pred": val_pred}).to_csv(val_csv, index=False, encoding="utf-8-sig")
                prep_meta = {k: v for k, v in prep.items() if k != "scaler"}
                prep_meta["scaler_min_"] = prep["scaler"].min_.tolist()
                prep_meta["scaler_scale_"] = prep["scaler"].scale_.tolist()
                (trial_dir / "preprocessing.json").write_text(json.dumps(prep_meta, indent=2, ensure_ascii=False), encoding="utf-8")
                # Persist exact training sample ids and labels for audit/resume.
                pd.DataFrame({"row_id": ids_bal, "y_true": y_bal}).to_csv(
                    trial_dir / "fit_rows_after_sampling.csv.gz", index=False, compression="gzip")
                registry["trials"][trial_id] = record
                validation_rows = [r for r in validation_rows if r.get("trial_id") != trial_id] + [record]
                results_by_model[model_name].append(record)
                write_rows(out / "tables" / "validation_trials.csv", validation_rows)
                registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
                state["completed_trials"] = sorted(registry["trials"].keys())
                state["active_task"] = f"validated_{model_name}_{feature_name}_{cfg['name']}"
                save_state(out, state)
                print(f"[{model_name}] {feature_name} / {cfg['name']} val_macro_f1={met['precision_macro']:.4f}/{met['recall_macro']:.4f}/{met['f1_macro']:.4f}; epoch={record['best_epoch']}; {elapsed:.1f}s", flush=True)

    # Validation-only choice is made within each model/protocol, then the
    # model is tested once on the already frozen IDs.
    selected_rows = read_rows(out / "tables" / "selected_by_validation.csv")
    test_rows = read_rows(out / "tables" / "locked_test_results.csv")
    test_history_path = out / "tables" / "locked_test_evaluation_history.csv"
    test_history = read_rows(test_history_path)
    for model_name in models:
        protocol = protocols[model_name]
        cohort_ix, parts, cohort_info = cohorts[protocol]
        fit_ix, val_ix, test_ix = (cohort_ix[parts == p] for p in ("fit", "validation", "test"))
        y_test = y_all[test_ix]
        candidates = [r for r in registry["trials"].values()
                      if r["model"] == model_name and r["protocol"] == protocol]
        winner = max(candidates, key=lambda r: (float(r["val_f1_macro"]), -float(r["best_validation_loss"])))
        selected_rows = [r for r in selected_rows if r.get("model") != model_name] + [winner]
        write_rows(out / "tables" / "selected_by_validation.csv", selected_rows)
        existing = next((r for r in test_rows if r.get("model") == model_name), None)
        if existing and existing.get("selected_trial_id") == winner["trial_id"]:
            continue
        if existing:
            test_history = [r for r in test_history if not
                            (r.get("model") == model_name and r.get("selected_trial_id") == existing.get("selected_trial_id"))]
            test_history.append(existing)
            write_rows(test_history_path, test_history)
        model = tf.keras.models.load_model(winner["checkpoint"])
        feature_list = feature_sets[winner["feature_set"]]
        _, _, x_test, prep = preprocess_fit_val_test(
            numeric, fit_ix, val_ix, test_ix, feature_list, winner["preprocessing"])
        x_test_model = x_test if model_name == "fcn" else x_test.reshape((-1, 1, len(feature_list)))
        prob = model.predict(x_test_model, batch_size=2048, verbose=0)
        pred = prob.argmax(axis=1).astype(np.int8)
        met, cm = metrics_for(y_test, pred)
        test_id = all_ids[test_ix]
        selected_dir = out / "selected" / model_name
        selected_dir.mkdir(parents=True, exist_ok=True)
        selected_model_path = selected_dir / "best_validation_model.h5"
        model.save(str(selected_model_path), include_optimizer=False)
        test_prediction_path = selected_dir / f"test_predictions_{winner['trial_id']}.csv"
        pd.DataFrame({"row_id": test_id, "y_true": y_test, "y_pred": pred,
                      "probability_0": prob[:, 0], "probability_1": prob[:, 1]}).to_csv(
                          test_prediction_path, index=False, encoding="utf-8-sig")
        np.savez_compressed(selected_dir / f"confusion_matrix_{winner['trial_id']}.npz", labels=np.array([0, 1]), matrix=cm)
        test_record = {"model": model_name, "protocol": protocol,
                       "selected_trial_id": winner["trial_id"],
                       "selected_feature_set": winner["feature_set"],
                       "selected_config": winner["config_name"],
                       "selection_metric": "validation_macro_f1",
                       "test_rows": int(len(test_ix)), "test_class_counts": json.dumps({str(c): int(np.sum(y_test == c)) for c in (0, 1)}),
                       "test_ids_sha256": id_digest(test_id),
                       "test_confusion_matrix": json.dumps(cm.tolist()),
                       "test_accuracy": met["accuracy"], "test_precision_macro": met["precision_macro"],
                       "test_recall_macro": met["recall_macro"], "test_f1_macro": met["f1_macro"],
                       "test_precision_binary_class0": met["precision_binary_class0"],
                       "test_recall_binary_class0": met["recall_binary_class0"],
                       "test_f1_binary_class0": met["f1_binary_class0"],
                       "test_precision_binary_class1": met["precision_binary_class1"],
                       "test_recall_binary_class1": met["recall_binary_class1"],
                       "test_f1_binary_class1": met["f1_binary_class1"],
                       "test_prediction_csv": str(test_prediction_path),
                       "test_evaluated_after_validation_choice": True,
                       "score_used_to_select_protocol_or_config": False}
        test_rows = [r for r in test_rows if r.get("model") != model_name] + [test_record]
        write_rows(out / "tables" / "locked_test_results.csv", test_rows)
        test_history = [r for r in test_history if not
                        (r.get("model") == model_name and r.get("selected_trial_id") == winner["trial_id"])] + [test_record]
        write_rows(test_history_path, test_history)
        state["test_evaluations"] = sorted(set(state.get("test_evaluations", []) + [model_name]))
        state["active_task"] = f"test_evaluated_{model_name}_after_validation_selection"
        save_state(out, state)
        print(f"[{model_name}] LOCKED TEST n={len(test_ix)} macro P/R/F1={met['precision_macro']:.5f}/{met['recall_macro']:.5f}/{met['f1_macro']:.5f}; CM={cm.tolist()}", flush=True)

    state["active_task"] = None
    state["status"] = "completed_active_reconstruction_trials"
    state["source_csv_sha256"] = source_hashes
    state["all_models_tested"] = models
    state["test_ids_locked_before_training"] = True
    state["model_test_metrics_are_descriptive_not_selection_targets"] = True
    save_state(out, state)
    print(f"Active reconstruction runs complete. Outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
