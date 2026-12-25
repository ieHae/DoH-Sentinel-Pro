"""Validation-only longer refit of active-reconstruction winners.

Reuses frozen cohort manifests, validation partitions, and winning model
configurations. Refit candidates run up to 100 epochs with best-val-loss
checkpointing. The old or refitted model is selected strictly by validation
macro-F1 (tie: lower validation loss). Only that selected model is evaluated
on the locked test IDs; prior test evaluations are retained in history.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

from audit_dataset import STAT28
from active_reconstruction import (fit_balance, id_digest, make_model, metrics_for,
                                   preprocess_fit_val_test, read_rows, save_state,
                                   write_rows)
from preprocess import read_layer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "active_reconstruction"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "Total_CSVs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    out = OUT
    meta, numeric, _ = read_layer(args.data_dir.resolve(), 2, "table28")
    all_ids = meta["_row_id"].astype(str).to_numpy()
    id_to_ix = {rid: i for i, rid in enumerate(all_ids)}
    y_all = meta["_y"].to_numpy(dtype=np.int8)
    selection = read_rows(out / "tables" / "selected_by_validation.csv")
    registry = json.loads((out / "trial_registry.json").read_text(encoding="utf-8"))
    test_rows = read_rows(out / "tables" / "locked_test_results.csv")
    history_path = out / "tables" / "locked_test_evaluation_history.csv"
    test_history = read_rows(history_path)
    refit_rows = []
    state_path = out / "EXECUTION_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["active_task"] = "refit_validation_selected_configs_to_100_epoch_cap"
    state["status"] = "in_progress"
    save_state(out, state)

    for old in selection:
        name, protocol = old["model"], old["protocol"]
        manifest_path = out / "splits" / f"{protocol}_locked_split.csv.gz"
        manifest = pd.read_csv(manifest_path, compression="gzip")
        ix = np.asarray([id_to_ix[r] for r in manifest["row_id"].astype(str)], dtype=np.int64)
        parts = manifest["partition"].astype(str).to_numpy()
        fit_ix, val_ix, test_ix = (ix[parts == p] for p in ("fit", "validation", "test"))
        feature_names = list(STAT28)
        if old["feature_set"] != "table28":
            feature_names = [f for f in STAT28 if f not in {"PacketTimeMode", "PacketTimeStandardDeviation"}]
        cfg = {"optimizer": old["optimizer"], "lr": float(old["learning_rate"]),
               "batch_size": int(old["batch_size"]), "dropout": float(old["dropout"]),
               "balance": old["balance"],
               "target": None if old["target_per_class"] in (None, "", "None") else int(float(old["target_per_class"]))}
        xfit, xval, xtest, prep = preprocess_fit_val_test(
            numeric, fit_ix, val_ix, test_ix, feature_names, old["preprocessing"])
        seed = int(old["seed"])
        xbal, ybal, idsbal, weights, bal_audit = fit_balance(
            xfit, y_all[fit_ix], all_ids[fit_ix], cfg, seed)
        if name != "fcn":
            xbal = xbal.reshape((-1, 1, len(feature_names)))
            xval_model = xval.reshape((-1, 1, len(feature_names)))
        else:
            xval_model = xval
        trial_key = f"{name}|{protocol}|{old['feature_set']}|{old['config_name']}|refit{args.epochs}"
        refit_id = hashlib.sha1(trial_key.encode("utf-8")).hexdigest()[:12]
        refit_dir = out / "refits" / name / refit_id
        refit_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = refit_dir / "best_val_loss.h5"
        val_pred_path = refit_dir / "validation_predictions.csv"
        if (refit_dir / "refit_record.json").exists() and checkpoint.exists() and val_pred_path.exists():
            refit = json.loads((refit_dir / "refit_record.json").read_text(encoding="utf-8"))
        else:
            random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
            tf.keras.backend.clear_session()
            model = make_model(name, len(feature_names), cfg)
            callbacks = [
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                 restore_best_weights=True),
                tf.keras.callbacks.CSVLogger(str(refit_dir / "training_log.csv"), append=False),
            ]
            tic = time.perf_counter()
            fit = model.fit(xbal, tf.keras.utils.to_categorical(ybal, 2),
                            validation_data=(xval_model, tf.keras.utils.to_categorical(y_all[val_ix], 2)),
                            epochs=args.epochs, batch_size=cfg["batch_size"], shuffle=True,
                            class_weight=weights, callbacks=callbacks, verbose=0)
            seconds = time.perf_counter() - tic
            model = tf.keras.models.load_model(str(checkpoint))
            vp = model.predict(xval_model, batch_size=2048, verbose=0).argmax(axis=1).astype(np.int8)
            vm, vcm = metrics_for(y_all[val_ix], vp)
            pd.DataFrame({"row_id": all_ids[val_ix], "y_true": y_all[val_ix], "y_pred": vp}).to_csv(
                val_pred_path, index=False, encoding="utf-8-sig")
            refit = {"trial_id": refit_id, "model": name, "protocol": protocol,
                     "protocol_status": old["protocol_status"], "feature_set": old["feature_set"],
                     "feature_count": len(feature_names), "config_name": old["config_name"] + f"_refit{args.epochs}",
                     "optimizer": cfg["optimizer"], "learning_rate": cfg["lr"],
                     "batch_size": cfg["batch_size"], "dropout": cfg["dropout"],
                     "balance": cfg["balance"], "target_per_class": cfg["target"],
                     "preprocessing": old["preprocessing"], "seed": seed,
                     "epochs_max": args.epochs, "epochs_ran": len(fit.history["loss"]),
                     "best_epoch": int(np.argmin(fit.history["val_loss"])) + 1,
                     "best_validation_loss": float(np.min(fit.history["val_loss"])),
                     "selection_metric": "macro_f1_on_untouched_validation",
                     "validation_rows": len(val_ix), **{"val_" + k: v for k, v in vm.items()},
                     "validation_confusion_matrix": json.dumps(vcm.tolist()),
                     "train_seconds": seconds, "training_balance_audit": json.dumps(bal_audit),
                     "fit_ids_sha256": id_digest(idsbal), "validation_ids_sha256": id_digest(all_ids[val_ix]),
                     "test_ids_sha256": old["test_ids_sha256"], "checkpoint": str(checkpoint),
                     "status": "validation_complete_refit"}
            (refit_dir / "refit_record.json").write_text(json.dumps(refit, indent=2, ensure_ascii=False), encoding="utf-8")
        # Selection uses only validation macro-F1 and validation loss.
        chosen = max([old, refit], key=lambda r: (float(r["val_f1_macro"]), -float(r["best_validation_loss"])))
        selected = dict(chosen)
        selected["previous_selected_trial_id"] = old["trial_id"]
        selected["refit_candidate_id"] = refit_id
        selected["chosen_after_longer_validation_refit"] = chosen["trial_id"] == refit_id
        selection = [r for r in selection if r["model"] != name] + [selected]
        write_rows(out / "tables" / "selected_by_validation.csv", selection)
        refit_rows = [r for r in refit_rows if r.get("model") != name] + [refit]
        write_rows(out / "tables" / "refit_validation_results.csv", refit_rows)

        # Test is opened only after validation has selected old-vs-refit.
        model = tf.keras.models.load_model(chosen["checkpoint"])
        xt = xtest if name == "fcn" else xtest.reshape((-1, 1, len(feature_names)))
        probs = model.predict(xt, batch_size=2048, verbose=0)
        pred = probs.argmax(axis=1).astype(np.int8)
        tm, tcm = metrics_for(y_all[test_ix], pred)
        previous = next((r for r in test_rows if r.get("model") == name), None)
        if previous and previous.get("selected_trial_id") != chosen["trial_id"]:
            test_history = [r for r in test_history if not (r.get("model") == name and r.get("selected_trial_id") == previous.get("selected_trial_id"))]
            test_history.append(previous)
            write_rows(history_path, test_history)
        selected_dir = out / "selected" / name
        selected_dir.mkdir(parents=True, exist_ok=True)
        test_pred_file = selected_dir / f"test_predictions_{chosen['trial_id']}.csv"
        pd.DataFrame({"row_id": all_ids[test_ix], "y_true": y_all[test_ix], "y_pred": pred,
                      "probability_0": probs[:, 0], "probability_1": probs[:, 1]}).to_csv(
                          test_pred_file, index=False, encoding="utf-8-sig")
        model.save(str(selected_dir / "best_validation_model.h5"), include_optimizer=False)
        import joblib
        joblib.dump(prep["scaler"], selected_dir / "scaler.joblib")
        (selected_dir / "preprocessing.json").write_text(json.dumps({
            "features": feature_names, "fill_values": prep["fill_values"],
            "preprocessing": chosen["preprocessing"], "selected_trial_id": chosen["trial_id"]},
            indent=2, ensure_ascii=False), encoding="utf-8")
        test_record = {"model": name, "protocol": protocol, "selected_trial_id": chosen["trial_id"],
                       "selected_feature_set": chosen["feature_set"], "selected_config": chosen["config_name"],
                       "selection_metric": "validation_macro_f1", "test_rows": len(test_ix),
                       "test_class_counts": json.dumps({str(c): int(np.sum(y_all[test_ix] == c)) for c in (0, 1)}),
                       "test_ids_sha256": id_digest(all_ids[test_ix]),
                       "test_confusion_matrix": json.dumps(tcm.tolist()), "test_accuracy": tm["accuracy"],
                       "test_precision_macro": tm["precision_macro"], "test_recall_macro": tm["recall_macro"],
                       "test_f1_macro": tm["f1_macro"],
                       "test_precision_binary_class0": tm["precision_binary_class0"],
                       "test_recall_binary_class0": tm["recall_binary_class0"],
                       "test_f1_binary_class0": tm["f1_binary_class0"],
                       "test_precision_binary_class1": tm["precision_binary_class1"],
                       "test_recall_binary_class1": tm["recall_binary_class1"],
                       "test_f1_binary_class1": tm["f1_binary_class1"],
                       "test_prediction_csv": str(test_pred_file),
                       "test_evaluated_after_validation_choice": True,
                       "score_used_to_select_protocol_or_config": False}
        test_rows = [r for r in test_rows if r.get("model") != name] + [test_record]
        write_rows(out / "tables" / "locked_test_results.csv", test_rows)
        test_history = [r for r in test_history if not (r.get("model") == name and r.get("selected_trial_id") == chosen["trial_id"])] + [test_record]
        write_rows(history_path, test_history)
        print(f"[{name}] selected={chosen['trial_id']} refit={chosen['trial_id']==refit_id} valF1={chosen['val_f1_macro']} testF1={tm['f1_macro']} epochs={chosen['epochs_ran']}", flush=True)
    state["active_task"] = None
    state["refit_epoch_cap"] = args.epochs
    state["status"] = "completed_active_reconstruction_refit"
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    save_state(out, state)


if __name__ == "__main__":
    main()
