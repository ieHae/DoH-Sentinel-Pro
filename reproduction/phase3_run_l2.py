"""Run an independent Layer-2 holdout after predicted-DoH alignment.

This named protocol keeps only L1 rows that are actually present in the L2
exports. Non-DoH false positives remain explicitly unmatched; no L2 label is
assigned to them. L2 is then split afresh 80/20, independent of the L1 holdout.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from models import build_model
from preprocess import read_layer
from run_cascade import prep_layer1, seed_everything


def _versions() -> dict:
    import sklearn
    return {"python": __import__("sys").version.split()[0],
            "tensorflow": tf.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")]}


def _write_cm(pred: pd.DataFrame, path: Path) -> None:
    cm = confusion_matrix(pred.y_true, pred.y_pred, labels=[0, 1])
    pd.DataFrame(cm, index=["actual_benign", "actual_malicious"],
                 columns=["predicted_benign", "predicted_malicious"]).to_csv(path)


def _evaluate_partition(model: tf.keras.Model, x: np.ndarray, y: np.ndarray,
                        batch_size: int, prefix: str) -> dict:
    p = model.predict(x, batch_size=batch_size, verbose=0)
    pred = p.argmax(axis=1).astype(np.int8)
    return {
        f"{prefix}_rows": int(len(y)),
        f"{prefix}_class_counts": {str(int(c)): int((y == c).sum()) for c in (0, 1)},
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        f"{prefix}_recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        f"{prefix}_f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        f"{prefix}_precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}_recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}_f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}_classification_report": classification_report(
            y, pred, labels=[0, 1], output_dict=True, zero_division=0),
        f"{prefix}_confusion_matrix_labels_0_1": confusion_matrix(
            y, pred, labels=[0, 1]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--layer1-runs", type=Path, default=Path("output/runs_full"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/phase3/paper_resplit_80_20"))
    ap.add_argument("--feature-set", choices=["table28", "prose26", "prose26_response_std"], default="table28")
    ap.add_argument("--models", default="fcn,lstm,bilstm,gru,deeprnn")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--test-size", type=float, default=.20)
    ap.add_argument("--validation-split", type=float, default=.20)
    ap.add_argument("--train-target-per-class", type=int, default=3269,
                    help="Published L2 count; applied only to training after independent split. Use 0 to retain all of the minority class.")
    ap.add_argument("--no-legacy-tf241-rnn-defaults", action="store_true",
                    help="Use installed TensorFlow defaults instead of TF 2.4.1 emulation for RNNs.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    legacy = not args.no_legacy_tf241_rnn_defaults
    all_results: list[dict] = []
    data_dir = args.data_dir

    for model_name in model_names:
        for seed in seeds:
            outdir = args.output_dir / model_name / f"seed_{seed}"
            metric_path = outdir / "metrics.json"
            if metric_path.exists() and not args.overwrite:
                all_results.append(json.loads(metric_path.read_text(encoding="utf-8")))
                continue
            tf.keras.backend.clear_session()
            gc.collect()
            seed_everything(seed)
            outdir.mkdir(parents=True, exist_ok=True)

            # Reproduce the existing Layer-1 split-specific transform, but use
            # predictions for every L1 record and create a fresh independent L2
            # split after record alignment.
            l1_meta, l1_num, l1_x, features, l1_train_ids, l1_test_ids = prep_layer1(
                data_dir, seed, args.feature_set)
            ckpt = args.layer1_runs / "layer1" / model_name / f"seed_{seed}" / "best.keras"
            if not ckpt.exists():
                raise FileNotFoundError(f"Complete L1 checkpoint is required: {ckpt}")
            l1_model = tf.keras.models.load_model(ckpt)
            is_rnn = model_name != "fcn"
            x_l1 = l1_x.reshape((-1, 1, len(features))) if is_rnn else l1_x
            p_l1 = l1_model.predict(x_l1, batch_size=args.batch_size, verbose=0)
            yhat_l1 = p_l1.argmax(axis=1).astype(np.int8)
            del p_l1, x_l1, l1_model

            # Build a strict exact-row-key mapping from the real L1 DoH file to
            # the L2 exports. Preserve each source row ID throughout.
            l1d_mask = l1_meta._source_file.eq("l1-doh.csv").to_numpy()
            l1d_meta = l1_meta.loc[l1d_mask].reset_index(drop=True)
            l1d_pred = yhat_l1[l1d_mask]
            raw_cols = [c for c in pd.read_csv(data_dir / "l1-doh.csv", nrows=0).columns if c != "Label"]
            l1d_raw = pd.read_csv(data_dir / "l1-doh.csv", low_memory=False)[raw_cols]
            l2_raw = pd.concat([
                pd.read_csv(data_dir / "l2-benign.csv", low_memory=False),
                pd.read_csv(data_dir / "l2-malicious.csv", low_memory=False)
            ], ignore_index=True)[raw_cols]
            h1 = pd.util.hash_pandas_object(l1d_raw, index=False).to_numpy(np.uint64)
            h2 = pd.util.hash_pandas_object(l2_raw, index=False).to_numpy(np.uint64)
            if len(set(map(int, h1))) != len(h1) or len(set(map(int, h2))) != len(h2):
                raise ValueError("Full-row exact join requires unique raw predictor fingerprints")
            q: dict[int, deque] = defaultdict(deque)
            for rid, pred, hv in zip(l1d_meta._row_id, l1d_pred, h1):
                q[int(hv)].append((rid, int(pred)))
            joined_ids: list[str] = []
            joined_pred: list[int] = []
            for hv in h2:
                if not q[int(hv)]:
                    raise ValueError(f"No exact Layer-1 DoH match for L2 fingerprint {int(hv)}")
                rid, pred = q[int(hv)].popleft()
                joined_ids.append(rid)
                joined_pred.append(pred)
            leftovers = sum(map(len, q.values()))
            if leftovers:
                raise ValueError(f"{leftovers} L1 DoH rows did not align with L2")
            accepted = np.asarray(joined_pred, dtype=np.int8) == 0

            l2_meta, l2_num, l2_features = read_layer(data_dir, 2, args.feature_set)
            if l2_features != features:
                raise ValueError("Feature order differs across aligned layers")
            y2 = l2_meta._y.to_numpy(dtype=np.int8)
            candidate_ids = np.asarray(joined_ids, dtype=object)[accepted]
            candidate_meta = l2_meta.loc[accepted].reset_index(drop=True)
            candidate_num = l2_num.loc[accepted].reset_index(drop=True)
            candidate_y = y2[accepted]
            candidate_fingerprints = h2[accepted]
            if len(candidate_y) == 0:
                raise ValueError("No valid, exactly aligned DoH records passed the Layer-1 gate")

            # The L2 split is deliberately new: no Layer-1 holdout rows are
            # inherited as the L2 test. Report cross-level overlap explicitly.
            pos = np.arange(len(candidate_y))
            tr_ix, te_ix = train_test_split(pos, test_size=args.test_size,
                                           random_state=seed, stratify=candidate_y)
            xtr = candidate_num.iloc[tr_ix].copy()
            xte = candidate_num.iloc[te_ix].copy()
            ytr, yte = candidate_y[tr_ix], candidate_y[te_ix]
            ids_tr, ids_te = candidate_ids[tr_ix], candidate_ids[te_ix]
            modes = xtr.mode(dropna=True).iloc[0].fillna(0.)
            xtr, xte = xtr.fillna(modes), xte.fillna(modes)
            q1, q3 = xtr.quantile(.25), xtr.quantile(.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            xtr = xtr.clip(lower=lo, upper=hi, axis="columns")
            xte = xte.clip(lower=lo, upper=hi, axis="columns")
            counts_before = {str(int(c)): int((ytr == c).sum()) for c in (0, 1)}
            target = min(counts_before.values()) if args.train_target_per_class == 0 else args.train_target_per_class
            if target > min(counts_before.values()):
                raise ValueError(f"Training minority support {min(counts_before.values())} is below target {target}")
            rng = np.random.default_rng(seed)
            picks = np.concatenate([rng.choice(np.flatnonzero(ytr == c), target, replace=False) for c in (0, 1)])
            rng.shuffle(picks)
            xtr, ytr = xtr.iloc[picks], ytr[picks]
            ids_tr_balanced = ids_tr[picks]
            split_state = np.full(len(candidate_y), "excluded", dtype=object)
            split_state[tr_ix] = "train_before_undersampling"
            split_state[te_ix] = "test"
            train_retained = np.zeros(len(candidate_y), dtype=bool)
            balanced_train_ix = tr_ix[picks]
            train_retained[balanced_train_ix] = True
            model_fit_partition = np.full(len(candidate_y), "not_used", dtype=object)
            fit_cut = int(len(picks) * (1.0 - args.validation_split))
            model_fit_partition[balanced_train_ix[:fit_cut]] = "fit"
            model_fit_partition[balanced_train_ix[fit_cut:]] = "validation"
            alignment_manifest = pd.DataFrame({
                "l1_source_row_id": candidate_ids,
                "l2_source_row_id": candidate_meta._row_id.to_numpy(),
                "fingerprint_34_predictors_uint64": candidate_fingerprints.astype(np.uint64),
                "layer1_prediction": 0,
                "layer2_true_label": candidate_y,
                "layer2_partition": split_state,
                "retained_for_balanced_training": train_retained,
                "keras_fit_validation_partition": model_fit_partition,
            })
            alignment_manifest.to_csv(outdir / "aligned_id_fingerprint_manifest.csv.gz",
                                      index=False, compression="gzip")
            scaler = MinMaxScaler((0, 1), clip=True).fit(xtr)
            x_train = scaler.transform(xtr).astype(np.float32)
            x_test = scaler.transform(xte).astype(np.float32)
            if is_rnn:
                x_train = x_train.reshape((-1, 1, len(features)))
                x_test = x_test.reshape((-1, 1, len(features)))
            seed_everything(seed + 200_000)
            model = build_model(model_name, 2, len(features),
                                legacy_tf241_rnn_defaults=(legacy and is_rnn))
            with (outdir / "model_summary.txt").open("w", encoding="utf-8") as f:
                model.summary(print_fn=lambda line: f.write(line + "\n"))
            yhot = tf.keras.utils.to_categorical(ytr, 2)
            started = time.perf_counter()
            hist = model.fit(
                x_train, yhot, validation_split=args.validation_split,
                epochs=args.epochs, batch_size=args.batch_size, shuffle=True,
                verbose=2,
                callbacks=[
                    tf.keras.callbacks.ModelCheckpoint(str(outdir / "best.keras"),
                        monitor="val_loss", save_best_only=True),
                    tf.keras.callbacks.BackupAndRestore(str(outdir / "backup")),
                    tf.keras.callbacks.CSVLogger(str(outdir / "epoch_log.csv"), append=True),
                ])
            training_seconds = time.perf_counter() - started
            model = tf.keras.models.load_model(outdir / "best.keras")
            started = time.perf_counter()
            p = model.predict(x_test, batch_size=args.batch_size, verbose=0)
            inference_seconds = time.perf_counter() - started
            pred = p.argmax(axis=1).astype(np.int8)
            cm = confusion_matrix(yte, pred, labels=[0, 1])
            rep = classification_report(yte, pred, labels=[0, 1], output_dict=True, zero_division=0)
            fit_metrics = _evaluate_partition(model, x_train[:fit_cut], ytr[:fit_cut],
                                              args.batch_size, "fit")
            val_metrics = _evaluate_partition(model, x_train[fit_cut:], ytr[fit_cut:],
                                              args.batch_size, "validation")
            pred_df = pd.DataFrame({"row_id": ids_te, "y_true": yte, "y_pred": pred,
                                    "p_benign": p[:, 0], "p_malicious": p[:, 1]})
            pred_df.to_csv(outdir / "predictions.csv", index=False)
            _write_cm(pred_df, outdir / "confusion_matrix.csv")

            l1_test_idset = set(l1_test_ids)
            l1_train_idset = set(l1_train_ids)
            test_ids_set = set(ids_te)
            train_ids_set = set(ids_tr_balanced)
            l2_test_class_counts = {str(int(c)): int((yte == c).sum()) for c in (0, 1)}
            l2_bal_train_counts = {str(int(c)): int((ytr == c).sum()) for c in (0, 1)}
            selected_non_doh_fp = int(np.sum((~l1d_mask) & (yhat_l1 == 0)))
            selected_true_doh_tp = int(np.sum(l1d_pred == 0))
            if selected_non_doh_fp:
                l1n_mask = l1_meta._source_file.eq("l1-nondoh.csv").to_numpy()
                l1n_meta = l1_meta.loc[l1n_mask].reset_index(drop=True)
                l1n_pred = yhat_l1[l1n_mask]
                fp_local = np.flatnonzero(l1n_pred == 0)
                l1n_raw = pd.read_csv(data_dir / "l1-nondoh.csv", low_memory=False)[raw_cols]
                fp_hash = pd.util.hash_pandas_object(l1n_raw.iloc[fp_local], index=False).to_numpy(np.uint64)
                pd.DataFrame({
                    "l1_source_row_id": l1n_meta.iloc[fp_local]._row_id.to_numpy(),
                    "fingerprint_34_predictors_uint64": fp_hash.astype(np.uint64),
                    "layer1_prediction": 0,
                    "layer2_match": False,
                    "layer2_label": pd.NA,
                    "handling": "excluded: no exact matching record/label exists in L2 exports",
                }).to_csv(outdir / "unmatched_false_positive_manifest.csv.gz",
                         index=False, compression="gzip")
            result = {
                "protocol": "paper_resplit_80_20",
                "protocol_definition": "Layer-1 checkpoint predicts all records; retain predicted DoH=0 only where the exact 34-predictor record exists in L2; unmatched Non-DoH false positives are excluded and reported; exact-aligned Layer-2 candidates are independently stratified 80/20 split; train only is undersampled to the published 3269/class target; validation_split is from balanced train.",
                "layer2_model": model_name, "seed": seed, "feature_set": args.feature_set,
                "layer1_checkpoint": str(ckpt), "layer1_split_train_rows": len(l1_train_ids),
                "layer1_split_test_rows": len(l1_test_ids),
                "layer1_test_ids_in_l2_train_after_independent_split": len(train_ids_set & l1_test_idset),
                "layer1_test_ids_in_l2_test_after_independent_split": len(test_ids_set & l1_test_idset),
                "layer1_train_ids_in_l2_train_after_independent_split": len(train_ids_set & l1_train_idset),
                "layer1_train_ids_in_l2_test_after_independent_split": len(test_ids_set & l1_train_idset),
                "l1_full_rows_predicted": int(len(l1_meta)),
                "l1_true_doh_rows_predicted_as_doh_and_exactly_aligned": selected_true_doh_tp,
                "l1_non_doh_false_positives_without_l2_labels_excluded": selected_non_doh_fp,
                "alignment_manifest_file": "aligned_id_fingerprint_manifest.csv.gz",
                "unmatched_false_positive_manifest_file": "unmatched_false_positive_manifest.csv.gz" if selected_non_doh_fp else None,
                "l2_rows_before_prediction_gate": int(len(l2_meta)),
                "l2_rows_after_exact_prediction_gate": int(len(candidate_y)),
                "layer2_gate_candidate_class_counts": {str(int(c)): int((candidate_y == c).sum()) for c in (0, 1)},
                "layer2_gate_candidate_benign_fraction": float(np.mean(candidate_y == 0)),
                "exact_alignment_key": "hash of all 34 raw predictors before preprocessing",
                "alignment_ambiguous_rows": 0,
                "layer2_train_rows_original_split": int(len(tr_ix)),
                "layer2_test_rows": int(len(te_ix)),
                "layer2_train_class_counts_before_balance": counts_before,
                "layer2_train_target_per_class": int(target),
                "layer2_train_rows_after_balance_before_validation": int(len(ytr)),
                "layer2_train_class_counts_after_balance": l2_bal_train_counts,
                "layer2_validation_split": args.validation_split,
                "layer2_fit_rows": int(fit_cut),
                "layer2_validation_rows": int(len(ytr) - fit_cut),
                "layer2_fit_class_counts": {str(int(c)): int((ytr[:fit_cut] == c).sum()) for c in (0, 1)},
                "layer2_validation_class_counts": {str(int(c)): int((ytr[fit_cut:] == c).sum()) for c in (0, 1)},
                "layer2_test_class_counts": l2_test_class_counts,
                "epochs_requested": args.epochs, "epochs_completed": len(hist.history["loss"]),
                "batch_size": args.batch_size, "validation_split": args.validation_split,
                "parameters": int(model.count_params()), "legacy_tf241_rnn_defaults_emulated": bool(legacy and is_rnn),
                "train_seconds": training_seconds, "inference_seconds": inference_seconds,
                "accuracy": accuracy_score(yte, pred),
                "precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
                "f1_macro": f1_score(yte, pred, average="macro", zero_division=0),
                "precision_weighted": precision_score(yte, pred, average="weighted", zero_division=0),
                "recall_weighted": recall_score(yte, pred, average="weighted", zero_division=0),
                "f1_weighted": f1_score(yte, pred, average="weighted", zero_division=0),
                "classification_report": rep, "confusion_matrix_labels_0_1": cm.tolist(),
                "best_validation_loss": float(min(hist.history["val_loss"])),
                "best_epoch_1based": int(np.argmin(hist.history["val_loss"]) + 1),
                **fit_metrics, **val_metrics,
                **_versions(),
            }
            (outdir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            (outdir / "alignment_audit.json").write_text(json.dumps({
                "protocol": result["protocol"], "exact_alignment_key": result["exact_alignment_key"],
                "l1_true_doh_rows_predicted_as_doh_and_matched": selected_true_doh_tp,
                "l1_non_doh_false_positives_without_l2_labels_excluded": selected_non_doh_fp,
                "l2_rows_after_gate": len(candidate_y), "ambiguous_rows": 0,
                "l2_train_ids_from_l1_test_partition": len(train_ids_set & l1_test_idset),
                "l2_test_ids_from_l1_test_partition": len(test_ids_set & l1_test_idset),
                "l2_train_ids_from_l1_train_partition": len(train_ids_set & l1_train_idset),
                "l2_test_ids_from_l1_train_partition": len(test_ids_set & l1_train_idset),
                "label_policy": "No labels are created for records without an exact L2 match.",
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            all_results.append(result)
            flat = [{k: v for k, v in x.items() if not isinstance(v, (dict, list))} for x in all_results]
            pd.DataFrame(flat).to_csv(args.output_dir / "metrics.csv", index=False)
            print(f"{model_name} seed={seed}: exact L2 rows={len(candidate_y):,}; test={len(yte):,}; macro-F1={result['f1_macro']:.4f}", flush=True)
            del model, p, pred_df, candidate_num, l2_num, l2_raw, l1d_raw
            gc.collect()


if __name__ == "__main__":
    main()
