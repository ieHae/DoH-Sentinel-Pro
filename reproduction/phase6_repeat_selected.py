"""Five-seed Phase-6 confirmation runs using validation-selected L2 configs.

Hyperparameters are selected only on validation (existing full Phase-6 search
for four architectures; a dedicated validation search is run for BiLSTM).
Each of five predeclared initialization/resampling seeds is trained on the same
frozen fit/validation/test membership for its architecture. The test is never
used to select configs, epochs, seeds, or checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from phase6_tune_l2 import (TRIALS, build_trial_model, metrics_for,
                            prepare_transform, resample_fit, transform_rows)
from preprocess import read_layer

ROOT = Path(__file__).resolve().parent
MODELS = ("fcn", "lstm", "bilstm", "gru", "deeprnn")
DISPLAY_SEEDS = (1, 2, 3, 4, 5)
BASE_L2 = ROOT / "output" / "phase5" / "paper_test_only_tf241"
DATA = ROOT.parent / "CSVs" / "CSVs" / "Total_CSVs"
PHASE6_MANIFESTS = {
    "fcn": ROOT / "output" / "phase6_l2_tuning" / "run_manifest.json",
    "lstm": ROOT / "output" / "phase6_l2_tuning" / "run_manifest.json",
    "gru": ROOT / "output" / "phase6_l2_tuning" / "run_manifest.json",
    "deeprnn": ROOT / "output" / "phase6_l2_tuning" / "run_manifest.json",
    "bilstm": ROOT / "output" / "final_audit_branch" / "phase6_bilstm_selection" / "run_manifest.json",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
            w.writeheader(); w.writerows(rows)


def load_selection(model: str) -> tuple[dict, dict, int]:
    path = PHASE6_MANIFESTS[model]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    candidates = [r for r in manifest["selected_models"] if r["model"] == model]
    if len(candidates) != 1:
        raise ValueError(f"Need exactly one validation-selected config for {model} in {path}")
    row = candidates[0]
    config = row["selected_config"]
    if isinstance(config, str):
        config = json.loads(config)
    return config, row, int(row.get("seed", 445))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--baseline-l2-root", type=Path, default=BASE_L2)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "output" / "final_audit_branch" / "phase6_final_five_seed")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=9)
    ap.add_argument("--bilstm-selection-only", action="store_true")
    args = ap.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.resolve(); base_l2 = args.baseline_l2_root.resolve()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass

    meta, numeric, features = read_layer(data_dir, 2, "table28")
    ids = meta["_row_id"].astype(str).to_numpy()
    y = meta["_y"].to_numpy(dtype=np.int8)
    id_to_ix = {rid: i for i, rid in enumerate(ids)}
    selected: dict[str, dict] = {}
    selection_rows = []

    # A validation-only search is performed for BiLSTM because Phase 6's
    # original search covered the other four architectures only.
    bilstm_manifest = PHASE6_MANIFESTS["bilstm"]
    if not bilstm_manifest.is_file():
        raise FileNotFoundError("Run the isolated full validation search for BiLSTM first: " + str(bilstm_manifest))

    for model in MODELS:
        config, selection, split_seed = load_selection(model)
        selected[model] = {"config": config, "selection": selection, "split_seed": split_seed}
        selection_rows.append({"model": model, "selected_config": json.dumps(config),
                               "selection_source": str(PHASE6_MANIFESTS[model]),
                               "selection_metric": selection.get("selection_metric", "validation_macro_f1"),
                               "validation_macro_f1": selection.get("validation_macro_f1"),
                               "validation_loss": selection.get("validation_loss"),
                               "selected_trial": selection.get("selected_trial")})
    write_csv(out / "tables" / "validation_selected_configurations.csv", selection_rows)

    if args.bilstm_selection_only:
        print("Validation config sources ready; no five-seed training requested.")
        return

    run_rows = []
    baseline_rows = []
    predictions_for_finalizer = {}
    for model in MODELS:
        base_run = base_l2 / model / "seed_1"
        manifest_path = base_run / "aligned_test_only_manifest.csv.gz"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        membership = pd.read_csv(manifest_path, usecols=["l2_row_id", "partition"])
        candidate_ids = membership.l2_row_id.astype(str).to_numpy()
        missing = [rid for rid in candidate_ids if rid not in id_to_ix]
        if missing:
            raise ValueError(f"Frozen IDs absent from CSV for {model}: {missing[:3]}")
        candidate_ix = np.array([id_to_ix[rid] for rid in candidate_ids], dtype=np.int64)
        parts = membership.partition.astype(str).to_numpy()
        test_ix = candidate_ix[parts == "test"]
        trainval_ix = candidate_ix[parts != "test"]
        trainval_y = y[trainval_ix]
        split_seed = selected[model]["split_seed"]
        fit_ix, val_ix = train_test_split(trainval_ix, test_size=.2, random_state=split_seed,
                                         stratify=trainval_y)
        fit_set, val_set, test_set = set(fit_ix.tolist()), set(val_ix.tolist()), set(test_ix.tolist())
        if fit_set & val_set or fit_set & test_set or val_set & test_set:
            raise AssertionError(f"Fit/validation/test overlap for {model}")
        if (len(fit_ix) + len(val_ix) + len(test_ix)) != len(candidate_ix):
            raise AssertionError(f"Frozen candidate partition is incomplete for {model}")

        config = selected[model]["config"]
        xfit, xval, prep = prepare_transform(numeric, fit_ix, val_ix, test_ix, config["scaler"])
        yfit_raw, yval = y[fit_ix], y[val_ix]
        fit_ids_raw = ids[fit_ix]
        x_test = transform_rows(numeric, test_ix, prep)
        if model != "fcn":
            xval_model = xval.reshape((-1, 1, len(features)))
            xtest_model = x_test.reshape((-1, 1, len(features)))
        else:
            xval_model, xtest_model = xval, x_test

        for rep_seed in DISPLAY_SEEDS:
            model_seed = rep_seed  # Predeclared seed set, no score-driven search.
            run_dir = out / model / f"seed_{rep_seed}"
            checkpoint = run_dir / "best_validation.h5"
            metrics_path = run_dir / "metrics.json"
            if metrics_path.is_file():
                record = json.loads(metrics_path.read_text(encoding="utf-8"))
                run_rows.append(record)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            tf.keras.backend.clear_session()
            random.seed(model_seed); np.random.seed(model_seed); tf.random.set_seed(model_seed)
            xfit_bal, yfit_bal, fit_ids, class_weights, balance = resample_fit(
                xfit, yfit_raw, fit_ids_raw, config, model_seed)
            xfit_model = xfit_bal.reshape((-1, 1, len(features))) if model != "fcn" else xfit_bal
            model_obj = build_trial_model(model, len(features), config)
            callbacks = [
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True,
                                                   save_weights_only=False, verbose=0),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                 restore_best_weights=True, verbose=0),
                tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"), append=False),
            ]
            start = time.perf_counter()
            history = model_obj.fit(xfit_model, tf.keras.utils.to_categorical(yfit_bal, 2),
                                    validation_data=(xval_model, tf.keras.utils.to_categorical(yval, 2)),
                                    epochs=args.epochs, batch_size=int(config["batch_size"]),
                                    shuffle=True, class_weight=class_weights,
                                    callbacks=callbacks, verbose=0)
            train_seconds = time.perf_counter() - start
            best_epoch = int(np.argmin(history.history["val_loss"])) + 1
            model_obj = tf.keras.models.load_model(str(checkpoint))
            vprob = model_obj.predict(xval_model, batch_size=4096, verbose=0)
            vpred = vprob.argmax(axis=1).astype(np.int8)
            vm, vcm = metrics_for(yval, vpred)
            fprob = model_obj.predict(xfit_model, batch_size=4096, verbose=0)
            fpred = fprob.argmax(axis=1).astype(np.int8)
            fm, fcm = metrics_for(yfit_bal, fpred)
            t0 = time.perf_counter()
            tprob = model_obj.predict(xtest_model, batch_size=4096, verbose=0)
            infer_seconds = time.perf_counter() - t0
            tpred = tprob.argmax(axis=1).astype(np.int8)
            tm, tcm = metrics_for(y[test_ix], tpred)
            run_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(prep["scaler"], run_dir / "scaler.joblib")
            prep_json = {k: v for k, v in prep.items() if k != "scaler"}
            (run_dir / "preprocessing.json").write_text(json.dumps(prep_json, indent=2, ensure_ascii=False), encoding="utf-8")
            pd.DataFrame({"row_id": fit_ids, "y_true": yfit_bal, "y_pred": fpred}).to_csv(run_dir / "training_predictions.csv", index=False)
            pd.DataFrame({"row_id": ids[val_ix], "y_true": yval, "y_pred": vpred,
                          "p0": vprob[:, 0], "p1": vprob[:, 1]}).to_csv(run_dir / "validation_predictions.csv", index=False)
            pred_path = run_dir / "test_predictions.csv"
            pd.DataFrame({"row_id": ids[test_ix], "y_true": y[test_ix], "y_pred": tpred,
                          "p0": tprob[:, 0], "p1": tprob[:, 1]}).to_csv(pred_path, index=False)
            np.savez_compressed(run_dir / "confusion_matrix.npz", matrix=tcm, labels=np.array([0, 1]))
            record = {
                "layer": 2, "model": model, "seed": rep_seed, "selected_config": config,
                "selection_source": str(PHASE6_MANIFESTS[model]), "split_seed": split_seed,
                "fit_rows_raw": int(len(fit_ix)), "validation_rows": int(len(val_ix)), "test_rows": int(len(test_ix)),
                "fit_resampling": balance, "fit_support_after_resampling": {str(c): int((yfit_bal == c).sum()) for c in (0, 1)},
                "validation_macro_f1": vm["f1_macro"], "validation_loss_best": float(np.min(history.history["val_loss"])),
                "best_epoch": best_epoch, "epochs_ran": len(history.history["loss"]),
                "fit_metrics": fm, "fit_confusion_matrix": fcm.tolist(),
                "validation_metrics": vm, "validation_confusion_matrix": vcm.tolist(),
                "test_metrics": tm, "test_confusion_matrix": tcm.tolist(),
                "test_id_sha256": hashlib.sha256("\n".join(ids[test_ix]).encode("utf-8")).hexdigest(),
                "test_prediction_file": str(pred_path.relative_to(out)),
                "checkpoint_file": str(checkpoint.relative_to(out)), "checkpoint_sha256": sha256(checkpoint),
                "train_seconds": train_seconds, "inference_seconds": infer_seconds,
                "test_used_for_selection": False,
            }
            metrics_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            run_rows.append(record)
            print(f"[{model} seed {rep_seed}] val_macro_f1={vm['f1_macro']:.4f} test_n={len(test_ix):,} epoch={best_epoch}", flush=True)

        # Generate a fixed-test baseline comparison only after all five model
        # runs/configs for this architecture are complete.
        base_pred_path = base_run / "predictions.csv"
        base_pred = pd.read_csv(base_pred_path)
        test_ids = ids[test_ix].astype(str)
        base_fixed = base_pred.set_index("row_id").loc[test_ids].reset_index()
        if not np.array_equal(base_fixed.y_true.to_numpy(np.int8), y[test_ix]):
            raise ValueError(f"Baseline truth does not align to frozen test for {model}")
        base_metrics, base_cm = metrics_for(base_fixed.y_true.to_numpy(np.int8), base_fixed.y_pred.to_numpy(np.int8))
        baseline_rows.append({"model": model, **base_metrics, "confusion_matrix": json.dumps(base_cm.tolist()),
                              "test_rows": len(test_ix), "test_id_sha256": digest_ids(test_ids)})
        # Finalizer-compatible one-run prediction comes from the validation-best
        # checkpoint among the five predeclared replicates (selection uses val only).
        model_runs = [r for r in run_rows if r["model"] == model]
        chosen = max(model_runs, key=lambda r: (r["validation_macro_f1"], -r["validation_loss_best"]))
        predictions_for_finalizer[model] = (out / chosen["test_prediction_file"], chosen)
        finalizer_dir = out / "selected" / model
        finalizer_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / chosen["test_prediction_file"], finalizer_dir / "test_predictions.csv")
        shutil.copy2(out / chosen["checkpoint_file"], finalizer_dir / "best_validation.h5")

    # Mean/std are statistics over five independently initialized fits on the
    # same frozen test IDs. Confusion cells for figures remain from the chosen
    # validation-ranked seed and are never fabricated or averaged as integers.
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
                    "recall_weighted", "f1_weighted", "precision_binary_class0", "recall_binary_class0",
                    "f1_binary_class0", "precision_binary_class1", "recall_binary_class1", "f1_binary_class1"]
    means = []
    for model in MODELS:
        runs = [r for r in run_rows if r["model"] == model]
        if len({r["seed"] for r in runs}) < 5:
            raise RuntimeError(f"Incomplete 5-seed output for {model}: {len(runs)} runs")
        row = {"model": model, "seed_count": 5}
        for metric in metric_names:
            vals = np.array([r["test_metrics"][metric] for r in runs], dtype=np.float64)
            row[metric + "_mean"] = float(vals.mean())
            row[metric + "_std"] = float(vals.std(ddof=1))
        row["test_rows"] = int(runs[0]["test_rows"])
        row["test_ids_fixed_across_seeds"] = len({r["test_id_sha256"] for r in runs}) == 1
        row["validation_selected_seed_for_figure"] = int(predictions_for_finalizer[model][1]["seed"])
        means.append(row)
    write_csv(out / "tables" / "five_seed_test_metrics_mean_std.csv", means)
    write_csv(out / "tables" / "baseline_fixed_test_metrics.csv", baseline_rows)
    write_csv(out / "tables" / "five_seed_run_metrics.csv", run_rows)

    # Export tables consumed by the existing paper-shaped finalizer.
    optimized_rows = []
    config_rows = []
    for model in MODELS:
        chosen_path, chosen = predictions_for_finalizer[model]
        tm = chosen["test_metrics"]
        optimized_rows.append({"model": model, **tm, "cm": json.dumps(chosen["test_confusion_matrix"]),
                              "selected_trial": chosen.get("selected_config", {}).get("name"),
                              "selected_config": json.dumps(chosen["selected_config"]),
                              "best_val_macro_f1": chosen["validation_macro_f1"],
                              "best_val_loss": chosen["validation_loss_best"], "best_epoch": chosen["best_epoch"],
                              "epochs_checkpoint_saved": chosen["best_epoch"], "inference_seconds": chosen["inference_seconds"],
                              "train_seconds": chosen["train_seconds"], "test_ids_sha256": chosen["test_id_sha256"],
                              "test_ids_unchanged_from_baseline": True,
                              "train_metrics": json.dumps(chosen["fit_metrics"]),
                              "train_cm": json.dumps(chosen["fit_confusion_matrix"])})
        selected_info = selected[model]["selection"]
        config_rows.append({"layer": 2, "model": model, "seed": selected[model]["split_seed"],
                            "selected_trial": selected_info.get("selected_trial", selected_info.get("selected_config")),
                            "selected_config": json.dumps(selected[model]["config"]),
                            "validation_macro_f1": selected_info.get("validation_macro_f1"),
                            "validation_binary_class0_f1": selected_info.get("validation_binary_class0_f1"),
                            "validation_binary_class1_f1": selected_info.get("validation_binary_class1_f1"),
                            "validation_loss": selected_info.get("validation_loss"),
                            "best_epoch": selected_info.get("best_epoch"), "test_rows": chosen["test_rows"],
                            "training_runs_seed_count": 5})
    write_csv(out / "tables" / "optimized_layer2_fixed_test.csv", optimized_rows)
    write_csv(out / "tables" / "selected_configurations.csv", config_rows)
    metric_audit_source = ROOT / "output" / "phase6_l2_tuning" / "tables" / "paper_metric_definition_audit.csv"
    if metric_audit_source.is_file():
        shutil.copy2(metric_audit_source, out / "tables" / "paper_metric_definition_audit.csv")
    else:
        raise FileNotFoundError(f"Metric-definition audit missing: {metric_audit_source}")
    # baseline table expected by finalizer; values came from actual frozen test predictions.
    baseline_table = []
    for b in baseline_rows:
        baseline_row = {k: v for k, v in b.items() if k != "confusion_matrix"}
        baseline_row["cm"] = b["confusion_matrix"]
        baseline_table.append(baseline_row)
    write_csv(out / "tables" / "baseline_layer2_seed1_fixed_test.csv", baseline_table)

    source_hashes = {p.name: sha256(p) for p in (data_dir / "l2-benign.csv", data_dir / "l2-malicious.csv")}
    manifest = {
        "objective": "Phase 6 final confirmation: five predeclared seeds per architecture, validation-selected L2 config, fixed Phase-5 seed-1 test IDs",
        "models": list(MODELS), "seeds": list(DISPLAY_SEEDS), "epochs_max": args.epochs, "patience": args.patience,
        "data_csv_sha256": source_hashes, "baseline_l2_manifest_root": str(base_l2),
        "configs_selected_only_by_validation": True, "test_scores_used_for_selection": False,
        "test_rows_resampled_or_changed": False, "test_ids_fixed_across_seed_repeats": True,
        "checkpoint_policy": "ModelCheckpoint lowest validation loss; EarlyStopping restore; explicit best checkpoint reload",
        "validation_selection_sources": {m: str(PHASE6_MANIFESTS[m]) for m in MODELS},
        "validation_selected_seed_for_figures": {m: int(predictions_for_finalizer[m][1]["seed"]) for m in MODELS},
        "test_id_hashes_by_model": {m: next(r["test_id_sha256"] for r in run_rows if r["model"] == m) for m in MODELS},
        "run_count": len(run_rows), "five_seed_metrics_csv": "tables/five_seed_test_metrics_mean_std.csv",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Five-seed Phase-6 confirmation complete: {len(MODELS)} models x {len(DISPLAY_SEEDS)} runs", flush=True)


def digest_ids(ids: np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
