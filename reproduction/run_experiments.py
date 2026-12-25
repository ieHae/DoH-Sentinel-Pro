"""Run all ten neural models with resumable per-run checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from models import build_model
from preprocess import prepare_split, read_layer, save_preprocess_audit

MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)


def run_one(meta, numeric, features, layer, name, seed, args, output: Path) -> dict:
    run_dir = output / f"layer{layer}" / name / f"seed_{seed}"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    gc.collect()
    set_seed(seed)
    train, test, audit = prepare_split(meta, numeric, features, seed, args.balance, args.test_size, args.test_balance)
    save_preprocess_audit(run_dir / "preprocessing.json", audit)
    x_train, x_test = train.x, test.x
    if name != "fcn":
        x_train = x_train.reshape((-1, 1, x_train.shape[1]))
        x_test = x_test.reshape((-1, 1, x_test.shape[1]))
    y_train = tf.keras.utils.to_categorical(train.y, 2)
    model = build_model(name, layer, len(features),
                        legacy_tf241_rnn_defaults=args.legacy_tf241_rnn_defaults)
    with (run_dir / "model_summary.txt").open("w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"), monitor="val_loss",
                                           save_best_only=True, verbose=0),
        tf.keras.callbacks.BackupAndRestore(str(run_dir / "backup")),
        tf.keras.callbacks.CSVLogger(str(run_dir / "epoch_log.csv"), append=True),
    ]
    start = time.perf_counter()
    hist = model.fit(x_train, y_train, validation_split=args.validation_split,
                     epochs=args.epochs, batch_size=args.batch_size, shuffle=True,
                     callbacks=callbacks, verbose=2)
    train_seconds = time.perf_counter() - start
    best_path = run_dir / "best.keras"
    if best_path.exists():
        model = tf.keras.models.load_model(best_path)
    start = time.perf_counter()
    train_probs = model.predict(x_train, batch_size=args.batch_size, verbose=0)
    train_eval_seconds = time.perf_counter() - start
    train_pred = train_probs.argmax(axis=1)
    train_cm = confusion_matrix(train.y, train_pred, labels=[0, 1])
    train_report = classification_report(train.y, train_pred, labels=[0, 1],
                                         output_dict=True, zero_division=0)
    fit_rows = int(len(train.y) * (1 - args.validation_split))
    val_true = train.y[fit_rows:]
    val_probs = train_probs[fit_rows:]
    val_pred = val_probs.argmax(axis=1)
    validation_report = classification_report(val_true, val_pred, labels=[0, 1],
                                              output_dict=True, zero_division=0)
    validation_cm = confusion_matrix(val_true, val_pred, labels=[0, 1])
    start = time.perf_counter()
    probs = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    infer_seconds = time.perf_counter() - start
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(test.y, pred, labels=[0, 1])
    pred_df = pd.DataFrame({"row_id": test.ids, "y_true": test.y, "y_pred": pred,
                            "p_class0": probs[:, 0], "p_class1": probs[:, 1]})
    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    report = classification_report(test.y, pred, labels=[0, 1], output_dict=True, zero_division=0)
    result = {
        "layer": layer, "model": name, "seed": seed, "features": args.feature_set,
        "legacy_tf241_rnn_defaults_emulated": args.legacy_tf241_rnn_defaults,
        "balance": args.balance, "test_balance": args.test_balance, "test_size": args.test_size, "validation_split": args.validation_split,
        "epochs_requested": args.epochs, "epochs_completed": len(hist.history["loss"]),
        "batch_size": args.batch_size, "parameters": int(model.count_params()),
        "train_split_rows_after_balance": len(train.y), "fit_rows": fit_rows,
        "validation_rows": len(train.y) - fit_rows, "test_rows": len(test.y),
        "train_seconds": train_seconds, "test_inference_seconds": infer_seconds,
        "train_evaluation_seconds": train_eval_seconds,
        "train_accuracy": accuracy_score(train.y, train_pred),
        "train_precision_macro": precision_score(train.y, train_pred, average="macro", zero_division=0),
        "train_recall_macro": recall_score(train.y, train_pred, average="macro", zero_division=0),
        "train_f1_macro": f1_score(train.y, train_pred, average="macro", zero_division=0),
        "train_precision_weighted": precision_score(train.y, train_pred, average="weighted", zero_division=0),
        "train_recall_weighted": recall_score(train.y, train_pred, average="weighted", zero_division=0),
        "train_f1_weighted": f1_score(train.y, train_pred, average="weighted", zero_division=0),
        "train_classification_report": train_report,
        "train_confusion_matrix_labels_0_1": train_cm.tolist(),
        "validation_accuracy": accuracy_score(val_true, val_pred),
        "validation_precision_macro": precision_score(val_true, val_pred, average="macro", zero_division=0),
        "validation_recall_macro": recall_score(val_true, val_pred, average="macro", zero_division=0),
        "validation_f1_macro": f1_score(val_true, val_pred, average="macro", zero_division=0),
        "validation_precision_weighted": precision_score(val_true, val_pred, average="weighted", zero_division=0),
        "validation_recall_weighted": recall_score(val_true, val_pred, average="weighted", zero_division=0),
        "validation_f1_weighted": f1_score(val_true, val_pred, average="weighted", zero_division=0),
        "validation_classification_report": validation_report,
        "validation_confusion_matrix_labels_0_1": validation_cm.tolist(),
        "accuracy": accuracy_score(test.y, pred),
        "precision_macro": precision_score(test.y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(test.y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(test.y, pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(test.y, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(test.y, pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(test.y, pred, average="weighted", zero_division=0),
        "classification_report": report, "confusion_matrix_labels_0_1": cm.tolist(),
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
        "training_loss_last": float(hist.history["loss"][-1]),
        "validation_loss_last": float(hist.history["val_loss"][-1]),
        "best_validation_loss": float(min(hist.history["val_loss"])),
        "best_epoch_1based": int(np.argmin(hist.history["val_loss"]) + 1),
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("output/runs"))
    ap.add_argument("--feature-set", choices=["table28", "prose26", "prose26_response_std"], default="table28")
    ap.add_argument("--balance", choices=["undersample", "none"], default="undersample")
    ap.add_argument("--test-balance", choices=["none", "undersample"], default="none",
                    help="Controlled hypothesis: the paper's RNN test matrices appear near-balanced; default keeps test untouched.")
    ap.add_argument("--layers", default="1,2")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seed", default="1,2,3,4,5", help="comma-separated seeds; paper reports five runs, no seeds")
    ap.add_argument("--test-size", type=float, default=.20)
    ap.add_argument("--validation-split", type=float, default=.20)
    ap.add_argument("--epochs", type=int, default=100, help="paper does not specify the epoch count")
    ap.add_argument("--batch-size", type=int, default=256, help="paper does not specify the batch size")
    ap.add_argument("--legacy-tf241-rnn-defaults", action="store_true",
                    help="Emulate TF 2.4.1 recurrent defaults (hard_sigmoid gates); GRU reset_after=True is explicit because Table 8-9 parameter counts require it.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    seeds = [int(v) for v in args.seed.split(",")]
    selected_models = [v.strip() for v in args.models.split(",")]
    results = []
    for layer in [int(v) for v in args.layers.split(",")]:
        meta, numeric, features = read_layer(args.data_dir, layer, args.feature_set)
        for model in selected_models:
            for seed in seeds:
                print(f"Starting layer{layer}/{model}/seed{seed}: {len(meta):,} rows, {len(features)} features", flush=True)
                results.append(run_one(meta, numeric, features, layer, model, seed, args, args.output_dir))
                out = args.output_dir / "metrics.csv"
                pd.DataFrame([{k: v for k, v in row.items() if not isinstance(v, (dict, list))}
                              for row in results]).to_csv(out, index=False)
                print(f"Finished layer{layer}/{model}/seed{seed}: macro-F1={results[-1]['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
