"""TF2.4.1 Layer-1 runner for Phase 5's source-grounded 2023 branch.

It retains a natural 80/20 held-out prediction file for leakage-conscious L2
alignment. RNN balanced-test numbers are generated separately as evaluation
views, never by discarding the source predictions. LSTM/BiLSTM use 2021's
published L1 optimizer/batch/activation/dropout as a hypothesis while keeping
the 2023 parameter-count topology; other models use explicit project fallbacks.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
from tensorflow.keras.layers import Activation, Bidirectional, Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Sequential

from audit_dataset import STAT28
from models import build_model
from paper2021 import PUBLISHED_2021
from preprocess import prepare_split, read_layer, save_preprocess_audit


def build_transfer_model(name: str, n_features: int):
    p = PUBLISHED_2021[(name, 1)]
    if name == "lstm":
        model = Sequential([
            Input((1, n_features)),
            LSTM(20, activation=p["activation"], name="lstm"),
            Dropout(float(p["dropout"]), name="dropout"),
            Dense(20, activation="relu", name="dense"),
            Dropout(0.5, name="dropout_2023_retained"),
            Dense(2, activation="softmax", name="output"),
        ], name="lstm_l1_2023_topology_2021_hypothesis")
    elif name == "bilstm":
        model = Sequential(name="bilstm_l1_2023_topology_2021_hypothesis")
        model.add(Input((1, n_features)))
        model.add(Bidirectional(LSTM(30, return_sequences=True), name="bilstm_sequence"))
        model.add(Dropout(float(p["dropout"]), name="dropout_2021_rate"))
        model.add(Bidirectional(LSTM(30), name="bilstm_final"))
        model.add(Dense(2, name="logits"))
        model.add(Activation("softmax", name="output"))
    else:
        raise ValueError(name)
    optimizer = tf.keras.optimizers.Adam if p["optimizer"] == "adam" else tf.keras.optimizers.Nadam
    model.compile(optimizer=optimizer(learning_rate=p["learning_rate"]),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("output/phase5/layer1_tf241"))
    ap.add_argument("--models", default="fcn,lstm,bilstm,gru,deeprnn")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--features", choices=["table28", "prose26", "prose26_response_std"], default="table28")
    ap.add_argument("--validation-split", type=float, default=.2)
    ap.add_argument("--train-target-per-class", type=int, default=161796)
    ap.add_argument("--fallback-batch-size", type=int, default=1024)
    ap.add_argument("--legacy-tf241-rnn-defaults", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    # Bound per-process CPU threads so concurrent model/seed jobs do not
    # oversubscribe the CPU when the restored TF2.4.1 CUDA libraries are absent.
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    meta, numeric, features = read_layer(a.data_dir, 1, a.features)
    aggregate = []
    for name in map(str.strip, a.models.split(",")):
        for seed in map(int, a.seeds.split(",")):
            out = a.output_dir / name / f"seed_{seed}"
            mp = out / "metrics.json"
            if mp.exists() and not a.overwrite:
                aggregate.append(json.loads(mp.read_text(encoding="utf-8")))
                print(f"skip existing {name} seed={seed}", flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
            tf.keras.backend.clear_session(); gc.collect()
            tr, te, audit = prepare_split(meta, numeric, features, seed,
                balance="undersample", test_size=.2, test_balance="none",
                train_target_per_class=a.train_target_per_class)
            save_preprocess_audit(out / "preprocessing.json", audit)
            is_rnn = name != "fcn"
            xtr = tr.x.reshape((-1, 1, len(features))) if is_rnn else tr.x
            xte = te.x.reshape((-1, 1, len(features))) if is_rnn else te.x
            if name in ("lstm", "bilstm"):
                model = build_transfer_model(name, len(features))
                hparams = PUBLISHED_2021[(name, 1)]
                batch = int(hparams["batch_size"])
                hypothesis = {**hparams, "used_as": "2021 optimizer/batch/activation/dropout mapped onto 2023 Table architecture"}
            else:
                model = build_model(name, 1, len(features),
                    legacy_tf241_rnn_defaults=(a.legacy_tf241_rnn_defaults and is_rnn))
                batch = a.fallback_batch_size
                hypothesis = {"batch_size": batch, "optimizer": "Adam default",
                              "learning_rate": 0.001, "status": "2023 settings unpublished; explicit fallback"}
            with (out / "model_summary.txt").open("w", encoding="utf-8") as f:
                model.summary(print_fn=lambda line: f.write(line + "\n"))
            ytr = tf.keras.utils.to_categorical(tr.y, 2)
            callbacks = [
                tf.keras.callbacks.ModelCheckpoint(str(out / "latest.h5"), save_best_only=False,
                    save_weights_only=False, save_freq="epoch", verbose=0),
                tf.keras.callbacks.CSVLogger(str(out / "epoch_log.csv"), append=(out / "epoch_log.csv").exists()),
            ]
            initial_epoch = 0
            checkpoint = out / "latest.h5"
            log_path = out / "epoch_log.csv"
            if checkpoint.exists():
                model = tf.keras.models.load_model(checkpoint)
                if log_path.exists():
                    logged = pd.read_csv(log_path)
                    if len(logged) and "epoch" in logged:
                        initial_epoch = int(logged["epoch"].max()) + 1
            started = time.perf_counter()
            hist = model.fit(xtr, ytr, validation_split=a.validation_split, initial_epoch=initial_epoch, epochs=a.epochs,
                batch_size=batch, shuffle=True, callbacks=callbacks, verbose=2)
            train_seconds = time.perf_counter() - started
            # The complete held-out partition is saved. RNN-specific balanced
            # test views are derived separately, without mutating this file.
            started = time.perf_counter()
            probs = model.predict(xte, batch_size=batch, verbose=0)
            inference_seconds = time.perf_counter() - started
            pred = probs.argmax(axis=1)
            cm = confusion_matrix(te.y, pred, labels=[0, 1])
            report = classification_report(te.y, pred, labels=[0, 1], output_dict=True, zero_division=0)
            pd.DataFrame({"row_id": te.ids, "y_true": te.y, "y_pred": pred,
                          "p_class0": probs[:, 0], "p_class1": probs[:, 1]}).to_csv(out / "predictions.csv", index=False)
            final_model = out / "final.keras"
            model.save(final_model)
            result = {
                "protocol": "phase5_tf241_layer1_natural_holdout",
                "model": name, "seed": seed, "feature_set": a.features, "feature_count": len(features),
                "published_2023_architecture_parameter_count": int(model.count_params()),
                "runtime_versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                    "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "numpy": np.__version__},
                "train_rows_original_split": int(audit["train_rows_original_split"]),
                "train_class_counts_after_resampling": audit["train_class_counts_after_balance"],
                "train_target_per_class": a.train_target_per_class,
                "fit_rows_after_validation_split": int(len(tr.y) * (1-a.validation_split)),
                "validation_rows": len(tr.y) - int(len(tr.y) * (1-a.validation_split)),
                "test_rows": len(te.y), "test_class_counts": audit["test_class_counts"],
                "batch_size": batch, "epochs_requested": a.epochs,
                "epochs_completed_this_call": len(hist.history.get("loss", [])),
                "epochs_completed_total": initial_epoch + len(hist.history.get("loss", [])),
                "validation_split": a.validation_split,
                "training_hyperparameter_hypothesis": hypothesis,
                "loss": "categorical_crossentropy", "targets": "2-class one-hot",
                "test_confusion_matrix_0_1": cm.tolist(), "test_metrics_by_class": report,
                "accuracy": accuracy_score(te.y, pred),
                "precision_macro": precision_score(te.y, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(te.y, pred, average="macro", zero_division=0),
                "f1_macro": f1_score(te.y, pred, average="macro", zero_division=0),
                "train_seconds": train_seconds, "inference_seconds": inference_seconds,
                "prediction_sha256": digest(out / "predictions.csv"),
                "checkpoint_sha256": digest(final_model),
                "balanced_rnn_test_is_separate_view": name != "fcn",
            }
            (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            aggregate.append(result)
            pd.DataFrame([{k:v for k,v in x.items() if not isinstance(v, (dict, list))} for x in aggregate]) \
                .to_csv(a.output_dir / "metrics.csv", index=False)
            print(f"finished {name} seed={seed}: test N={len(te.y):,}, macro-F1={result['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
