"""Run the source-grounded 2021 LSTM/BiLSTM reconstruction.

Reconstructs the described split-first / train-only undersampling pipeline.
The 2021 paper omits architecture topology, random seed, split stratification,
GridSearch candidate ranges, and exact scaler fitting scope; each is recorded
as an implementation assumption in the output metadata.
"""
from __future__ import annotations

import argparse, gc, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn, tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler

from audit_dataset import DROP6, STAT28, FILES
from paper2021 import PUBLISHED_2021


def source_rows(path: Path, label: int, keep: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=0, how="any").copy()
    df["_y"] = label
    df["_row_id"] = f"{path.name}:" + df.index.astype(str)
    return df.reset_index(drop=True)


def load_task(data_dir: Path, layer: int):
    names = ([("l1-doh.csv", 0), ("l1-nondoh.csv", 1)] if layer == 1
             else [("l2-benign.csv", 0), ("l2-malicious.csv", 1)])
    frames = [source_rows(data_dir / n, y, STAT28) for n, y in names]
    all_data = pd.concat(frames, ignore_index=True)
    return all_data[STAT28].astype(np.float64), all_data._y.to_numpy(np.int8), all_data._row_id


def make_model(model_name: str, layer: int, n_features: int):
    p = PUBLISHED_2021[(model_name, layer)]
    rec = tf.keras.layers.LSTM(p["units"], activation=p["activation"])
    if model_name == "bilstm":
        rec = tf.keras.layers.Bidirectional(rec)
    layers = [tf.keras.Input((1, n_features)), rec]
    # The article gives a dropout rate but no topology. Use an explicit
    # Dropout layer after the recurrent block, consistent with the later 2023
    # authors' model summaries; this is recorded as an architecture assumption.
    if p["dropout"] > 0:
        layers.append(tf.keras.layers.Dropout(p["dropout"]))
    layers.append(tf.keras.layers.Dense(2, activation="softmax"))
    model = tf.keras.Sequential(layers)
    opt_cls = tf.keras.optimizers.Adam if p["optimizer"] == "adam" else tf.keras.optimizers.Nadam
    model.compile(opt_cls(learning_rate=p["learning_rate"]),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("output/phase4/paper2021"))
    ap.add_argument("--models", default="lstm,bilstm")
    ap.add_argument("--layers", default="1,2")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--epochs", type=int, default=100, help="Defaults to the paper's 100.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    for layer in map(int, args.layers.split(',')):
        x, y, row_ids = load_task(args.data_dir, layer)
        for seed in map(int, args.seeds.split(',')):
            ix = np.arange(len(y))
            tr, te = train_test_split(ix, test_size=.2, random_state=seed, shuffle=True)
            # The paper gives no random seed or stratification detail. This is a
            # deterministic shuffled holdout matching its stated 80/20 ratio.
            xtr, xte, ytr, yte = x.iloc[tr].copy(), x.iloc[te].copy(), y[tr], y[te]
            counts = np.bincount(ytr, minlength=2)
            rng = np.random.default_rng(seed)
            # Values are reported in the 2021 article's resampling paragraph.
            # Cap to available training support if dropna leaves fewer rows.
            published_target = 161796 if layer == 1 else 3269
            target = min(int(counts.min()), published_target)
            take = np.concatenate([rng.choice(np.flatnonzero(ytr == c), target, replace=False) for c in (0, 1)])
            tr_kept = tr[take]
            original_order = np.argsort(tr_kept)
            take, tr_kept = take[original_order], tr_kept[original_order]
            xtr, ytr = xtr.iloc[take], ytr[take]
            scaler = MinMaxScaler()
            xtr = scaler.fit_transform(xtr).astype(np.float32)
            xte = scaler.transform(xte).astype(np.float32)
            # Record the author's stated TimeSeriesSplit protocol. The paper
            # does not publish candidate ranges, so the selected values alone
            # cannot reproduce the original parameter search.
            cv = TimeSeriesSplit(n_splits=5)
            cv_sizes = [{"train": len(a), "validation": len(b)} for a, b in cv.split(xtr)]
            for name in map(str.strip, args.models.split(',')):
                params = PUBLISHED_2021[(name, layer)]
                out = args.output_dir / f"layer{layer}" / name / f"seed_{seed}"
                metrics_path = out / "metrics.json"
                if metrics_path.exists() and not args.overwrite:
                    all_metrics.append(json.loads(metrics_path.read_text(encoding="utf-8")))
                    continue
                out.mkdir(parents=True, exist_ok=True)
                random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
                tf.keras.backend.clear_session(); gc.collect()
                model = make_model(name, layer, x.shape[1])
                with (out / "model_summary.txt").open("w", encoding="utf8") as f:
                    model.summary(print_fn=lambda s: f.write(s + "\n"))
                xtr_r = xtr.reshape((-1, 1, xtr.shape[1])); xte_r = xte.reshape((-1, 1, xte.shape[1]))
                ycat = tf.keras.utils.to_categorical(ytr, 2)
                t0 = time.perf_counter()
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
                hist = model.fit(xtr_r, ycat, initial_epoch=initial_epoch, epochs=args.epochs, batch_size=params['batch_size'],
                                 shuffle=True, callbacks=callbacks, verbose=2)
                train_seconds = time.perf_counter() - t0
                t0 = time.perf_counter(); probs = model.predict(xte_r, batch_size=params['batch_size'], verbose=0)
                infer_seconds = time.perf_counter() - t0
                pred = probs.argmax(1)
                cm = confusion_matrix(yte, pred, labels=[0, 1])
                report = classification_report(yte, pred, labels=[0, 1], output_dict=True, zero_division=0)
                pd.DataFrame({"row_id": row_ids.iloc[te].to_numpy(), "y_true": yte, "y_pred": pred,
                              "p0": probs[:, 0], "p1": probs[:, 1]}).to_csv(out / "predictions.csv", index=False)
                result = {"year": 2021, "layer": layer, "model": name, "seed": seed,
                          "runtime_versions":{"python":__import__('sys').version.split()[0],"tensorflow":tf.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__,"numpy":np.__version__},
                          "published_hyperparameters": params, "actual_epochs": initial_epoch + len(hist.history['loss']),
                          "epochs_completed_this_call": len(hist.history['loss']),
                          "rows_after_dropna": len(y), "original_train_rows": len(tr), "test_rows": len(te),
                          "train_rows_after_undersampling": len(ytr), "training_target_per_class_from_2021_article":published_target, "train_class_counts_after_undersampling": np.bincount(ytr, minlength=2).tolist(),
                          "test_class_counts": np.bincount(yte, minlength=2).tolist(), "confusion_matrix_0_1": cm.tolist(),
                          "test_accuracy": accuracy_score(yte, pred), "test_report": report,
                          "train_seconds": train_seconds, "inference_seconds": infer_seconds,
                          "timeseries_split_n_splits": 5, "timeseries_split_fold_sizes_on_resampled_train": cv_sizes,
                          "search_ranges_disclosed_by_paper": False,
                          "implementation_assumptions": ["single recurrent layer plus 2-way softmax", "published dropout applied as external Keras Dropout after recurrent block, topology inferred from the authors' 2023 model summaries", "unstratified shuffled 80/20 split", "drop rows missing any of 28 predictors before split", "undersample training partition only", "fit MinMaxScaler on resampled training data"]}
                (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                pd.DataFrame(cm, index=['actual_0','actual_1'], columns=['predicted_0','predicted_1']).to_csv(out / 'confusion_matrix.csv')
                all_metrics.append(result)
                print(f"2021 {name} L{layer} seed={seed}: Ntest={len(te):,} acc={result['test_accuracy']:.4f}", flush=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

if __name__ == '__main__': main()
