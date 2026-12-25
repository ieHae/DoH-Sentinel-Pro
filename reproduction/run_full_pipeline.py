"""Run the CSV-to-model-to-results DT027 experiment/report pipeline.

Existing Phase 1-5 runs are reused when complete. Missing runs are trained in a
new, isolated directory. All published-reference values are kept out of the
reproduced metric calculation: truth labels are recovered from the source CSV
file identity and row number, then compared against saved model predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


ROOT = Path(__file__).resolve().parent
MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
PAPER_FIGURE_ORDER = {name: index for index, name in enumerate(MODELS)}
L1_FILES = {"l1-doh.csv": 0, "l1-nondoh.csv": 1}
L2_FILES = {"l2-benign.csv": 0, "l2-malicious.csv": 1}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_lengths(data_dir: Path, layer: int) -> dict[str, int]:
    files = L1_FILES if layer == 1 else L2_FILES
    lengths = {}
    for filename in files:
        # Read one source at a time and only count records; no feature matrix is
        # duplicated in memory while the report is being assembled.
        with (data_dir / filename).open("r", encoding="utf-8-sig", newline="") as f:
            lengths[filename] = sum(1 for _ in f) - 1
    return lengths


def source_truth(row_ids: pd.Series, files: dict[str, int], lengths: dict[str, int]) -> np.ndarray:
    truths = np.empty(len(row_ids), dtype=np.int8)
    for i, value in enumerate(row_ids.astype(str)):
        try:
            filename, raw_index = value.rsplit(":", 1)
            row_index = int(raw_index)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid saved row_id: {value!r}")
        if filename not in files or not (0 <= row_index < lengths[filename]):
            raise ValueError(f"row_id is outside its source CSV: {value!r}")
        truths[i] = files[filename]
    return truths


def locate_run(root: Path, layer: int, model: str, seed: int) -> Path:
    # Phase-1/2 results and the Phase-5 native experiment layout are both kept
    # readable, while the active Phase-5 protocol is preferred.
    candidates = ([root / model / f"seed_{seed}"] if layer == 1 else [])
    if layer == 1:
        candidates += [root / f"layer{layer}" / model / f"seed_{seed}"]
    else:
        candidates += [root / model / f"seed_{seed}"]
        candidates += [root / f"layer{layer}" / model / f"seed_{seed}"]
    return next((p for p in candidates if (p / "predictions.csv").is_file()), candidates[0])


def run_complete(run_dir: Path) -> bool:
    has_log = (run_dir / "training_log.csv").is_file() or (run_dir / "epoch_log.csv").is_file()
    return has_log and all((run_dir / name).is_file() for name in ("metrics.json", "predictions.csv", "final.keras"))


def launch_training(data_dir: Path, work: Path, models: list[str], seeds: list[int], epochs: int) -> tuple[Path, Path]:
    l1_dir = work / "models" / "layer1"
    l2_dir = work / "models" / "layer2"
    common = ["--data-dir", str(data_dir), "--seeds", ",".join(map(str, seeds)), "--epochs", str(epochs)]
    subprocess.run([sys.executable, str(ROOT / "phase5_l1_runner.py"), *common,
                    "--models", ",".join(models), "--output-dir", str(l1_dir)],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "paper_test_only_resplit.py"),
                    "--data-dir", str(data_dir), "--layer1-runs", str(l1_dir),
                    "--output-dir", str(l2_dir), "--models", ",".join(models),
                    "--seeds", ",".join(map(str, seeds)), "--epochs", str(epochs),
                    "--separate-validation", "--oversample-train-to-target"],
                   cwd=ROOT, check=True)
    return l1_dir, l2_dir


def metric_row(layer: int, model: str, seed: int, run_dir: Path,
               truth_map: dict[str, np.ndarray]) -> tuple[dict, dict]:
    pred_path = run_dir / "predictions.csv"
    pred_df = pd.read_csv(pred_path)
    files = L1_FILES if layer == 1 else L2_FILES
    y_true = source_truth(pred_df["row_id"], files, truth_map[f"l{layer}"])
    y_pred = pred_df["y_pred"].to_numpy(dtype=np.int8)
    saved_true = pred_df["y_true"].to_numpy(dtype=np.int8)
    if not np.array_equal(y_true, saved_true):
        mismatch = int(np.count_nonzero(y_true != saved_true))
        raise ValueError(f"CSV label verification failed: L{layer} {model} seed {seed}: {mismatch} rows differ")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    record = {
        "layer": layer, "model": model, "seed": seed,
        "run_source": str(run_dir.relative_to(ROOT)) if str(run_dir).startswith(str(ROOT)) else str(run_dir),
        "prediction_csv": str(pred_path), "test_rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "support_class0": int((y_true == 0).sum()), "support_class1": int((y_true == 1).sum()),
        "csv_truth_verified": True,
    }
    for c, label in ((0, "class0"), (1, "class1")):
        record[f"precision_{label}"] = float(precision_score(y_true, y_pred, labels=[c], average="micro", zero_division=0))
        record[f"recall_{label}"] = float(recall_score(y_true, y_pred, labels=[c], average="micro", zero_division=0))
        record[f"f1_{label}"] = float(f1_score(y_true, y_pred, labels=[c], average="micro", zero_division=0))
    cm_doc = {"layer": layer, "model": model, "seed": seed, "labels": [0, 1],
              "matrix": cm.tolist(), "test_rows": len(y_true), "run_dir": str(run_dir)}
    return record, cm_doc


def training_metrics_from_checkpoint(layer: int, run_dir: Path, seed: int,
                                     data_dir: Path, prepared=None) -> dict:
    """Infer on the actual fit rows, reconstructing the saved Phase-5 protocol."""
    import tensorflow as tf
    from preprocess import prepare_split, read_layer
    from sklearn.metrics import accuracy_score

    meta, numeric, features = prepared if prepared is not None else read_layer(data_dir, layer, "table28")
    model = tf.keras.models.load_model(str(run_dir / "final.keras"))
    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if layer == 1:
        train, _, _ = prepare_split(meta, numeric, features, seed, balance="undersample",
                                    test_size=.2, test_balance="none", train_target_per_class=161796)
        x, y = train.x, train.y
        # Keras validation_split reserves the last 20% before shuffling; do not
        # count that validation segment as training data in Table 12.
        fit_rows = int(saved_metrics.get("fit_rows_after_validation_split", len(y) * .8))
        x, y = x[:fit_rows], y[:fit_rows]
        if model.input_shape[1] == 1:
            x = x.reshape((-1, 1, len(features)))
    else:
        manifest_path = run_dir / "aligned_test_only_manifest.csv.gz"
        manifest = pd.read_csv(manifest_path, usecols=["l2_row_id", "partition"])
        rid_to_index = {str(rid): i for i, rid in enumerate(meta["_row_id"].astype(str))}
        candidate_ix = np.array([rid_to_index[str(rid)] for rid in manifest["l2_row_id"]], dtype=np.int64)
        y_all = meta["_y"].to_numpy(dtype=np.int8)
        from sklearn.model_selection import train_test_split
        tr_ix, te_ix = train_test_split(candidate_ix, test_size=.2, random_state=seed,
                                        stratify=y_all[candidate_ix])
        fit_local, val_local = train_test_split(np.arange(len(tr_ix)), test_size=.2,
                                                random_state=seed + 100_000,
                                                stratify=y_all[tr_ix])
        fit_ix = tr_ix[fit_local]
        val_ix = tr_ix[val_local]
        manifest_part = dict(zip(manifest["l2_row_id"].astype(str), manifest["partition"].astype(str)))
        # The manifest is an independent audit of the deterministic split
        # reconstruction; fail closed if ordering/protocol ever changes.
        test_ids = set(meta["_row_id"].iloc[te_ix].astype(str))
        val_ids = set(meta["_row_id"].iloc[val_ix].astype(str))
        if any(manifest_part[rid] != "test" for rid in test_ids) or any(manifest_part[rid] != "validation" for rid in val_ids):
            raise ValueError(f"Could not reconstruct Layer-2 split from manifest for {run_dir}")
        yfit = y_all[fit_ix]
        xfit = numeric.iloc[fit_ix].copy()
        modes = xfit.mode(dropna=True).iloc[0].fillna(0.0)
        xfit = xfit.fillna(modes)
        q1, q3 = xfit.quantile(.25), xfit.quantile(.75)
        iqr = q3 - q1
        xfit = xfit.clip(lower=q1 - 1.5*iqr, upper=q3 + 1.5*iqr, axis="columns")
        target = int(saved_metrics.get("train_target_per_class", 3269))
        rng = np.random.default_rng(seed)
        picks_by_class = []
        for c in (0, 1):
            class_local = np.flatnonzero(yfit == c)
            picks_by_class.append(rng.choice(class_local, target, replace=len(class_local) < target))
        picks = np.concatenate(picks_by_class)
        rng.shuffle(picks)
        xfit, y = xfit.iloc[picks], yfit[picks]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler((0, 1), clip=True)
        x = scaler.fit_transform(xfit).astype(np.float32)
        if model.input_shape[1] == 1:
            x = x.reshape((-1, 1, len(features)))
    pred = model.predict(x, batch_size=16384, verbose=0).argmax(axis=1).astype(np.int8)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "train_rows_evaluated": int(len(y)), "train_confusion_matrix_0_1": cm.tolist(),
            "metrics_source": "recomputed from checkpoint predictions on reconstructed fit rows"}


def best_validation(run_dir: Path) -> dict:
    log_path = run_dir / "training_log.csv"
    if not log_path.exists():
        log_path = run_dir / "epoch_log.csv"
    if not log_path.exists():
        return {"best_val_loss": None, "best_val_accuracy": None, "best_epoch": None}
    df = pd.read_csv(log_path)
    if df.empty or "val_loss" not in df:
        return {"best_val_loss": None, "best_val_accuracy": None, "best_epoch": None}
    j = int(df["val_loss"].astype(float).idxmin())
    row = df.loc[j]
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return {"best_val_loss": float(row["val_loss"]),
            "best_val_accuracy": float(row["val_accuracy"]) if "val_accuracy" in df else None,
            "best_epoch": int(row["epoch"]) + 1 if "epoch" in df else j + 1,
            "checkpoint_epoch_saved": saved.get("epochs_completed_total", saved.get("epochs_completed")),
            "checkpoint_uses_best_validation_epoch_weights": False}


def svg_matrix(matrix: list[list[int]], title: str, total: int,
               class_names: tuple[str, str]) -> str:
    width, height = 600, 560
    left, top, size = 120, 110, 360
    cell = size / 2
    vmax = max(max(row) for row in matrix) or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#17212b}</style>',
           f'<text x="{width/2}" y="42" text-anchor="middle" font-size="21" font-weight="bold">{html.escape(title)}</text>']
    for i in range(2):
        for j in range(2):
            val = int(matrix[i][j]); strength = val / vmax
            r, g, b = int(240 - 160*strength), int(247 - 125*strength), int(252 - 75*strength)
            ink = "white" if strength > .68 else "#15202b"
            x, y = left+j*cell, top+i*cell
            out.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb({r},{g},{b})" stroke="white" stroke-width="3"/>')
            out.append(f'<text x="{x+cell/2}" y="{y+cell/2-4}" text-anchor="middle" font-size="27" fill="{ink}">{val:,}</text>')
            out.append(f'<text x="{x+cell/2}" y="{y+cell/2+24}" text-anchor="middle" font-size="14" fill="{ink}">{val/total:.1%}</text>')
    for j, label in enumerate((f"Predicted {class_names[0]}", f"Predicted {class_names[1]}")):
        out.append(f'<text x="{left+(j+.5)*cell}" y="{top+size+28}" text-anchor="middle" font-size="15">{label}</text>')
    for i, label in enumerate((f"Actual {class_names[0]}", f"Actual {class_names[1]}")):
        out.append(f'<text x="{left-12}" y="{top+(i+.5)*cell+6}" text-anchor="end" font-size="15">{label}</text>')
    out.append(f'<text x="{width/2}" y="{height-24}" text-anchor="middle" font-size="14">Test N={total:,} · counts and proportions from model predictions</text></svg>')
    return "".join(out)


def svg_seed_panel(rows: list[dict], title: str) -> str:
    # Supplementary all-seed view; the main Figure 1-10 files use one
    # validation-selected run to preserve the source paper's single-matrix form.
    width, height = 1680, 490
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>', '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#17212b}</style>',
           f'<text x="{width/2}" y="34" text-anchor="middle" font-size="25" font-weight="bold">{html.escape(title)} · test predictions by seed</text>']
    panel_w, matrix_size, top = 320, 220, 90
    for idx, row in enumerate(sorted(rows, key=lambda x: x["seed"])):
        x0 = 30 + idx * 330
        cm = row["cm"]; vmax = max(max(v) for v in cm) or 1
        out.append(f'<text x="{x0+panel_w/2}" y="{top-18}" text-anchor="middle" font-size="18">Seed {row["seed"]} · N={row["test_rows"]:,}</text>')
        cell = matrix_size/2; mx=x0+50; my=top
        for i in range(2):
            for j in range(2):
                value = int(cm[i][j]); t=value/vmax
                color=f'rgb({int(240-160*t)},{int(247-125*t)},{int(252-75*t)})'
                fg="white" if t>.68 else "#17212b"
                x,y=mx+j*cell,my+i*cell
                out.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="white"/>')
                out.append(f'<text x="{x+cell/2}" y="{y+cell/2+4}" text-anchor="middle" font-size="17" fill="{fg}">{value:,}</text>')
        out.append(f'<text x="{x0+panel_w/2}" y="{my+matrix_size+27}" text-anchor="middle" font-size="13">Macro F1: {row["f1_macro"]:.4f}</text>')
    out.append(f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-size="14">Confusion counts and reported metrics are recomputed from CSV-verified labels and saved model predictions.</text></svg>')
    return "".join(out)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "CSVs" / "CSVs" / "Total_CSVs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "final_reconstruction" / "experiment_results")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--layer1-runs", type=Path, default=None,
                        help="Explicit Layer-1 run tree. When supplied with --layer2-runs, use these runs instead of Phase-5 caches.")
    parser.add_argument("--layer2-runs", type=Path, default=None,
                        help="Explicit Layer-2 run tree. When supplied with --layer1-runs, use these runs instead of Phase-5 caches.")
    parser.add_argument("--skip-missing-training", action="store_true", help="Fail on missing runs instead of training them in a new output tree.")
    args = parser.parse_args()
    data_dir, out = args.data_dir.resolve(), args.output_dir.resolve()
    models = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if not data_dir.is_dir():
        raise FileNotFoundError(f"CSV directory not found: {data_dir}")
    for filename in list(L1_FILES) + list(L2_FILES):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(data_dir / filename)
    # Prefer complete artifacts from Phase 5. If any requested run is missing,
    # create a complete, separate trained run tree so both cascade stages align.
    l1_root = ROOT / "output" / "phase5" / "layer1_tf241"
    l2_root = ROOT / "output" / "phase5" / "paper_test_only_tf241"
    missing = []
    if bool(args.layer1_runs) != bool(args.layer2_runs):
        raise ValueError("--layer1-runs and --layer2-runs must be supplied together")
    if args.layer1_runs and args.layer2_runs:
        l1_root, l2_root = args.layer1_runs.resolve(), args.layer2_runs.resolve()
        for layer, root in ((1, l1_root), (2, l2_root)):
            for model in models:
                for seed in seeds:
                    if not run_complete(locate_run(root, layer, model, seed)):
                        missing.append((layer, model, seed))
        if missing:
            raise FileNotFoundError(f"Explicit Layer-1/2 run trees are incomplete (first few): {missing[:8]}")
        training_source = "explicit_csv_trained_run_trees"
    else:
        for layer, root in ((1, l1_root), (2, l2_root)):
            for model in models:
                for seed in seeds:
                    if not run_complete(locate_run(root, layer, model, seed)):
                        missing.append((layer, model, seed))
        training_source = "reused_phase1_5_checkpoints_predictions"
        if missing:
            if args.skip_missing_training:
                raise FileNotFoundError(f"Missing trained outputs (first few): {missing[:8]}")
            l1_root, l2_root = launch_training(data_dir, out, models, seeds, args.epochs)
            training_source = "trained_missing_runs_in_isolated_output_tree"

    lengths = {"l1": csv_lengths(data_dir, 1), "l2": csv_lengths(data_dir, 2)}
    metric_rows, cm_rows, validation_rows = [], [], []
    for layer, root in ((1, l1_root), (2, l2_root)):
        for model in models:
            for seed in seeds:
                run_dir = locate_run(root, layer, model, seed)
                if not run_complete(run_dir):
                    raise FileNotFoundError(f"Incomplete model run: {run_dir}")
                record, cm_doc = metric_row(layer, model, seed, run_dir, lengths)
                metric_rows.append(record)
                cm_rows.append(cm_doc)
                validation_rows.append({"layer": layer, "model": model, "seed": seed,
                                        "run_dir": str(run_dir), **best_validation(run_dir)})

    # Validation-only model selection. The untouched test predictions are not
    # consulted to select model or seed. Each layer's selected run is reported
    # separately because the Layer-2 population is gated by Layer-1 predictions.
    selected = []
    for layer in (1, 2):
        candidates = [r for r in validation_rows if r["layer"] == layer and r["best_val_loss"] is not None]
        if candidates:
            winner = min(candidates, key=lambda r: r["best_val_loss"])
            test = next(r for r in metric_rows if r["layer"] == layer and r["model"] == winner["model"] and r["seed"] == winner["seed"])
            selected.append({**winner, "selection_rule": "minimum validation cross-entropy over completed model/seed runs",
                             "test_metrics_evaluated_once_after_selection": True,
                             "test_f1_macro": test["f1_macro"], "test_accuracy": test["accuracy"],
                             "test_rows": test["test_rows"]})
    out.mkdir(parents=True, exist_ok=True)
    fig_dir, table_dir, comparison_dir = out / "figures", out / "tables", out / "comparison"
    fig_dir.mkdir(parents=True, exist_ok=True)
    by_run = {(r["layer"], r["model"], r["seed"]): r for r in metric_rows}
    for row, doc in zip(metric_rows, cm_rows):
        row["cm"] = doc["matrix"]
        # Per-run vector figure and raw machine-readable matrix.
        class_names = ("DoH", "non-DoH") if doc["layer"] == 1 else ("Benign", "Malicious")
        svg = svg_matrix(doc["matrix"], f"Layer {doc['layer']} · {doc['model'].upper()} · seed {doc['seed']}", doc["test_rows"], class_names)
        (fig_dir / f"confusion_layer{doc['layer']}_{doc['model']}_seed{doc['seed']}.svg").write_text(svg, encoding="utf-8")
    for layer in (1, 2):
        for model in models:
            runs = [r for r in metric_rows if r["layer"] == layer and r["model"] == model]
            choice = min((r for r in validation_rows if r["layer"] == layer and r["model"] == model),
                         key=lambda r: r["best_val_loss"])
            run = next(r for r in runs if r["seed"] == choice["seed"])
            matrix = [[run["tn"], run["fp"]], [run["fn"], run["tp"]]]
            class_names = ("DoH", "non-DoH") if layer == 1 else ("Benign", "Malicious")
            figure_no = (layer-1)*5 + PAPER_FIGURE_ORDER[model]+1
            svg = svg_matrix(matrix, f"Figure {figure_no} · Layer {layer} · {model.upper()} · validation-selected seed {choice['seed']}",
                             run["test_rows"], class_names)
            (fig_dir / f"figure_{figure_no:02d}_layer{layer}_{model}.svg").write_text(svg, encoding="utf-8")
            (fig_dir / f"seeds_layer{layer}_{model}.svg").write_text(
                svg_seed_panel(runs, f"Layer {layer} · {model.upper()}"), encoding="utf-8")

    # Reference values are loaded only for comparison; none are inputs to
    # reproduced predictions, labels, metrics, sampling, or figure cells.
    refs = pd.read_csv(ROOT / "reported_results.csv").to_dict("records")
    aggregates = []
    for layer in (1, 2):
        for model in models:
            rr = [r for r in metric_rows if r["layer"] == layer and r["model"] == model]
            for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted"):
                vals = [x[key] for x in rr]
                aggregates.append({"layer": layer, "model": model, "metric": key,
                                   "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals)>1 else 0.0,
                                   "runs": len(vals), "test_rows_mean": float(np.mean([x["test_rows"] for x in rr]))})
    comparisons = []
    for agg in aggregates:
        if agg["metric"] not in ("precision_macro", "recall_macro", "f1_macro"):
            continue
        ref_metric = agg["metric"].replace("_macro", "")
        ref_phase = [r for r in refs if int(r["layer"]) == agg["layer"] and str(r["model"]).lower() == agg["model"]
                     and str(r["phase"]).lower() == "testing"]
        ref = float(ref_phase[0][ref_metric]) if ref_phase else None
        comparisons.append({"layer": agg["layer"], "model": agg["model"], "metric": ref_metric,
                            "reference_paper": ref, "reproduced_mean": agg["mean"], "reproduced_std": agg["std"],
                            "absolute_difference": abs(agg["mean"] - ref) if ref is not None else None,
                            "interpretation": "Different held-out rows/protocol; score delta is descriptive, not paired."})
    write_csv(table_dir / "metrics_by_run.csv", metric_rows)
    write_csv(table_dir / "confusion_matrices_by_run.csv", [
        {"layer": c["layer"], "model": c["model"], "seed": c["seed"], "TN": c["matrix"][0][0], "FP": c["matrix"][0][1],
         "FN": c["matrix"][1][0], "TP": c["matrix"][1][1], "test_rows": c["test_rows"]} for c in cm_rows])
    write_csv(table_dir / "metric_mean_std_by_model.csv", aggregates)
    write_csv(table_dir / "validation_model_selection.csv", validation_rows)
    write_csv(comparison_dir / "reference_vs_reproduced.csv", comparisons)
    write_csv(comparison_dir / "validation_selected_runs.csv", selected)

    # Reproduced Tables 1-11 come from source CSV counts and loaded Keras
    # checkpoints, never from the transcribed paper-reference tables.
    table1 = []
    for filename, class_id in L1_FILES.items():
        table1.append({"Dataset": "Layer 1", "Class": "DoH" if class_id == 0 else "nonDoH",
                       "CSV rows": lengths["l1"][filename]})
    for filename, class_id in L2_FILES.items():
        table1.append({"Dataset": "Layer 2", "Class": "Benign" if class_id == 0 else "Malicious",
                       "CSV rows": lengths["l2"][filename]})
    write_csv(table_dir / "table_01_reproduced.csv", table1)
    import tensorflow as tf
    arch_table_nums = {("fcn",1):2,("fcn",2):3,("lstm",1):4,("lstm",2):5,
                       ("bilstm",1):6,("bilstm",2):7,("gru",1):8,("gru",2):9,
                       ("deeprnn",1):10,("deeprnn",2):11}
    for layer, root in ((1, l1_root), (2, l2_root)):
        for model_name in models:
            choice = min((r for r in validation_rows if r["layer"] == layer and r["model"] == model_name),
                         key=lambda r: r["best_val_loss"])
            model_path = locate_run(root, layer, model_name, int(choice["seed"])) / "final.keras"
            keras_model = tf.keras.models.load_model(str(model_path))
            rows = [{"Layer (Type)": "Input (InputLayer)", "Output shape": str(keras_model.input_shape),
                     "Num. parameters": 0}]
            for keras_layer in keras_model.layers:
                rows.append({"Layer (Type)": f"{keras_layer.name} ({type(keras_layer).__name__})",
                             "Output shape": str(getattr(keras_layer, "output_shape", "")),
                             "Num. parameters": int(keras_layer.count_params())})
            n = arch_table_nums[(model_name, layer)]
            write_csv(table_dir / f"table_{n:02d}_reproduced.csv", rows)
            del keras_model

    # Article-shaped Tables 12-15: actual train metrics are taken from the
    # trainer's stored train predictions/metrics, while test rows above are
    # recomputed from the CSV-verified prediction files.
    train_rows = []
    from preprocess import read_layer
    for layer, root in ((1, l1_root), (2, l2_root)):
        prepared = read_layer(data_dir, layer, "table28")
        for model in models:
            choices = [r for r in validation_rows if r["layer"] == layer and r["model"] == model and r["best_val_loss"] is not None]
            if not choices:
                continue
            chosen = min(choices, key=lambda r: r["best_val_loss"])
            seed = int(chosen["seed"])
            d = locate_run(root, layer, model, seed)
            train_rows.append({"layer": layer, "model": model, "seed": seed,
                               "validation_loss_for_selection": chosen["best_val_loss"],
                               **training_metrics_from_checkpoint(layer, d, seed, data_dir, prepared)})
        del prepared
    write_csv(table_dir / "training_metrics_by_run.csv", train_rows)
    for table_num, layer, phase in ((12,1,"training"),(13,1,"testing"),(14,2,"training"),(15,2,"testing")):
        source = train_rows if phase == "training" else metric_rows
        subset = [r for r in source if r["layer"] == layer]
        table = []
        for model in models:
            model_rows = [r for r in subset if r["model"] == model]
            chosen_seeds = ",".join(str(r["seed"]) for r in model_rows)
            item = {"Model": model.upper(), "Runs": len(model_rows), "Validation_selected_seed": chosen_seeds}
            for metric in ("precision_macro", "recall_macro", "f1_macro"):
                values = [float(r[metric]) for r in model_rows if r.get(metric) is not None]
                spread = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                item[metric] = f"{np.mean(values):.4f} ± {spread:.4f}" if values else "not available in saved run"
            if phase == "testing":
                item["test_N_mean"] = f"{np.mean([r['test_rows'] for r in model_rows]):.1f}"
            table.append(item)
        write_csv(table_dir / f"table_{table_num:02d}_reproduced.csv", table)

    manifest = {
        "pipeline": "DT027 CSV -> preprocessing/trained models -> predictions -> computed results",
        "data_dir": str(data_dir), "output_dir": str(out), "input_csv_sha256": {p.name: sha256(p) for p in [data_dir / n for n in list(L1_FILES)+list(L2_FILES)]},
        "training_artifacts": training_source, "requested_models": models, "requested_seeds": seeds,
        "training_missing_runs": [list(x) for x in missing],
        "prediction_labels_revalidated_from_source_csv": True,
        "test_metric_calculation": "scikit-learn metrics from y_pred and class labels recovered from source filename+row index; saved y_true cross-checked",
        "validation_selection": "minimum validation loss from training history; the saved final-epoch checkpoint is evaluated; test metrics never select model/seed",
        "test_partitions_mutated_or_resampled": False,
        "paper_reference_values_used_for_training_or_reproduced_metrics": False,
        "results": {"run_count": len(metric_rows), "figures_summary": 2*len(models), "individual_confusion_figures": len(cm_rows),
                    "validation_selected_runs": len(selected), "all_csv_truth_verified": all(x["csv_truth_verified"] for x in metric_rows)},
        "notes": ["Layer 1 evaluates the held-out rows saved by each trained run.",
                  "Layer 2 evaluates the held-out, exact-join test rows saved by the test-only cascade run.",
                  "Reference-vs-reproduced comparisons are descriptive because the project and paper test identities are not known to match.",
                  "The preserved reference_data/reference_figures/reference_tables tree is outside this pipeline output and is unchanged."]
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = ["# DT027 executable experiment results", "",
              "This report is generated from the saved trained-model predictions, with each prediction label checked against the source CSV row. Metrics and confusion matrices are recomputed at pipeline runtime.", "",
              f"- Runs summarized: **{len(metric_rows)}** ({len(models)} models × {len(seeds)} seeds × 2 layers).",
              f"- CSV labels verified: **{sum(x['csv_truth_verified'] for x in metric_rows)}/{len(metric_rows)} runs**.",
              f"- Training artifact source: `{training_source}`.",
              "- Test sets were kept unchanged; no seeds were chosen using test scores.", "",
              "## Validation-selected runs", "",
              "Selection uses the minimum validation cross-entropy recorded in each run's training history; training tables evaluate only fit rows (validation rows excluded). The available Phase 1–5 checkpoints contain final-epoch weights, so the best validation epoch is used to rank runs, not to restore an earlier weight snapshot. Test metrics are reported only after the validation ranking is fixed.", ""]
    for row in selected:
        report.append(f"- Layer {row['layer']}: **{row['model'].upper()} seed {row['seed']}**, validation loss {row['best_val_loss']:.6f}, test F1-macro {row['test_f1_macro']:.5f} on N={row['test_rows']:,}.")
    report += ["", "## Files", "", "- `tables/table_01_reproduced.csv` through `table_11_reproduced.csv`: CSV counts and architecture extracted from selected checkpoints.",
               "- `tables/metrics_by_run.csv`: recomputed accuracy, precision, recall, F1 and confusion cells for each run.",
               "- `tables/table_12_reproduced.csv` through `table_15_reproduced.csv`: paper-shaped summaries; training metrics use the validation-selected seed for each model, testing metrics summarize all requested seeds.",
               "- `tables/validation_model_selection.csv`: validation loss and epoch used for model ranking.",
               "- `figures/figure_01_...svg` through `figure_10_...svg`: one article-shaped confusion matrix per task, using its validation-selected seed.",
               "- `figures/confusion_...svg` and `seeds_...svg`: individual run matrices and all-seed panels.",
               "- `comparison/reference_vs_reproduced.csv`: reference metrics and absolute differences, without using reference values as experiment inputs.",
               "- `run_manifest.json`: CSV hashes, run provenance and protocol assertions.", ""]
    (out / "FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Completed DT027 pipeline: {len(metric_rows)} runs; {len(cm_rows)} verified confusion matrices; outputs: {out}")


if __name__ == "__main__":
    main()
