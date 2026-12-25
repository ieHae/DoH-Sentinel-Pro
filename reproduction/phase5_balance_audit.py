"""Count-only analysis of the 2023 RNN balanced-test hypothesis.

It forms a deterministic, no-replacement balanced *evaluation view* from saved
Layer-1 held-out predictions, then reports what a fresh Layer-2 80/20 split can
and cannot produce. It never changes saved predictions or trains on test rows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--runs-dir", type=Path, default=Path("output/runs_full"))
    ap.add_argument("--phase4-dir", type=Path, default=Path("output/phase4/paper_test_only_resplit_tf241"))
    ap.add_argument("--data-dir", type=Path, default=Path("../CSVs/CSVs/Total_CSVs"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/phase5/audits"))
    ap.add_argument("--reference-l2-test-per-class", type=int, default=1950)
    args = ap.parse_args()
    project = args.project_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    data_dir = args.data_dir if args.data_dir.is_absolute() else (project / args.data_dir).resolve()
    l1_path = data_dir / "l1-doh.csv"
    l2_files = [("l2-benign.csv", 0), ("l2-malicious.csv", 1)]
    raw_cols = [c for c in pd.read_csv(l1_path, nrows=0).columns if c != "Label"]
    l1raw = pd.read_csv(l1_path, low_memory=False, usecols=raw_cols)
    l1hash = pd.util.hash_pandas_object(l1raw, index=False).to_numpy(dtype=np.uint64)
    l2frames, l2labels = [], []
    for filename, label in l2_files:
        raw = pd.read_csv(data_dir / filename, low_memory=False, usecols=raw_cols)
        l2frames.append(raw)
        l2labels.extend([label] * len(raw))
    l2raw = pd.concat(l2frames, ignore_index=True)
    l2hash = pd.util.hash_pandas_object(l2raw, index=False).to_numpy(dtype=np.uint64)
    h_to_label = {}
    for h, label in zip(l2hash, l2labels):
        if int(h) in h_to_label:
            raise ValueError(f"duplicate exact 34-predictor hash in Layer 2: {h}")
        h_to_label[int(h)] = label
    if len(set(map(int, l1hash))) != len(l1hash):
        raise ValueError("duplicate L1 DoH 34-predictor hash")

    rows = []
    tf241_source = "python38_portable" in str(args.runs_dir) or "layer1_tf241" in str(args.runs_dir)
    view_root = out / ("balanced_l1_test_views_tf241" if tf241_source else "balanced_l1_test_views")
    for model in ("lstm", "bilstm", "gru", "deeprnn"):
        model_root = args.runs_dir / "layer1" / model
        if not model_root.exists():
            model_root = args.runs_dir / model
        for metrics_path in sorted(model_root.glob("seed_*/metrics.json")):
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            seed = int(m["seed"])
            run_dir = metrics_path.parent
            pred = pd.read_csv(run_dir / "predictions.csv")
            # Class 0 is DoH; class 1 is Non-DoH in Layer 1.
            idx0 = np.flatnonzero(pred.y_true.to_numpy() == 0)
            idx1 = np.flatnonzero(pred.y_true.to_numpy() == 1)
            n = min(len(idx0), len(idx1))
            rng = np.random.default_rng(seed + 700_000)
            keep1 = rng.choice(idx1, n, replace=False)
            balanced = np.concatenate([idx0, keep1])
            rng.shuffle(balanced)
            view = pred.iloc[balanced]
            cm = pd.crosstab(view.y_true, view.y_pred).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
            view_dir = view_root / model
            view_dir.mkdir(parents=True, exist_ok=True)
            view_path = view_dir / f"seed_{seed}.csv.gz"
            view.assign(source_model=model, source_seed=seed,
                        source_tensorflow=m.get("tensorflow", m.get("runtime_versions", {}).get("tensorflow")),
                        evaluation_view="balanced_L1_test_no_replacement").to_csv(
                            view_path, index=False, compression="gzip")
            balanced_report = classification_report(view.y_true, view.y_pred, labels=[0, 1],
                                                    output_dict=True, zero_division=0)

            # L2 CSV rows exist only for true DoH. Exact full-predictor matching
            # means false-positive Non-DoH predictions cannot become L2 records.
            doh_source = pred.row_id.astype(str).str.startswith("l1-doh.csv:").to_numpy()
            gate = (pred.y_pred.to_numpy() == 0) & doh_source
            src_idx = pred.loc[gate, "row_id"].astype(str).str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy()
            gated_hashes = l1hash[src_idx]
            joined_labels = [h_to_label.get(int(h)) for h in gated_hashes]
            if any(label is None for label in joined_labels):
                raise ValueError(f"unmatched predicted-DoH L1 rows for {model} seed {seed}")
            joined_labels = np.asarray(joined_labels, dtype=np.int8)
            b_n, m_n = int((joined_labels == 0).sum()), int((joined_labels == 1).sum())
            # Feasibility after 80/20 split: test support is roughly 20% of
            # each candidate class. This count is exact for the seed's split.
            if b_n and m_n:
                tr, te = train_test_split(np.arange(len(joined_labels)), test_size=.2, random_state=seed,
                                          stratify=joined_labels)
                test0, test1 = int((joined_labels[te] == 0).sum()), int((joined_labels[te] == 1).sum())
                natural_test = test0 + test1
                balanced_test_per_class_max = min(test0, test1)
            else:
                test0 = test1 = natural_test = balanced_test_per_class_max = 0
            required_candidate_per_class = math.ceil(args.reference_l2_test_per_class / .2)
            phase4_metrics = args.phase4_dir / model / f"seed_{seed}" / "metrics.json"
            p4 = json.loads(phase4_metrics.read_text(encoding="utf-8")) if phase4_metrics.exists() else {}
            rows.append({
                "model": model, "seed": seed,
                "l1_runtime": m.get("tensorflow", m.get("runtime_versions", {}).get("tensorflow")),
                "l1_full_test_n": len(pred),
                "l1_full_test_support_doh": len(idx0), "l1_full_test_support_nondoh": len(idx1),
                "balanced_l1_test_n_without_replacement": 2 * n,
                "balanced_l1_test_support_each_class": n,
                "balanced_l1_confusion_matrix_0_1": json.dumps(cm.tolist()),
                "balanced_l1_accuracy": float((cm[0, 0] + cm[1, 1]) / cm.sum()),
                "balanced_l1_macro_f1": float((balanced_report["0"]["f1-score"] + balanced_report["1"]["f1-score"]) / 2),
                "balanced_l1_classification_report": json.dumps(balanced_report),
                "balanced_l1_view_manifest": str(view_path),
                "balanced_l1_test_doh_predictions": int((view.y_pred == 0).sum()),
                "balanced_l1_test_nondoh_false_positives": int(((view.y_true == 1) & (view.y_pred == 0)).sum()),
                "l2_test_only_gate_candidate_benign": b_n,
                "l2_test_only_gate_candidate_malicious": m_n,
                "l2_natural_80_20_test_benign": test0,
                "l2_natural_80_20_test_malicious": test1,
                "l2_test_balanced_without_replacement_max_n": 2 * balanced_test_per_class_max,
                "reference_l2_test_support_each_class": args.reference_l2_test_per_class,
                "reference_support_exceeds_test_only_cap": balanced_test_per_class_max < args.reference_l2_test_per_class,
                "candidate_rows_per_class_needed_for_1950_test_at_20pct": required_candidate_per_class,
                "benign_candidate_shortfall_vs_required": max(0, required_candidate_per_class - b_n),
                "phase4_metrics_path": str(phase4_metrics) if phase4_metrics.exists() else "",
                "phase4_l2_test_n": int(p4.get("confusion_matrix_total", 0)) if p4 else 0,
            })
    output_name = "2023_rnn_test_balance_feasibility_tf241.csv" if tf241_source else "2023_rnn_test_balance_feasibility.csv"
    pd.DataFrame(rows).to_csv(out / output_name, index=False)
    print(f"Wrote {len(rows)} RNN seed audits to {out / output_name}")


if __name__ == "__main__":
    main()
