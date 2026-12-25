"""Measure the effect of downsampling each held-out test set to equal class counts.

This is a sensitivity analysis over saved predictions. It does not retrain or
change any model, and it must not be confused with the paper's unknown protocol.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

def metrics(y: np.ndarray, pred: np.ndarray, prefix: str) -> dict:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        f"{prefix}rows": int(len(y)),
        f"{prefix}class0": int((y == 0).sum()),
        f"{prefix}class1": int((y == 1).sum()),
        f"{prefix}accuracy": accuracy_score(y, pred),
        f"{prefix}precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        f"{prefix}recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        f"{prefix}f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        f"{prefix}precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        f"{prefix}cm_00": int(cm[0, 0]), f"{prefix}cm_01": int(cm[0, 1]),
        f"{prefix}cm_10": int(cm[1, 0]), f"{prefix}cm_11": int(cm[1, 1]),
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("output/runs_full"))
    ap.add_argument("--output", type=Path, default=Path("output/test_balance_sensitivity.csv"))
    args = ap.parse_args()
    rows = []
    for pred_path in sorted(args.runs_dir.glob("layer*/**/seed_*/predictions.csv")):
        parts = pred_path.parts
        layer = int(next(p[5:] for p in parts if p.startswith("layer")))
        model = pred_path.parent.parent.name
        seed = int(pred_path.parent.name.split("_")[-1])
        d = pd.read_csv(pred_path)
        y = d.y_true.to_numpy(dtype=int); pred = d.y_pred.to_numpy(dtype=int)
        row = {"layer": layer, "model": model, "seed": seed,
               "protocol": "test_only_majority_downsampled_no_retraining"}
        row.update(metrics(y, pred, "natural_"))
        n = min(int((y == 0).sum()), int((y == 1).sum()))
        rng = np.random.default_rng(seed)
        selected = np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=False) for c in (0, 1)])
        selected.sort()
        row.update(metrics(y[selected], pred[selected], "balanced_"))
        rows.append(row)
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} paired test protocol comparisons to {args.output}")

if __name__ == "__main__":
    main()
