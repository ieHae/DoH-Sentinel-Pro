"""Render published confusion matrices where exact cells are stated, plus actual-run figures."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def render_cm(mat, labels, title, stem, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    threshold = float(np.max(mat)) / 2 if np.size(mat) else 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{int(mat[i,j]):,}", ha="center", va="center",
                    color="white" if mat[i,j] > threshold else "black", fontsize=11)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.set_title(title)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("output/figures"))
    ap.add_argument("--runs-dir", type=Path, default=Path("output/runs"))
    ap.add_argument("--phase5-dir", type=Path, default=Path("output/phase5"))
    args = ap.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    refs = pd.read_csv("reported_confusion_matrices.csv")
    # Replot only the exact cell counts explicitly recoverable from article text.
    for _, r in refs.iterrows():
        vals = [r[c] for c in ("class0_to_0", "class0_to_1", "class1_to_0", "class1_to_1")]
        if any(pd.isna(v) for v in vals):
            continue
        matrix = np.array(vals, dtype=int).reshape(2, 2)
        render_cm(matrix, [r.class0_name, r.class1_name],
                  f"{r.figure_id} — reported {r.model}, layer {r.layer}",
                  f"reported_{r.figure_id.lower()}", args.output_dir)
    for path in args.runs_dir.glob("layer*/**/seed_*/predictions.csv"):
        pred = pd.read_csv(path)
        labels = [0, 1]
        cm = pd.crosstab(pd.Categorical(pred.y_true, categories=labels),
                         pd.Categorical(pred.y_pred, categories=labels), dropna=False).to_numpy()
        parts = path.parts
        layer = parts[-4].replace("layer", "")
        model = parts[-3]
        seed = parts[-2].replace("seed_", "")
        labels = ["DoH", "nonDoH"] if layer == "1" else ["Benign", "Malicious"]
        render_cm(cm, labels,
                  f"Actual experiment: layer {layer}, {model}, seed {seed}",
                  f"actual_layer{layer}_{model}_seed{seed}", args.output_dir)
    phase5_l1 = args.phase5_dir / "layer1_tf241"
    for path in phase5_l1.glob("*/seed_*/predictions.csv"):
        pred = pd.read_csv(path)
        cm = pd.crosstab(pd.Categorical(pred.y_true, categories=[0, 1]),
                         pd.Categorical(pred.y_pred, categories=[0, 1]), dropna=False).to_numpy()
        model, seed = path.parts[-3], path.parts[-2].replace("seed_", "")
        render_cm(cm, ["DoH", "nonDoH"],
                  f"Phase 5 TF2.4.1 natural test: {model}, seed {seed}",
                  f"phase5_layer1_{model}_seed{seed}", args.output_dir)
    phase5_l2 = args.phase5_dir / "paper_test_only_tf241"
    for path in phase5_l2.glob("*/seed_*/predictions.csv"):
        pred = pd.read_csv(path)
        cm = pd.crosstab(pd.Categorical(pred.y_true, categories=[0, 1]),
                         pd.Categorical(pred.y_pred, categories=[0, 1]), dropna=False).to_numpy()
        model, seed = path.parts[-3], path.parts[-2].replace("seed_", "")
        render_cm(cm, ["Benign", "Malicious"],
                  f"Phase 5 TF2.4.1 exact-join test-only: {model}, seed {seed}",
                  f"phase5_layer2_{model}_seed{seed}", args.output_dir)
    print(f"Figures saved under {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()
