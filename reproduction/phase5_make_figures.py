"""Render Phase-5 confusion matrices as dependency-free, auditable SVGs."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd


def color(value: float, maximum: float) -> str:
    t = 0.0 if maximum <= 0 else max(0.0, min(1.0, value / maximum))
    start = (239, 246, 252)
    end = (8, 48, 107)
    rgb = tuple(round(a + (b - a) * t) for a, b in zip(start, end))
    return "#%02x%02x%02x" % rgb


def render(matrix: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    width, height = 820, 650
    x0, y0, cell, gap = 210, 155, 190, 8
    maximum = float(matrix.max()) if matrix.size else 0.0
    total = int(matrix.sum())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202124}.title{font-size:22px;font-weight:600}.axis{font-size:17px}.tick{font-size:16px}.cell{font-size:23px;font-weight:600}.pct{font-size:15px}</style>',
        f'<text class="title" x="410" y="52" text-anchor="middle">{html.escape(title)}</text>',
        '<text class="axis" x="400" y="115" text-anchor="middle">Predicted</text>',
        '<text class="axis" x="60" y="355" text-anchor="middle" transform="rotate(-90 60 355)">Actual</text>',
    ]
    for j, label in enumerate(labels):
        parts.append(f'<text class="tick" x="{x0+j*cell+cell/2}" y="140" text-anchor="middle">{html.escape(label)}</text>')
        parts.append(f'<text class="tick" x="{x0-14}" y="{y0+j*cell+cell/2+6}" text-anchor="end">{html.escape(label)}</text>')
    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            xx, yy = x0 + j * cell, y0 + i * cell
            fill = color(value, maximum)
            ink = "#ffffff" if value > maximum * 0.52 else "#17212b"
            pct = 100.0 * value / total if total else 0.0
            parts.append(f'<rect x="{xx}" y="{yy}" width="{cell-gap}" height="{cell-gap}" rx="3" fill="{fill}" stroke="#ffffff" stroke-width="2"/>')
            parts.append(f'<text class="cell" x="{xx+(cell-gap)/2}" y="{yy+82}" text-anchor="middle" style="fill:{ink}">{value:,}</text>')
            parts.append(f'<text class="pct" x="{xx+(cell-gap)/2}" y="{yy+111}" text-anchor="middle" style="fill:{ink}">{pct:.2f}% of test</text>')
    parts.append(f'<text class="tick" x="410" y="590" text-anchor="middle">N = {total:,}</text>')
    bx, by, bw, bh = 680, y0, 20, cell * 2 - gap
    for k in range(100):
        v = maximum * (1.0 - k / 99.0)
        parts.append(f'<rect x="{bx}" y="{by+k*bh/100:.2f}" width="{bw}" height="{bh/100+1:.2f}" fill="{color(v, maximum)}"/>')
    parts.append(f'<text class="tick" x="{bx+30}" y="{by+12}">{maximum:,.0f}</text>')
    parts.append(f'<text class="tick" x="{bx+30}" y="{by+bh}">0</text>')
    parts.append('<text class="tick" x="690" y="560" text-anchor="middle" transform="rotate(-90 690 560)">Samples</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def cm_from_predictions(path: Path) -> np.ndarray:
    pred = pd.read_csv(path)
    return pd.crosstab(pd.Categorical(pred.y_true, categories=[0, 1]),
                       pd.Categorical(pred.y_pred, categories=[0, 1]), dropna=False).to_numpy()


def main() -> None:
    root = Path("output/phase5")
    out = root / "reproduced/figures"
    count = 0
    branches = ((root / "layer1_tf241", ["DoH", "non-DoH"], "Layer 1"),
                (root / "paper_test_only_tf241", ["Benign", "Malicious"], "Layer 2"))
    for branch, labels, layer in branches:
        for pred in sorted(branch.glob("*/seed_*/predictions.csv")):
            model, seed = pred.parts[-3], pred.parts[-2].replace("seed_", "")
            run_label = "natural holdout" if layer == "Layer 1" else "exact-join test-only"
            stem = f"phase5_{layer.lower().replace(' ', '')}_{model}_seed{seed}_confusion"
            render(cm_from_predictions(pred), labels,
                   f"Phase 5 TF2.4.1 {layer}: {model}, seed {seed} ({run_label})",
                   out / f"{stem}.svg")
            count += 1
    print(f"Rendered {count} Phase 5 confusion matrix SVGs under {out}")


if __name__ == "__main__":
    main()
