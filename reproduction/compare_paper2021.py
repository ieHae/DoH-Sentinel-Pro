"""Build separate 2021 reference comparisons for Phase 5 and legacy runs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def compare_branch(base: Path, branch: str, refs: pd.DataFrame) -> list[dict]:
    rows = []
    for path in sorted((base / branch).glob("layer*/*/seed_*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        ref = refs[(refs.model == metrics["model"]) & (refs.layer == metrics["layer"])].iloc[0]
        cm = metrics["confusion_matrix_0_1"]
        total = int(sum(map(sum, cm)))
        accuracy = float(metrics["test_accuracy"])
        rows.append({
            "year": 2021, "model": metrics["model"], "layer": metrics["layer"],
            "seed": metrics["seed"], "branch": branch,
            "runtime_versions": metrics.get("runtime_versions"),
            "reference_total": int(ref.total), "reproduced_total": total,
            "total_difference": total - int(ref.total),
            "reference_accuracy_from_cm": float(ref.test_accuracy_from_cm),
            "reproduced_test_accuracy": accuracy,
            "accuracy_difference": accuracy - float(ref.test_accuracy_from_cm),
            "reference_cm": [[int(ref.actual0_pred0), int(ref.actual0_pred1)],
                             [int(ref.actual1_pred0), int(ref.actual1_pred1)]],
            "reproduced_cm": cm, "run_path": str(path.parent),
        })
    return rows


def main():
    phase4 = Path("output/phase4")
    phase5 = Path("output/phase5")
    refs = pd.read_csv(phase4 / "author_reference_confusions.csv")
    phase5_rows = compare_branch(phase5, "paper2021_lstm_l1_tf241", refs)
    legacy_rows = []
    for branch in ("paper2021_tf241", "paper2021_tf241_external_dropout",
                   "paper2021_l1_bilstm_tf241"):
        legacy_rows.extend(compare_branch(phase4, branch, refs))

    out_dir = phase5 / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "paper2021_reference_comparison.json": phase5_rows,
        "paper2021_legacy_comparison.json": legacy_rows,
    }
    for name, rows in outputs.items():
        path = out_dir / name
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {path} ({len(rows)} runs)")

if __name__=='__main__':main()
