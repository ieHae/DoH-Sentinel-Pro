"""Build Phase 5 metric, seed-summary, and reference comparisons from run artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    project = Path(".")
    out = project / "output/phase5/comparison"
    out.mkdir(parents=True, exist_ok=True)
    reference_root = project / "output/phase4"
    cm_ref = pd.read_csv(reference_root / "2023_reference_confusions.csv")
    metric_ref = pd.read_csv(reference_root / "2023_reference_metrics.csv")

    balance_path = project / "output/phase5/audits/2023_rnn_test_balance_feasibility_tf241.csv"
    balanced = pd.read_csv(balance_path) if balance_path.exists() else pd.DataFrame()
    balanced_lookup = {(r.model, int(r.seed)): r for r in balanced.itertuples()} if len(balanced) else {}

    l1_rows, l2_rows = [], []
    for p in sorted((project / "output/phase5/layer1_tf241").glob("*/seed_*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        model, seed = m["model"], int(m["seed"])
        ref = cm_ref[(cm_ref.model == model) & (cm_ref.layer == 1)].iloc[0]
        ref_metric = metric_ref.query("model == @model and layer == 1 and split == 'test'").iloc[0]
        ref_n = (int(ref.cell_total) if pd.notna(ref.cell_total) and bool(ref.cell_total_matches_stated_total)
                 else int(ref.paper_stated_total))
        row = {
            "model": model, "seed": seed, "branch": "phase5_tf241_layer1_natural_holdout",
            "runtime": m.get("runtime_versions", {}).get("tensorflow"),
            "reference_test_n": ref_n, "reproduced_test_n": m["test_rows"],
            "test_n_difference": int(m["test_rows"]) - ref_n,
            "reference_f1_macro": float(ref_metric.f1), "reproduced_f1_macro": m["f1_macro"],
            "f1_macro_difference": m["f1_macro"] - float(ref_metric.f1),
            "reference_cm": json.dumps([[ref.actual0_pred0, ref.actual0_pred1], [ref.actual1_pred0, ref.actual1_pred1]]),
            "reproduced_cm": json.dumps(m["test_confusion_matrix_0_1"]),
            "test_class_counts": json.dumps(m["test_class_counts"]),
            "final_model_sha256": m.get("checkpoint_sha256"),
            "prediction_sha256": m.get("prediction_sha256"), "run_path": str(p.parent),
        }
        if (model, seed) in balanced_lookup:
            b = balanced_lookup[(model, seed)]
            row.update({
                "balanced_reference_test_n": ref_n if model != "fcn" else None,
                "balanced_reproduced_test_n": int(b.balanced_l1_test_n_without_replacement),
                "balanced_reference_f1_macro": float(ref_metric.f1),
                "balanced_reproduced_f1_macro": float(b.balanced_l1_macro_f1),
                "balanced_cm": b.balanced_l1_confusion_matrix_0_1,
            })
        l1_rows.append(row)

    l2_root = project / "output/phase5/paper_test_only_tf241"
    for p in sorted(l2_root.glob("*/seed_*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        model, seed = m["model"], int(m["seed"])
        ref = cm_ref[(cm_ref.model == model) & (cm_ref.layer == 2)].iloc[0]
        ref_metric = metric_ref.query("model == @model and layer == 2 and split == 'test'").iloc[0]
        ref_n = (int(ref.cell_total) if pd.notna(ref.cell_total) and bool(ref.cell_total_matches_stated_total)
                 else int(ref.paper_stated_total))
        l2_rows.append({
            "model": model, "seed": seed, "branch": "phase5_tf241_exact_join_test_only",
            "runtime": m.get("runtime_versions", {}).get("tensorflow"),
            "reference_test_n": ref_n, "reproduced_test_n": m["confusion_matrix_total"],
            "test_n_difference": int(m["confusion_matrix_total"]) - ref_n,
            "reference_f1_macro": float(ref_metric.f1), "reproduced_f1_macro": m["f1_macro"],
            "f1_macro_difference": m["f1_macro"] - float(ref_metric.f1),
            "reference_cm": json.dumps([[ref.actual0_pred0, ref.actual0_pred1], [ref.actual1_pred0, ref.actual1_pred1]])
                if pd.notna(ref.actual0_pred0) else "",
            "reproduced_cm": json.dumps(m["confusion_matrix_0_1"]),
            "candidate_class_counts": json.dumps(m["layer2_candidate_class_counts"]),
            "test_class_counts": json.dumps(m["layer2_test_class_counts"]),
            "fit_class_counts_after_resampling": json.dumps(m["layer2_fit_class_counts_after_resampling"]),
            "runtime_versions": json.dumps(m["runtime_versions"]), "run_path": str(p.parent),
        })

    l1 = pd.DataFrame(l1_rows)
    l2 = pd.DataFrame(l2_rows)
    l1.to_csv(out / "phase5_layer1_reference_comparison.csv", index=False)
    l2.to_csv(out / "phase5_layer2_reference_comparison.csv", index=False)
    if len(l1):
        l1.groupby("model").agg(
            seeds=("seed", "count"), test_n_mean=("reproduced_test_n", "mean"),
            test_n_std=("reproduced_test_n", "std"), f1_mean=("reproduced_f1_macro", "mean"),
            f1_std=("reproduced_f1_macro", "std"),
        ).reset_index().to_csv(out / "phase5_layer1_seed_summary.csv", index=False)
    if len(l2):
        l2.groupby("model").agg(
            seeds=("seed", "count"), test_n_mean=("reproduced_test_n", "mean"),
            test_n_std=("reproduced_test_n", "std"), f1_mean=("reproduced_f1_macro", "mean"),
            f1_std=("reproduced_f1_macro", "std"),
        ).reset_index().to_csv(out / "phase5_layer2_seed_summary.csv", index=False)
    print(f"Wrote Phase 5 comparisons: L1 runs={len(l1)}, L2 runs={len(l2)} in {out}")


if __name__ == "__main__":
    main()
