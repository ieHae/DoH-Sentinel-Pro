"""Copy already-built Phase 1-4 artifacts into a Phase 5 delivery bundle.

The source artifacts are preserved. The bundle keeps published references,
actual model outputs, and comparisons in separate trees.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("output/phase5"))
    a = ap.parse_args()
    root, out = a.project_dir, a.out_dir
    paths = [out / name for name in ("reference/figures", "reference/tables",
                                     "reproduced/figures", "reproduced/tables",
                                     "comparison/figures", "comparison/tables")]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    copies = []

    def add(patterns, destination):
        for pattern in patterns:
            for src in sorted(root.glob(pattern)):
                if not src.is_file():
                    continue
                dest = destination / src.name
                if src.resolve() == dest.resolve():
                    continue
                shutil.copy2(src, dest)
                copies.append({"kind": str(destination.relative_to(out)), "source": str(src.relative_to(root)),
                               "output": str(dest.relative_to(out)), "bytes": dest.stat().st_size,
                               "sha256": sha256(dest)})

    def add_tree(patterns, destination, allowed_names):
        source_root = root / "output/phase5"
        for pattern in patterns:
            for src in sorted(root.glob(pattern)):
                if not src.is_file() or src.name not in allowed_names:
                    continue
                # A live latest.h5 is replaced after every epoch. Include it
                # in the delivery bundle only when that run has final metrics;
                # in-progress checkpoints stay in the source experiment tree.
                if src.name == "latest.h5" and not (src.parent / "metrics.json").exists():
                    continue
                dest = destination / src.relative_to(source_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                copies.append({"kind": str(destination.relative_to(out)), "source": str(src.relative_to(root)),
                               "output": str(dest.relative_to(out)), "bytes": dest.stat().st_size,
                               "sha256": sha256(dest)})

    add(["output/phase3/figures/paper_reported_figure*.png",
         "output/phase3/figures/paper_reported_figure*.svg",
         "output/phase3/figures/paper_reference_figure*_cells_unavailable.png",
         "output/phase3/figures/paper_reference_figure*_cells_unavailable.svg",
         "output/figures/paper_reported_figure*.png", "output/figures/paper_reported_figure*.svg",
         "output/figures/paper_reference_figure*_cells_unavailable.png",
         "output/figures/paper_reference_figure*_cells_unavailable.svg"], out / "reference/figures")
    add(["output/phase3/tables/table1_dataset_counts_reconciliation.csv",
         "output/phase3/tables/tables2_11_architecture_26_feature.csv",
         "output/phase3/tables/tables2_11_architecture_28_feature.csv",
         "output/phase3/tables/tables12_15_paper_reference.csv",
         "output/phase4/2023_reference_confusions.csv",
         "output/phase4/2023_reference_metrics.csv",
         "output/phase4/author_reference_confusions.csv",
         "output/phase4/method_comparison_2021_2023.csv",
         "output/phase4/model_summaries_tf241/architecture_audit.csv"], out / "reference/tables")

    add(["output/figures/actual_layer1_*.png", "output/figures/actual_layer1_*.svg",
         "output/figures/actual_layer2_*.png", "output/figures/actual_layer2_*.svg",
         "output/phase3/figures/reproduced_phase3_layer2_*.png",
         "output/phase3/figures/reproduced_phase3_layer2_*.svg",
         "output/phase5/reproduced/figures/*.svg"], out / "reproduced/figures")
    add(["output/phase3/tables/phase3_layer2_run_metrics.csv",
         "output/phase3/tables/phase3_layer2_mean_std.csv",
         "output/phase3/tables/phase3_layer2_mean_confusion_cells.csv",
         "output/phase3/tables/feature_26_vs_28_selected_models_by_seed.csv",
         "output/phase3/tables/feature_26_vs_28_selected_models_summary.csv"], out / "reproduced/tables")

    add(["output/figures/comparison_layer2_*.png", "output/figures/comparison_layer2_*.svg",
         "output/figures/feature_comparison_*.png", "output/figures/feature_comparison_*.svg"], out / "comparison/figures")
    add(["output/phase3/tables/paper_table12_15_comparison_phase1_phase3.csv",
         "output/phase3/tables/stage1_stage2_stage3_protocol_comparison.csv",
         "output/phase4/comparison_2021.json", "output/phase4/comparison_2023_test_only.json",
         "output/phase4/model_summaries_tf241/*_summary.txt",
         "output/phase5/comparison/*.json",
         "output/phase5/comparison/*.csv",
         "output/phase5/audits/*.csv", "output/phase5/audits/*.json"], out / "comparison/tables")

    add_tree(["output/phase5/layer1_tf241/**/*.json", "output/phase5/layer1_tf241/**/*.csv",
              "output/phase5/layer1_tf241/**/*.txt", "output/phase5/layer1_tf241/**/*.keras",
              "output/phase5/layer1_tf241/**/*.h5",
              "output/phase5/paper2021_lstm_l1_tf241/**/*.json",
              "output/phase5/paper2021_lstm_l1_tf241/**/*.csv",
              "output/phase5/paper2021_lstm_l1_tf241/**/*.txt",
              "output/phase5/paper_test_only_tf241/**/*.json",
              "output/phase5/paper_test_only_tf241/**/*.csv",
              "output/phase5/paper_test_only_tf241/**/*.txt",
              "output/phase5/paper_test_only_tf241/**/*.keras",
              "output/phase5/paper_test_only_tf241/**/*.h5"], out / "reproduced",
             {"metrics.json", "metrics.csv", "predictions.csv", "confusion_matrix.csv",
              "preprocessing.json", "model_summary.txt", "final.keras", "latest.h5",
              "summary.json", "epoch_log.csv", "training_log.csv", "aligned_test_only_manifest.csv.gz"})

    import pandas as pd
    pd.DataFrame(copies).to_csv(out / "artifact_manifest.csv", index=False)
    readme = """# Phase 5 artifact bundle\n\n- `reference/`: figures and tables transcribed from published values. Figures 8 and 10 remain marked unavailable where the published cells could not be read.\n- `reproduced/`: saved project predictions and run summaries; source paths and hashes are in `artifact_manifest.csv`.\n- `comparison/`: side-by-side metrics, Phase 4 comparisons, and Phase 5 audits.\n\nThis bundle copies existing artifacts and does not alter Phase 1–4 outputs. New Phase 5 runs are added to `reproduced/` only after their actual metrics/predictions are generated.\n"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"Packaged {len(copies)} artifacts under {out}")


if __name__ == "__main__":
    main()
