"""Independently audit Phase-6 runs against their fixed Phase-5 test cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
PHASE5 = ROOT / "output" / "phase5" / "paper_test_only_tf241"


def recalc(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_binary_class0": precision_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0),
        "recall_binary_class0": recall_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0),
        "f1_binary_class0": f1_score(y_true, y_pred, average="binary", pos_label=0, zero_division=0),
        "precision_binary_class1": precision_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
        "recall_binary_class1": recall_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
        "f1_binary_class1": f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        "support_class0": int(np.sum(np.asarray(y_true) == 0)),
        "support_class1": int(np.sum(np.asarray(y_true) == 1)), "rows": len(y_true),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase6-dir", type=Path, default=ROOT / "output" / "phase6_l2_tuning")
    ap.add_argument("--baseline-l2-root", type=Path, default=PHASE5)
    args = ap.parse_args()
    out = args.phase6_dir.resolve()
    baseline_l2 = args.baseline_l2_root.resolve()
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    checks = []

    def passed(name, detail):
        checks.append({"check": name, "status": "PASS", "detail": detail})

    tuned_models = manifest["models"]
    trials = pd.read_csv(out / "tables" / "trial_search_validation.csv")
    if manifest["mode"] == "full" and len(trials) != len(tuned_models) * 6:
        raise AssertionError("Expected six validation trials per tuned model in full mode")
    for model in tuned_models:
        m_trials = trials[trials.model == model]
        best = m_trials.sort_values(["validation_f1_macro", "best_val_loss"],
                                    ascending=[False, True]).iloc[0]
        selected = pd.read_csv(out / "tables" / "selected_configurations.csv")
        sel = selected[selected.model == model].iloc[0]
        if int(sel.selected_trial) != int(best.trial):
            raise AssertionError(f"Selected trial is not the best validation macro-F1: {model}")
        ckpt = out / "selected" / model / "best_validation.h5"
        if not ckpt.is_file():
            raise AssertionError(f"Missing selected best-validation checkpoint: {ckpt}")
        chosen_trial = m_trials[m_trials.trial == int(sel.selected_trial)].iloc[0]
        log = pd.read_csv(chosen_trial.checkpoint.replace("best.h5", "training_log.csv"))
        if int(log.val_loss.argmin()) + 1 != int(chosen_trial.best_epoch_by_val_loss):
            raise AssertionError(f"Checkpoint epoch does not match minimum validation loss: {model}")

        pred = pd.read_csv(out / "selected" / model / "test_predictions.csv", dtype={"row_id": str})
        base = pd.read_csv(baseline_l2 / model / "seed_1" / "predictions.csv", dtype={"row_id": str})
        if set(pred.row_id) != set(base.row_id) or pred.row_id.duplicated().any():
            raise AssertionError(f"Frozen test row IDs changed or duplicated: {model}")
        truth = base.set_index("row_id").loc[pred.row_id, "y_true"].to_numpy(dtype=int)
        if not np.array_equal(truth, pred.y_true.to_numpy(dtype=int)):
            raise AssertionError(f"Frozen test labels changed: {model}")
        calc = recalc(pred.y_true.to_numpy(dtype=int), pred.y_pred.to_numpy(dtype=int))
        row = pd.read_csv(out / "tables" / "optimized_layer2_fixed_test.csv")
        row = row[row.model == model].iloc[0]
        for metric, value in calc.items():
            if metric in ("TN", "FP", "FN", "TP", "support_class0", "support_class1", "rows"):
                if int(row[metric]) != int(value):
                    raise AssertionError(f"{model} {metric} was not calculated from saved prediction")
            elif not np.isclose(float(row[metric]), float(value), rtol=0, atol=1e-12):
                raise AssertionError(f"{model} {metric} differs from independently recalculated result")
        passed(f"{model}: fixed test and metrics", f"{len(pred)} unchanged IDs; labels and all metrics/CM independently match")
        passed(f"{model}: validation selection/checkpoint", f"trial {int(best.trial)} selected; checkpoint epoch {int(chosen_trial.best_epoch_by_val_loss)} minimizes validation loss")

    package = out / "publication_reconstruction"
    table_csvs = list((package / "tables").glob("table_*_reproduced.csv"))
    svg_files = list((package / "figures").glob("figure_*.svg"))
    png_files = list((package / "figures").glob("figure_*.png"))
    if len(table_csvs) != 15 or len(svg_files) != 10 or len(png_files) != 10:
        raise AssertionError(f"Expected 15 table CSVs and 10 SVG + 10 PNG figures; got {len(table_csvs)}, {len(svg_files)}, {len(png_files)}")
    for f in svg_files:
        root = ET.parse(f).getroot()
        if root.attrib.get("width") != "1160" or root.attrib.get("height") != "850":
            raise AssertionError(f"Unexpected figure size: {f}")
    passed("paper-layout artifact inventory", "15 tables, 10 valid 1160x850 SVGs, and 10 PNG previews")

    before = pd.read_csv(out / "tables" / "baseline_layer2_seed1_fixed_test.csv").set_index("model")
    after = pd.read_csv(out / "tables" / "optimized_layer2_fixed_test.csv").set_index("model")
    summary = {}
    for model in tuned_models:
        summary[model] = {
            "test_rows": int(after.loc[model, "rows"]),
            "baseline_accuracy": float(before.loc[model, "accuracy"]),
            "optimized_accuracy": float(after.loc[model, "accuracy"]),
            "accuracy_delta": float(after.loc[model, "accuracy"] - before.loc[model, "accuracy"]),
            "baseline_f1_macro": float(before.loc[model, "f1_macro"]),
            "optimized_f1_macro": float(after.loc[model, "f1_macro"]),
            "f1_macro_delta": float(after.loc[model, "f1_macro"] - before.loc[model, "f1_macro"]),
        }
    report = {"phase6_dir": str(out), "checks_passed": len(checks), "checks": checks,
              "fixed_test_before_after": summary,
              "validation_macro_f1": {r["model"]: float(r["validation_macro_f1"]) for r in pd.read_csv(out / "tables" / "selected_configurations.csv").to_dict("records")}}
    (out / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    final_report = out / "publication_reconstruction" / "FINAL_REPORT.md"
    if final_report.is_file():
        lines = ["", "## Phase-6 measured results", "",
                 "The following deltas use the same frozen test rows within each model. Macro-F1 is shown explicitly; paper values are listed separately because the paper does not state its averaging or positive-label convention.", "",
                 "| Model | Test rows | Accuracy, baseline | Accuracy, tuned | Accuracy change | Macro-F1, baseline | Macro-F1, tuned | Macro-F1 change |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for model in tuned_models:
            r = summary[model]
            lines.append(f"| {model} | {r['test_rows']:,} | {r['baseline_accuracy']:.4f} | {r['optimized_accuracy']:.4f} | {r['accuracy_delta']:+.4f} | {r['baseline_f1_macro']:.4f} | {r['optimized_f1_macro']:.4f} | {r['f1_macro_delta']:+.4f} |")
        lines += ["", f"Automated audit passed {len(checks)} checks: test row IDs and labels, independently recalculated metrics and confusion matrices, selected validation trial/checkpoint epoch, and the 15-table/10-figure artifact inventory. Full machine-readable details are in `../verification_report.json`.", ""]
        existing = final_report.read_text(encoding="utf-8")
        existing = existing.split("\n## Phase-6 measured results", 1)[0]
        final_report.write_text(existing.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
