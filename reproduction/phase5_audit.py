"""Phase 5 evidence audit: row counts, split hypotheses, and artifact provenance.

This script does not train models or select a resampling rule. It computes
candidate sample counts and records the runtime/source of existing artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from audit_dataset import STAT28


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_rows(n: int, rate: float, rounding: str) -> int:
    value = n * rate
    return int(math.ceil(value) if rounding == "ceil" else math.floor(value))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("output/phase5/audits"))
    args = ap.parse_args()
    root, out = args.project_dir, args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    files = {
        "l1-doh.csv": 0, "l1-nondoh.csv": 1,
        "l2-benign.csv": 0, "l2-malicious.csv": 1,
    }
    data_rows = []
    for filename, label in files.items():
        df = pd.read_csv(args.data_dir / filename, low_memory=False)
        numeric = df[STAT28].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        invalid = numeric.isna().any(axis=1)
        data_rows.append({
            "file": filename, "label": label, "raw_rows": len(df),
            "missing_cells_28_predictors": int(numeric.isna().sum().sum()),
            "rows_with_any_missing_28_predictor": int(invalid.sum()),
            "rows_after_dropna_28": int((~invalid).sum()),
            "missing_first_six_rows": int(df.iloc[:, :6].isna().any(axis=1).sum()),
            "rows_after_dropna_34": int((~df.isna().any(axis=1)).sum()),
        })
    data = pd.DataFrame(data_rows)
    data.to_csv(out / "source_row_counts.csv", index=False)

    totals = {
        "2021_layer1_raw": int(data.iloc[0].raw_rows + data.iloc[1].raw_rows),
        "2021_layer1_dropna28": int(data.iloc[0].rows_after_dropna_28 + data.iloc[1].rows_after_dropna_28),
        "2021_layer2_raw": int(data.iloc[2].raw_rows + data.iloc[3].raw_rows),
        "2021_layer2_dropna28": int(data.iloc[2].rows_after_dropna_28 + data.iloc[3].rows_after_dropna_28),
    }
    target_ns = {
        "2021_LSTM_L1": (116713, 27700, 2770),
        "2021_BiLSTM_L1": (116713, 26966, 2696),
    }
    splits = []
    for cohort, n in totals.items():
        for split_name, ratio in (("90_10", .1), ("80_10_10_test", .1),
                                  ("80_20_test", .2), ("80_20_then_half_holdout", .1)):
            for rounding in ("floor", "ceil"):
                test_n = split_rows(n, ratio, rounding)
                splits.append({"cohort": cohort, "input_rows": n, "hypothesis": split_name,
                               "test_fraction_of_original": ratio, "rounding": rounding,
                               "predicted_test_rows": test_n,
                               "delta_vs_2021_l1_reference_n": test_n - 116713})
    pd.DataFrame(splits).to_csv(out / "split_hypothesis_counts.csv", index=False)

    ref = pd.read_csv(root / "output/phase4/author_reference_confusions.csv")
    fp_rows = []
    for model in ("lstm", "bilstm"):
        l1 = ref[(ref.model == model) & (ref.layer == 1)].iloc[0]
        l2 = ref[(ref.model == model) & (ref.layer == 2)].iloc[0]
        cm = np.array([[l1.actual0_pred0, l1.actual0_pred1],
                       [l1.actual1_pred0, l1.actual1_pred1]], dtype=int)
        pred_doh = int(cm[:, 0].sum())
        true_doh_pred = int(cm[0, 0])
        false_doh_pred = int(cm[1, 0])
        l2_n = int(l2.total)
        fp_rows.append({
            "model": model, "l1_cm_total": int(cm.sum()),
            "l1_actual_doh_rows": int(cm[0].sum()), "l1_actual_nondoh_rows": int(cm[1].sum()),
            "l1_true_positive_doh": true_doh_pred,
            "l1_false_positive_nondoh_predicted_doh": false_doh_pred,
            "l1_predicted_doh_total_including_false_positives": pred_doh,
            "l1_predicted_doh_total_excluding_unmatchable_false_positives": true_doh_pred,
            "l2_reference_test_n": l2_n,
            "l2_n_as_fraction_of_l1_all_predicted_doh": l2_n / pred_doh,
            "floor_10pct_of_all_predicted_doh": math.floor(pred_doh * .1),
            "ceil_10pct_of_all_predicted_doh": math.ceil(pred_doh * .1),
            "floor_10pct_of_joinable_true_positive_doh": math.floor(true_doh_pred * .1),
            "ceil_10pct_of_joinable_true_positive_doh": math.ceil(true_doh_pred * .1),
            "excess_l2_test_over_10pct_joinable": l2_n - true_doh_pred * .1,
        })
    pd.DataFrame(fp_rows).to_csv(out / "2021_layer1_l2_gate_arithmetic.csv", index=False)

    split_supports = []
    raw_n = totals["2021_layer1_raw"]
    clean_n = totals["2021_layer1_dropna28"]
    raw_class = {0: int(data.loc[data.file == "l1-doh.csv", "raw_rows"].iloc[0]),
                 1: int(data.loc[data.file == "l1-nondoh.csv", "raw_rows"].iloc[0])}
    clean_class = {0: int(data.loc[data.file == "l1-doh.csv", "rows_after_dropna_28"].iloc[0]),
                   1: int(data.loc[data.file == "l1-nondoh.csv", "rows_after_dropna_28"].iloc[0])}
    ref_lookup = ref.set_index(["model", "layer"])
    for model in ("lstm", "bilstm"):
        r = ref_lookup.loc[(model, 1)]
        observed = {0: int(r.actual0_pred0 + r.actual0_pred1),
                    1: int(r.actual1_pred0 + r.actual1_pred1)}
        total = sum(observed.values())
        for frame_name, n, counts in (("raw", raw_n, raw_class), ("dropna28", clean_n, clean_class)):
            exp = {c: total * counts[c] / n for c in (0, 1)}
            split_supports.append({
                "model": model, "reference_total": total, "population": frame_name,
                "population_rows": n, "population_doh": counts[0], "population_nondoh": counts[1],
                "observed_test_doh": observed[0], "observed_test_nondoh": observed[1],
                "stratified_expected_doh": exp[0], "stratified_expected_nondoh": exp[1],
                "doh_deviation_from_stratified_expectation": observed[0] - exp[0],
                "nondoh_deviation_from_stratified_expectation": observed[1] - exp[1],
                "observed_doh_fraction_of_population": observed[0] / counts[0],
                "observed_nondoh_fraction_of_population": observed[1] / counts[1],
            })
    pd.DataFrame(split_supports).to_csv(out / "2021_split_class_support_audit.csv", index=False)

    provenance = []
    run_root = root / "output/runs_full/layer1"
    for metrics_path in sorted(run_root.glob("*/*/metrics.json")):
        run = metrics_path.parent
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            provenance.append({"metrics": str(metrics_path), "read_error": repr(exc)})
            continue
        model, seed = m.get("model", run.parent.name), m.get("seed", run.name)
        pred_path, ckpt_path = run / "predictions.csv", run / "best.keras"
        provenance.append({
            "model": model, "seed": seed,
            "tensorflow": m.get("tensorflow"), "python": m.get("python"),
            "pandas": m.get("pandas"), "scikit_learn": m.get("scikit_learn"),
            "test_rows": m.get("test_rows"), "test_class0": m.get("classification_report", {}).get("0", {}).get("support"),
            "test_class1": m.get("classification_report", {}).get("1", {}).get("support"),
            "checkpoint_exists": ckpt_path.exists(),
            "checkpoint_bytes": ckpt_path.stat().st_size if ckpt_path.exists() else None,
            "checkpoint_sha256": digest(ckpt_path) if ckpt_path.is_file() else None,
            "prediction_exists": pred_path.exists(),
            "prediction_rows": sum(1 for _ in pred_path.open("r", encoding="utf-8")) - 1 if pred_path.exists() else None,
            "prediction_sha256": digest(pred_path) if pred_path.is_file() else None,
            "metrics_path": str(metrics_path),
        })
    pd.DataFrame(provenance).to_csv(out / "layer1_runtime_artifact_provenance.csv", index=False)

    phase5_provenance = []
    for metrics_path in sorted((root / "output/phase5/layer1_tf241").glob("*/seed_*/metrics.json")):
        run = metrics_path.parent
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        pred_path, ckpt_path = run / "predictions.csv", run / "final.keras"
        runtime = m.get("runtime_versions", {})
        phase5_provenance.append({
            "model": m.get("model", run.parent.name), "seed": m.get("seed", run.name),
            "tensorflow": runtime.get("tensorflow"), "python": runtime.get("python"),
            "pandas": runtime.get("pandas"), "scikit_learn": runtime.get("scikit_learn"),
            "test_rows": m.get("test_rows"), "test_class0": m.get("test_class_counts", {}).get("0"),
            "test_class1": m.get("test_class_counts", {}).get("1"),
            "checkpoint_exists": ckpt_path.exists(),
            "checkpoint_bytes": ckpt_path.stat().st_size if ckpt_path.exists() else None,
            "checkpoint_sha256": digest(ckpt_path) if ckpt_path.is_file() else None,
            "prediction_exists": pred_path.exists(),
            "prediction_rows": sum(1 for _ in pred_path.open("r", encoding="utf-8")) - 1 if pred_path.exists() else None,
            "prediction_sha256": digest(pred_path) if pred_path.is_file() else None,
            "metrics_path": str(metrics_path),
        })
    pd.DataFrame(phase5_provenance).to_csv(out / "phase5_layer1_tf241_artifact_provenance.csv", index=False)

    phase4 = []
    for p in sorted((root / "output/phase4").glob("paper_test_only_resplit*/**/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        src = root / m["layer1_predictions_source"]
        l1_metrics = src.with_name("metrics.json")
        lm = json.loads(l1_metrics.read_text(encoding="utf-8")) if l1_metrics.exists() else {}
        cm = m.get("confusion_matrix_0_1", [[0, 0], [0, 0]])
        phase4.append({
            "model": m["model"], "seed": m["seed"],
            "branch": p.relative_to(root / "output/phase4").parts[0],
            "l2_runtime_tf": m.get("runtime_versions", {}).get("tensorflow"),
            "l1_source_runtime_tf": lm.get("tensorflow"),
            "l1_prediction_path": str(src), "l1_prediction_sha256": digest(src) if src.is_file() else None,
            "l1_checkpoint_path": str(src.with_name("best.keras")),
            "l1_checkpoint_exists": src.with_name("best.keras").is_file(),
            "l1_test_n": m.get("l1_test_prediction_rows"),
            "l2_candidate_n": m.get("layer2_candidate_rows"),
            "l2_candidate_0": m.get("layer2_candidate_class_counts", {}).get("0"),
            "l2_candidate_1": m.get("layer2_candidate_class_counts", {}).get("1"),
            "l2_test_n": int(np.asarray(cm).sum()),
            "l2_test_0": m.get("layer2_test_class_counts", {}).get("0"),
            "l2_test_1": m.get("layer2_test_class_counts", {}).get("1"),
        })
    pd.DataFrame(phase4).to_csv(out / "phase4_test_only_provenance.csv", index=False)

    phase5_l2 = []
    for p in sorted((root / "output/phase5/paper_test_only_tf241").glob("*/seed_*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        src = root / m["layer1_predictions_source"]
        source_metrics = src.with_name("metrics.json")
        lm = json.loads(source_metrics.read_text(encoding="utf-8")) if source_metrics.exists() else {}
        cm = m.get("confusion_matrix_0_1", [[0, 0], [0, 0]])
        phase5_l2.append({
            "model": m["model"], "seed": m["seed"], "branch": "paper_test_only_tf241",
            "l2_runtime_tf": m.get("runtime_versions", {}).get("tensorflow"),
            "l1_source_runtime_tf": lm.get("runtime_versions", {}).get("tensorflow", lm.get("tensorflow")),
            "l1_prediction_path": str(src), "l1_prediction_sha256": digest(src) if src.is_file() else None,
            "l1_model_sha256": lm.get("checkpoint_sha256"),
            "l1_test_n": m.get("l1_test_prediction_rows"),
            "l2_candidate_n": m.get("layer2_candidate_rows"),
            "l2_candidate_0": m.get("layer2_candidate_class_counts", {}).get("0"),
            "l2_candidate_1": m.get("layer2_candidate_class_counts", {}).get("1"),
            "l2_test_n": int(np.asarray(cm).sum()),
            "l2_test_0": m.get("layer2_test_class_counts", {}).get("0"),
            "l2_test_1": m.get("layer2_test_class_counts", {}).get("1"),
            "l2_final_model_sha256": m.get("final_model_sha256"),
            "l2_predictions_sha256": m.get("test_predictions_sha256"),
        })
    pd.DataFrame(phase5_l2).to_csv(out / "phase5_test_only_provenance.csv", index=False)
    (out / "audit_totals.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    print(f"Audited rows and artifacts into {out}; Phase1 L1 runs={len(provenance)}, Phase5 TF2.4.1 L1 runs={len(phase5_provenance)}, Phase4 test-only runs={len(phase4)}, Phase5 test-only runs={len(phase5_l2)}")


if __name__ == "__main__":
    main()
