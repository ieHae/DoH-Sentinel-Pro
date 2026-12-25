"""Compare newly observed runs with reported Tables 12–15."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

METRICS = ["precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reported", type=Path, default=Path("reported_results.csv"))
    ap.add_argument("--runs", type=Path, default=Path("output/runs/metrics.csv"))
    ap.add_argument("--output", type=Path, default=Path("output/comparison.csv"))
    args = ap.parse_args()
    out_rows = []
    if not args.runs.exists():
        raise FileNotFoundError(f"No experimental run summary at {args.runs}")
    reported = pd.read_csv(args.reported)
    runs = pd.read_csv(args.runs)
    runs["model"] = runs["model"].str.lower()
    for _, paper in reported.iterrows():
        model = paper.model.lower()
        subset = runs[(runs.layer == paper.layer) & (runs.model == model)]
        run_prefix = "train_" if paper.phase == "training" else ""
        if subset.empty:
            for metric in ("precision", "recall", "f1"):
                for average in ("macro", "weighted"):
                    out_rows.append({"reference_id": paper.table_id, "phase": paper.phase, "layer": paper.layer,
                                     "model": paper.model, "metric": metric, "average": average,
                                     "reported": paper[metric], "observed_mean": None,
                                     "absolute_difference": None, "relative_difference": None,
                                     "rounded_3dp_status": "not_run"})
            continue
        for metric in ("precision", "recall", "f1"):
            for average in ("macro", "weighted"):
                col = f"{run_prefix}{metric}_{average}"
                if col not in subset.columns:
                    out_rows.append({"reference_id": paper.table_id, "phase": paper.phase,
                        "layer": paper.layer, "model": paper.model, "metric": metric,
                        "average": average, "reported": float(paper[metric]),
                        "rounded_3dp_status": "training_metrics_not_available"})
                    continue
                obs = float(subset[col].mean())
                ref = float(paper[metric])
                diff = obs - ref
                out_rows.append({"reference_id": paper.table_id, "layer": paper.layer,
                                 "phase": paper.phase, "model": paper.model, "metric": metric, "average": average,
                                 "runs": len(subset), "reported": ref, "observed_mean": obs,
                                 "observed_std": float(subset[col].std(ddof=1)) if len(subset)>1 else None,
                                 "absolute_difference": abs(diff),
                                 "relative_difference": abs(diff) / abs(ref) if ref else None,
                                 "percentage_point_difference": 100 * diff,
                                 "rounded_3dp_status": "matches_after_rounding" if round(obs, 3) == round(ref, 3) else "does_not_match_after_rounding"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(args.output, index=False)
    print(f"Wrote {len(out_rows)} metric comparisons to {args.output}")

if __name__ == "__main__":
    main()
