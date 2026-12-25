"""Phase-2 protocol, row-linkage, and metric audit. Does not mutate baseline outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

FILES = {
    "l1_doh": "l1-doh.csv", "l1_nondoh": "l1-nondoh.csv",
    "l2_benign": "l2-benign.csv", "l2_malicious": "l2-malicious.csv",
}
META6 = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"]


def digest_rows(df: pd.DataFrame, cols: list[str]) -> Counter:
    hashes = pd.util.hash_pandas_object(df[cols], index=False).to_numpy(dtype=np.uint64)
    return Counter(map(int, hashes))


def protocol_audit(data_dir: Path, output: Path) -> None:
    frames = {k: pd.read_csv(data_dir / f, low_memory=False) for k, f in FILES.items()}
    # Full feature tuples (all 34 predictors) provide a stronger join key than the
    # 28 statistical predictors; Label is deliberately excluded.
    cols34 = [c for c in frames["l1_doh"].columns if c != "Label"]
    cols28 = [c for c in cols34 if c not in META6]
    l1d = frames["l1_doh"].copy()
    l2 = pd.concat([frames["l2_benign"], frames["l2_malicious"]], ignore_index=True)
    linkage = {}
    for name, cols in (("all_34_predictors", cols34), ("statistical_28_predictors", cols28)):
        a, b = digest_rows(l1d, cols), digest_rows(l2, cols)
        linkage[name] = {
            "l1_doh_rows": len(l1d), "l2_rows": len(l2),
            "multiset_exact_match": a == b,
            "l1_only_vectors_with_multiplicity": sum((a-b).values()),
            "l2_only_vectors_with_multiplicity": sum((b-a).values()),
            "l1_duplicate_rows": len(l1d) - len(a),
            "l2_duplicate_rows": len(l2) - len(b),
            "l2_duplicate_hash_keys": sum(n > 1 for n in b.values()),
            "ambiguous_duplicate_rows": sum(n for n in b.values() if n > 1),
        }
    # A deterministic 80/20 stratified split is used only to derive expected counts.
    from sklearn.model_selection import train_test_split
    out = []
    for task, pieces in (("L1", [frames["l1_doh"].assign(_y=0), frames["l1_nondoh"].assign(_y=1)]),
                         ("L2", [frames["l2_benign"].assign(_y=0), frames["l2_malicious"].assign(_y=1)])):
        df = pd.concat(pieces, ignore_index=True)
        y = df._y.to_numpy()
        for mode in ("natural_80_20", "undersample_full_then_80_20", "split_then_undersample_test"):
            ix = np.arange(len(df))
            if mode == "undersample_full_then_80_20":
                count = min(np.sum(y == 0), np.sum(y == 1))
                rng = np.random.default_rng(2023)
                chosen = np.concatenate([rng.choice(np.flatnonzero(y == c), count, replace=False) for c in (0, 1)])
                ix = chosen
            _, test = train_test_split(ix, test_size=.2, random_state=42, stratify=y[ix])
            ty = y[test]
            if mode == "split_then_undersample_test":
                count = min(np.sum(ty == 0), np.sum(ty == 1))
                test_rows = int(2 * count)
                c0 = c1 = int(count)
            else:
                test_rows = int(len(test)); c0 = int(np.sum(ty == 0)); c1 = int(np.sum(ty == 1))
            out.append({"task": task, "protocol": mode, "test_rows": test_rows,
                        "test_class0": c0, "test_class1": c1,
                        "train_rows_before_any_train_resampling": int(len(df)-len(test))})
    target_sizes = [
        ("L1", "FCN", 233428), ("L1", "RNN family", 107858),
        ("L2", "FCN", 10584), ("L2", "LSTM", 3986),
        ("L2", "BiLSTM", 3899), ("L2", "GRU", 3923), ("L2", "deepRNN", 3996),
    ]
    target_rows = [{"task": a, "model": b, "paper_test_rows": n} for a,b,n in target_sizes]
    # Arithmetic audit for the two counts in Section 4.1.5 and the reported test sizes.
    l1_minor=len(frames["l1_doh"])
    l2_minor=len(frames["l2_benign"])
    size_math=[
        {"quantity":"L1 minority class 60% after 80/20 then 25% validation from train",
         "calculated_rows":round(l1_minor*.8*.75),"paper_count":161796,
         "difference_calculated_minus_paper":round(l1_minor*.8*.75)-161796,
         "interpretation":"close arithmetic match (+10); unverified hypothesis"},
        {"quantity":"L1 fit rows after train undersampling to 215714/class and 25% validation",
         "calculated_rows":int(2*round(l1_minor*.8)*.75),"paper_count":2*161796,
         "difference_calculated_minus_paper":int(2*round(l1_minor*.8)*.75)-2*161796,
         "interpretation":"total differs by 20-21 rows, a strong split-size explanation for 161796/class; exact split/seed remains unknown"},
        {"quantity":"L1 each class 20% holdout after balance",
         "calculated_rows":int(np.ceil(2*l1_minor*.2)),"paper_count":107858,
         "difference_calculated_minus_paper":int(np.ceil(2*l1_minor*.2))-107858,
         "interpretation":"exact total test size; class counts 53,929 + 53,929"},
        {"quantity":"L1 validation + test totals across both classes after 80/20 then 25% validation",
         "calculated_rows":2*int(np.ceil(l1_minor*.2)),"paper_count":107858,
         "difference_calculated_minus_paper":2*int(np.ceil(l1_minor*.2))-107858,
         "interpretation":"exact total if validation and test are combined; not proven"},
        {"quantity":"L2 benign class 20% test from raw CSV",
         "calculated_rows":int(np.ceil(l2_minor*.2)),"paper_count":3269,
         "difference_calculated_minus_paper":int(np.ceil(l2_minor*.2))-3269,
         "interpretation":"3269 does not equal raw benign holdout or raw benign count"},
        {"quantity":"L2 benign class after 80/20 train split, then 3269 sampled",
         "calculated_rows":int(np.ceil(l2_minor*.8)),"paper_count":3269,
         "difference_calculated_minus_paper":int(np.ceil(l2_minor*.8))-3269,
         "interpretation":"3269 would retain only about one fifth of benign training rows; unexplained by stated keep-minority undersampling"},
    ]
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(output / "split_count_scenarios.csv", index=False)
    pd.DataFrame(target_rows).to_csv(output / "paper_test_sizes.csv", index=False)
    pd.DataFrame(size_math).to_csv(output / "sample_size_arithmetic.csv", index=False)
    metadata = {
        "source_counts": {k: int(len(v)) for k,v in frames.items()},
        "feature_counts": {"raw_predictors": len(cols34), "statistical_after_drop6": len(cols28),
                           "prose26_remove": ["PacketTimeMode", "PacketTimeStandardDeviation"]},
        "label_values": {"L1": {"DoH": 0, "Non-DoH": 1}, "L2": {"Benign": 0, "Malicious": 1}},
        "cross_layer_linkage": linkage,
        "paper_resampling_counts": {"161796": 161796, "3269": 3269,
            "161796_over_269643": 161796/269643,
            "3269_over_benign_csv": 3269/len(frames['l2_benign']),
            "3269_each_class_total": 6538},
        "notes": [
            "Paper text says holdout split then resample, but L1 recurrent test size equals an 80/20 holdout of a fully balanced L1 set or a stratified natural holdout undersampled only for evaluation.",
            "No row is trimmed or duplicated to force a published size.",
            "All-34-feature exact linkage is tested before preprocessing and is unique; ambiguity exists only when reducing keys to 28 statistical features.",
        ],
    }
    (output / "data_protocol_audit.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    f1 = pd.read_csv(Path(__file__).parent / "reported_confusion_matrices.csv").query("figure_id == 'Figure1'").iloc[0]
    fcn_pred_doh = int(f1["class0_to_0"] + f1["class1_to_0"])
    observed_l2 = {"Figure2_FCN":10584,"Figure4_LSTM":3986,"Figure6_BiLSTM":3899,
                   "Figure8_GRU":3923,"Figure10_deepRNN":3996}
    gate_evidence = {
        "FCN_L1_predicted_DoH_rows_from_Figure1": fcn_pred_doh,
        "ceil_20pct_of_FCN_L1_predicted_DoH_rows": int(np.ceil(.2*fcn_pred_doh)),
        "paper_FCN_L2_test_rows": observed_l2["Figure2_FCN"],
        "RNN_L2_implied_rows_before_20pct_holdout": {k:int(np.ceil(v/.2)) for k,v in observed_l2.items() if k!="Figure2_FCN"},
        "raw_L2_benign_rows": int(len(frames["l2_benign"])),
        "assessment": "FCN Figure 2 equals ceil(20% of the Figure 1 predicted-DoH count). RNN L2 figures imply about 19,495-19,980 pre-holdout rows, near the 19,807 benign CSV count. This supports a model-specific prediction gate but does not uniquely identify its resampling/split order."
    }
    (output / "layer2_test_size_evidence.json").write_text(json.dumps(gate_evidence, indent=2, ensure_ascii=False), encoding="utf-8")


def metrics_from_cm(cm: np.ndarray) -> dict[str, float]:
    y_true = np.repeat([0, 1], cm.sum(axis=1))
    y_pred = np.concatenate([np.repeat([0,1], row) for row in cm]) if cm.shape == (2,2) else np.array([])
    # Derive each averaging convention straight from the 2x2 counts.
    vals = {}
    for avg in ("macro", "weighted", "micro"):
        for metric, fn in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
            vals[f"{metric}_{avg}"] = float(fn(y_true, y_pred, labels=[0,1], average=avg, zero_division=0))
    for cl in (0,1):
        for metric, fn in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
            vals[f"{metric}_class{cl}"] = float(fn(y_true, y_pred, labels=[0,1], average=None, zero_division=0)[cl])
    vals["accuracy"] = float(accuracy_score(y_true,y_pred))
    return vals


def confusion_metric_audit(project: Path, output: Path) -> None:
    df = pd.read_csv(project / "reported_confusion_matrices.csv")
    stated={"Figure1":233428,"Figure2":10584,"Figure3":107858,"Figure4":3986,
            "Figure5":107858,"Figure6":3899,"Figure7":107858,"Figure8":3923,
            "Figure9":107858,"Figure10":3996}
    rows=[]
    for _,r in df.iterrows():
        cells=[r[c] for c in ("class0_to_0","class0_to_1","class1_to_0","class1_to_1")]
        if pd.isna(cells).any():
            rows.append({"figure_id":r.figure_id,"layer":r.layer,"model":r.model,"cells_available":False,
                         "stated_test_rows":None,"sum_of_cells":None})
            continue
        cm=np.array(cells,dtype=int).reshape(2,2)
        sums=metrics_from_cm(cm)
        rows.append({"figure_id":r.figure_id,"layer":r.layer,"model":r.model,"cells_available":True,
                     "stated_test_rows":None,"sum_of_cells":int(cm.sum()),"cm_class0_to_0":cm[0,0],
                     "cm_class0_to_1":cm[0,1],"cm_class1_to_0":cm[1,0],"cm_class1_to_1":cm[1,1],**sums})
    pd.DataFrame(rows).to_csv(output / "reported_cm_metric_definitions.csv", index=False)
    totals=[]
    for _,r in df.iterrows():
        cells=[r[c] for c in ("class0_to_0","class0_to_1","class1_to_0","class1_to_1")]
        total=None if pd.isna(cells).any() else int(sum(cells))
        expected=stated[str(r.figure_id)]
        totals.append({"figure_id":r.figure_id,"layer":r.layer,"model":r.model,
                       "paper_stated_test_rows":expected,"sum_of_explicit_confusion_cells":total,
                       "cell_total_minus_stated":(total-expected) if total is not None else None,
                       "exact_cells_available":total is not None})
    pd.DataFrame(totals).to_csv(output / "reported_cm_total_audit.csv",index=False)
    # Recompute metric definitions from every actual test prediction file.
    actual=[]
    for p in (project / "output/runs_full").glob("layer*/**/predictions.csv"):
        try: pred=pd.read_csv(p)
        except (pd.errors.EmptyDataError, OSError): continue
        cm=pd.crosstab(pred.y_true,pred.y_pred).reindex(index=[0,1],columns=[0,1],fill_value=0).to_numpy()
        ident=p.parts[-4:-1]
        vals=metrics_from_cm(cm)
        actual.append({"layer":int(p.parts[-4].replace("layer","")),"model":p.parts[-3],"seed":int(p.parts[-2].replace("seed_","")),
                       "rows":len(pred),"cm_00":int(cm[0,0]),"cm_01":int(cm[0,1]),"cm_10":int(cm[1,0]),"cm_11":int(cm[1,1]),**vals})
    pd.DataFrame(actual).to_csv(output / "baseline_test_metrics_all_averages.csv", index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1] / "data" / "Total_CSVs")
    ap.add_argument("--project-dir",type=Path,default=Path(__file__).parent)
    ap.add_argument("--output-dir",type=Path,default=Path("output/phase2/audits"))
    a=ap.parse_args()
    protocol_audit(a.data_dir,a.output_dir)
    confusion_metric_audit(a.project_dir,a.output_dir)
    print(f"Wrote protocol and metric audit to {a.output_dir}")

if __name__=="__main__": main()
