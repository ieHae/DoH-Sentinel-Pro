"""Reconcile published DT027 count, confusion, metric, and parameter constraints.

Inputs are the separately stored transcriptions of published reference values.
This never imports reproduced predictions to modify/select reference data.
The script labels incompatible text/matrix values rather than merging them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path


PAPER_N = {
    "Figure1": 233428, "Figure2": 10584, "Figure3": 107858,
    "Figure4": 3986, "Figure5": 107858, "Figure6": 3899,
    "Figure7": 107858, "Figure8": 3923, "Figure9": 107858,
    "Figure10": 3996,
}
PAPER_LAYER2_RNN_N = {"lstm": 3986, "bilstm": 3899, "gru": 3923, "deeprnn": 3996}
PUBLISHED_PARAMS = {
    ("fcn", 1): 1862, ("fcn", 2): 1862,
    ("lstm", 1): 4382, ("lstm", 2): 8072,
    ("bilstm", 1): 36122, ("bilstm", 2): 36122,
    ("gru", 1): 11042, ("gru", 2): 11042,
    ("deeprnn", 1): 3666, ("deeprnn", 2): 1846,
}


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def div(a, b):
    return None if b == 0 else a / b


def binary_metrics(a00, a01, a10, a11):
    # Rows are actual class 0/1, columns predicted class 0/1.
    n = a00 + a01 + a10 + a11
    row0, row1 = a00 + a01, a10 + a11
    col0, col1 = a00 + a10, a01 + a11
    prec0, rec0 = div(a00, col0), div(a00, row0)
    prec1, rec1 = div(a11, col1), div(a11, row1)
    f10 = div(2 * prec0 * rec0, prec0 + rec0) if prec0 is not None and rec0 is not None else None
    f11 = div(2 * prec1 * rec1, prec1 + rec1) if prec1 is not None and rec1 is not None else None
    acc = div(a00 + a11, n)
    macro = lambda x, y: None if x is None or y is None else (x + y) / 2
    weighted = lambda x, y: None if x is None or y is None else (x * row0 + y * row1) / n
    return {
        "n": n, "actual_support_class0": row0, "actual_support_class1": row1,
        "predicted_support_class0": col0, "predicted_support_class1": col1,
        "accuracy_micro": acc,
        "precision_class0": prec0, "recall_class0": rec0, "f1_class0": f10,
        "precision_class1": prec1, "recall_class1": rec1, "f1_class1": f11,
        "precision_macro": macro(prec0, prec1), "recall_macro": macro(rec0, rec1),
        "f1_macro": macro(f10, f11),
        "precision_weighted": weighted(prec0, prec1), "recall_weighted": weighted(rec0, rec1),
        "f1_weighted": weighted(f10, f11),
    }


def round3(x):
    return None if x is None else round(float(x) + 1e-12, 3)


def parameter_formulas(n_features=28):
    dense = lambda ni, no: (ni + 1) * no
    lstm = lambda ni, u: 4 * u * (ni + u + 1)
    gru_after = lambda ni, u: 3 * u * (ni + u + 2)
    gru_before = lambda ni, u: 3 * u * (ni + u + 1)
    simplernn = lambda ni, u: u * (ni + u + 1)
    rows = []
    rows.append({"model": "fcn", "layer": 1, "expected": PUBLISHED_PARAMS[("fcn",1)], "formula_total": dense(n_features,30)+dense(30,30)+dense(30,2), "components": [dense(n_features,30),dense(30,30),dense(30,2)]})
    rows.append({"model": "fcn", "layer": 2, "expected": PUBLISHED_PARAMS[("fcn",2)], "formula_total": dense(n_features,30)+dense(30,30)+dense(30,2), "components": [dense(n_features,30),dense(30,30),dense(30,2)]})
    for layer,u in ((1,20),(2,30)):
        total=lstm(n_features,u)+dense(u,u)+dense(u,2)
        rows.append({"model":"lstm","layer":layer,"expected":PUBLISHED_PARAMS[("lstm",layer)],"formula_total":total,"components":[lstm(n_features,u),dense(u,u),dense(u,2)]})
    for layer in (1,2):
        # First BiLSTM: 28->30 in two directions; second: 60->30 in two directions.
        b1=2*lstm(n_features,30); b2=2*lstm(60,30); out=dense(60,2)
        rows.append({"model":"bilstm","layer":layer,"expected":PUBLISHED_PARAMS[("bilstm",layer)],"formula_total":b1+b2+out,"components":[b1,b2,out]})
        g1=gru_after(n_features,30); g2=gru_after(30,30); gout=dense(30,2)
        rows.append({"model":"gru","layer":layer,"expected":PUBLISHED_PARAMS[("gru",layer)],"formula_total":g1+g2+gout,"components":[g1,g2,gout],"reset_after_false_total":gru_before(n_features,30)+gru_before(30,30)+gout})
    for layer,u in ((1,30),(2,20)):
        r1=simplernn(n_features,u); r2=simplernn(u,u); out=dense(u,2)
        rows.append({"model":"deeprnn","layer":layer,"expected":PUBLISHED_PARAMS[("deeprnn",layer)],"formula_total":r1+r2+out,"components":[r1,r2,out],"paper_output_param_cell":out+4,"paper_components_sum":r1+r2+(out+4)})
    return rows


def find_rounding_compatible_matrices(n, target, limit=2):
    """Find examples proving that N plus rounded macro metrics do not identify CM cells."""
    found=[]; seen=set()
    center=n//2
    # The published L2 test pools in question are roughly balanced, and the
    # reported scores are high. This bounded search is an existence proof only.
    for r0 in range(max(1,center-80),min(n,center+81)):
        r1=n-r0
        for e0 in range(0,min(r0,160)):
            for e1 in range(0,min(r1,160)):
                cells=(r0-e0,e0,e1,r1-e1)
                if cells in seen: continue
                met=binary_metrics(*cells)
                if [round3(met[k]) for k in ("precision_macro","recall_macro","f1_macro")] == [target,target,target]:
                    found.append({"cells_c00_c01_c10_c11":list(cells),
                                  "matrix_n":n,"macro_precision_3dp":round3(met["precision_macro"]),
                                  "macro_recall_3dp":round3(met["recall_macro"]),"macro_f1_3dp":round3(met["f1_macro"])})
                    seen.add(cells)
                    if len(found)>=limit: return found
    return found


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--out-dir",type=Path,default=Path("output/exact_reproduction"))
    args=ap.parse_args()
    root=args.project_root.resolve(); out=(root/args.out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    cms=read_csv(root/"reported_confusion_matrices.csv")
    result_rows=read_csv(root/"reported_results.csv")
    results={(r["layer"],r["model"].lower().replace("bilstm","bilstm").replace("deep rnn","deeprnn"),r["phase"]):r for r in result_rows}
    matrix_rows=[]
    contradictions=[]
    for r in cms:
        fig=r["figure_id"]
        raw=[r["class0_to_0"],r["class0_to_1"],r["class1_to_0"],r["class1_to_1"]]
        if any(x=="" for x in raw):
            matrix_rows.append({"figure_id":fig,"layer":r["layer"],"model":r["model"],"cells_available":False,"reported_n":PAPER_N[fig],"matrix_n":None,"n_difference":None,"status":"cells_not_transcribed_from_text; article figure asset subscriber-gated"})
            continue
        c00,c01,c10,c11=map(lambda x:int(float(x)),raw)
        metrics=binary_metrics(c00,c01,c10,c11)
        expected=PAPER_N[fig]; delta=metrics["n"]-expected
        row={"figure_id":fig,"layer":r["layer"],"model":r["model"],"cells_available":True,
             "c00":c00,"c01":c01,"c10":c10,"c11":c11,"reported_n":expected,
             "matrix_n":metrics["n"],"n_difference":delta,"actual_support_class0":metrics["actual_support_class0"],
             "actual_support_class1":metrics["actual_support_class1"],"predicted_support_class0":metrics["predicted_support_class0"],
             "predicted_support_class1":metrics["predicted_support_class1"],"accuracy_micro":metrics["accuracy_micro"],
             "precision_class0":metrics["precision_class0"],"recall_class0":metrics["recall_class0"],"f1_class0":metrics["f1_class0"],
             "precision_class1":metrics["precision_class1"],"recall_class1":metrics["recall_class1"],"f1_class1":metrics["f1_class1"],
             "precision_macro":metrics["precision_macro"],"recall_macro":metrics["recall_macro"],"f1_macro":metrics["f1_macro"],
             "precision_weighted":metrics["precision_weighted"],"recall_weighted":metrics["recall_weighted"],"f1_weighted":metrics["f1_weighted"],
             "status":"consistent_total" if delta==0 else "INTERNAL_COUNT_CONTRADICTION"}
        # Table 13/15 contain five-run means, while this is a single printed CM.
        # Candidate calculations are diagnostic only, never combined into a claim.
        phase="testing"; rr=results.get((str(r["layer"]),r["model"].lower(),phase))
        if rr:
            for metric in ("precision","recall","f1"):
                row["table_%s_mean"%metric]=float(rr[metric])
                candidates=["class0","class1","macro","weighted"]
                vals={"class0":metrics[metric+"_class0"],"class1":metrics[metric+"_class1"],"macro":metrics[metric+"_macro"],"weighted":metrics[metric+"_weighted"]}
                nearest=min(candidates,key=lambda k:abs(vals[k]-float(rr[metric])))
                row["nearest_single_cm_%s_candidate"%metric]=nearest
                row["nearest_single_cm_%s_difference"%metric]=abs(vals[nearest]-float(rr[metric]))
                row["table_comparison_caveat"]="Table is a five-run mean; matrix is a single published confusion matrix, so this is diagnostic only."
        matrix_rows.append(row)
        if delta:
            contradictions.append({"constraint":"matrix cell sum equals published text sample count","figure_id":fig,
              "matrix_sum":metrics["n"],"reported_n":expected,"difference":delta,"classification":"hard contradiction if both refer to same evaluated matrix"})

    arch28=read_csv(root/"output/model_summaries/architecture_audit.csv")
    arch26=read_csv(root/"output/model_summaries_26/architecture_audit.csv")
    param_rows=parameter_formulas(28)
    for x in param_rows:
        x["formula_matches_paper_total"]=x["formula_total"]==x["expected"]
        x["interpretation"]="formula matches table" if x["formula_matches_paper_total"] else "paper total exceeds standard formula; unexplained difference preserved"
    feature_rows=[]
    for a28,a26 in zip(arch28,arch26):
        paper=int(a28["parameters_paper_table"])
        feature_rows.append({"model":a28["model"],"layer":int(a28["layer"]),"paper_input_shape":a28["input_shape"],
            "paper_params":paper,"computed_params_28":int(a28["parameters_observed"]),"computed_params_26":int(a26["parameters_observed"]),
            "matches_28":int(a28["parameters_observed"])==paper,"matches_26":int(a26["parameters_observed"])==paper})

    sample_constraints={
      "table1_l2_benign":{"paper":19801,"csv":19807,"difference":6,"status":"source_count_conflict"},
      "l1_rnn_balanced_holdout":{"doh":269643,"two_class_pool":2*269643,"ceil_20pct":math.ceil(2*269643*.2),"resample_per_class":161796},
      "l1_fcn_natural_holdout":{"total":1167136,"ceil_20pct":math.ceil(1167136*.2),"reported":233428},
      "l2_full_balanced_cohort":{"benign":19807,"malicious_target":19807,"balanced_n":39614,"ceil_10pct":math.ceil(39614*.1),
        "paper_rnn_layer2_n":PAPER_LAYER2_RNN_N,
        "delta_from_ceil10pct":{k:v-math.ceil(39614*.1) for k,v in PAPER_LAYER2_RNN_N.items()}},
      "l2_train_resample_target":{"per_class":3269,"both_classes":6538},
    }
    nonunique=[]
    for fig,n,score in (("Figure8",3923,.976),("Figure10",3996,.960)):
        examples=find_rounding_compatible_matrices(n,score,limit=2)
        nonunique.append({"figure_id":fig,"reported_n":n,"published_table_precision_recall_f1_3dp":[score,score,score],
                          "assumption":"macro-averaged metrics on this same matrix (one candidate convention only)",
                          "distinct_rounding_compatible_matrices":examples,
                          "non_identifiable_from_published_aggregate":len(examples)>=2,
                          "warning":"These are mathematical counterexamples, not paper confusion cells or reproduced values."})
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"published_reference_only":True,
      "confusion_constraints":matrix_rows,"hard_count_contradictions":contradictions,
      "figure_cell_nonuniqueness_examples":nonunique,
      "architecture_parameter_formulas":param_rows,"feature_count_constraint":feature_rows,
      "sample_constraints":sample_constraints,
      "independent_constraints_incompatible": [
        {"constraints":["Figure 3 four printed cells sum to 107658","article says Figure 3 test N=107858"],"difference":200},
        {"constraints":["Figure 4 four printed cells sum to 3748","article says Figure 4 test N=3986"],"difference":238},
        {"constraints":["standard Dense output from 30/20 recurrent units gives 62/42 params","Tables 10/11 print 66/46 output params"],"difference":4},
        {"constraints":["Table 1 benign count=19801","released L2 benign CSV count=19807"],"difference":6},
      ],
      "interpretation": "Count mismatches are source contradictions, not license to edit data. Exact confusion cells are not available as article text for Figures 8 and 10 because publisher figure view requires subscriber access. Table 13/15 aggregate metrics are five-run means and cannot be expected to equal metrics derived from one shown matrix.",
      "metric_convention": "Article prose defines precision/recall conceptually but does not unambiguously specify the positive class and averaging convention. Candidate single-matrix interpretations are listed for diagnosis; no candidate is declared as the author's convention.",
      "training_triggered":False}
    (out/"constraint_reconciliation.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    def write_rows(path,rows):
        keys=[]
        for x in rows:
            for k in x:
                if k not in keys: keys.append(k)
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    write_rows(out/"confusion_constraint_matrix.csv",matrix_rows)
    write_rows(out/"architecture_formula_constraints.csv",param_rows)
    write_rows(out/"feature_count_constraints.csv",feature_rows)
    print(json.dumps({"hard_count_contradictions":contradictions,"feature_rows_matching_28":sum(x["matches_28"] for x in feature_rows),"feature_rows_matching_26":sum(x["matches_26"] for x in feature_rows),"parameter_formula_mismatches":[(x["model"],x["layer"],x["formula_total"],x["expected"]) for x in param_rows if not x["formula_matches_paper_total"]]},indent=2))


if __name__=="__main__":
    main()
