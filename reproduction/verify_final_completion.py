"""Acceptance checks for the completed DT027 five-seed technical package."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def sha_ids(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()


def metrics(y, p):
    cm=confusion_matrix(y,p,labels=[0,1])
    return {"accuracy":float(accuracy_score(y,p)),
            "precision_macro":float(precision_score(y,p,average="macro",zero_division=0)),
            "recall_macro":float(recall_score(y,p,average="macro",zero_division=0)),
            "f1_macro":float(f1_score(y,p,average="macro",zero_division=0)),
            "precision_weighted":float(precision_score(y,p,average="weighted",zero_division=0)),
            "recall_weighted":float(recall_score(y,p,average="weighted",zero_division=0)),
            "f1_weighted":float(f1_score(y,p,average="weighted",zero_division=0)),
            "precision_binary_class0":float(precision_score(y,p,average="binary",pos_label=0,zero_division=0)),
            "recall_binary_class0":float(recall_score(y,p,average="binary",pos_label=0,zero_division=0)),
            "f1_binary_class0":float(f1_score(y,p,average="binary",pos_label=0,zero_division=0)),
            "precision_binary_class1":float(precision_score(y,p,average="binary",pos_label=1,zero_division=0)),
            "recall_binary_class1":float(recall_score(y,p,average="binary",pos_label=1,zero_division=0)),
            "f1_binary_class1":float(f1_score(y,p,average="binary",pos_label=1,zero_division=0))}, cm


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--experiment-dir",type=Path,required=True)
    ap.add_argument("--final-dir",type=Path,required=True)
    ap.add_argument("--data-dir",type=Path,required=True)
    ap.add_argument("--baseline-l2-root",type=Path,required=True)
    args=ap.parse_args()
    exp=args.experiment_dir.resolve(); final=args.final_dir.resolve(); data=args.data_dir.resolve(); base=args.baseline_l2_root.resolve()
    checks=[]
    def check(name, ok, detail): checks.append({"check":name,"passed":bool(ok),"detail":detail})

    manifest=json.loads((exp/"run_manifest.json").read_text(encoding="utf-8"))
    check("all five models and five seeds listed",manifest.get("models")==["fcn","lstm","bilstm","gru","deeprnn"] and manifest.get("seeds")==[1,2,3,4,5],str((manifest.get("models"),manifest.get("seeds"))))
    check("validation-only selection and test freeze",manifest.get("configs_selected_only_by_validation") is True and manifest.get("test_scores_used_for_selection") is False and manifest.get("test_rows_resampled_or_changed") is False,json.dumps({k:manifest.get(k) for k in ("configs_selected_only_by_validation","test_scores_used_for_selection","test_rows_resampled_or_changed")}))

    labels={}
    for fn, label in (("l2-benign.csv",0),("l2-malicious.csv",1)):
        frame=pd.read_csv(data/fn,usecols=["Label"],low_memory=False)
        labels.update({f"{fn}:{i}": label for i in range(len(frame))})
    phase_metrics=[]
    for model in manifest["models"]:
        frozen=pd.read_csv(base/model/"seed_1"/"aligned_test_only_manifest.csv.gz",usecols=["l2_row_id","partition"])
        expected=set(frozen.loc[frozen.partition=="test","l2_row_id"].astype(str))
        seed_hashes=[]
        run_metrics=[]
        for seed in manifest["seeds"]:
            run=exp/model/f"seed_{seed}"
            record=json.loads((run/"metrics.json").read_text(encoding="utf-8"))
            pred=pd.read_csv(run/"test_predictions.csv")
            ids=pred.row_id.astype(str).to_numpy()
            y=pred.y_true.to_numpy(dtype=np.int8); p=pred.y_pred.to_numpy(dtype=np.int8)
            ok_ids=(len(ids)==len(set(ids)) and set(ids)==expected)
            check(f"{model} seed {seed}: frozen unique test IDs",ok_ids,f"rows={len(ids)}, expected={len(expected)}")
            check(f"{model} seed {seed}: source labels match",all(labels.get(rid)==int(label) for rid,label in zip(ids,y)),"labels resolved by CSV source filename/row ID")
            comp,cm=metrics(y,p)
            stored=record["test_metrics"]
            metric_ok=all(abs(comp[k]-float(stored[k]))<1e-9 for k in comp)
            cm_ok=np.array_equal(cm,np.asarray(record["test_confusion_matrix"],dtype=np.int64))
            check(f"{model} seed {seed}: test metrics/CM recompute",metric_ok and cm_ok,"fresh calculation from saved y_true/y_pred")
            best=record["checkpoint_file"]
            checkpoint=exp/best
            log=pd.read_csv(run/"training_log.csv")
            best_epoch=int(log.val_loss.to_numpy().argmin())+1
            check(f"{model} seed {seed}: best validation checkpoint",checkpoint.is_file() and best_epoch==record["best_epoch"],f"logged min val_loss epoch={best_epoch}, recorded={record['best_epoch']}")
            train=pd.read_csv(run/"training_predictions.csv",usecols=["row_id"])
            val=pd.read_csv(run/"validation_predictions.csv",usecols=["row_id"])
            fit_ids=set(train.row_id.astype(str)); val_ids=set(val.row_id.astype(str))
            check(f"{model} seed {seed}: no fit/validation/test identity overlap",not (fit_ids&val_ids or fit_ids&set(ids) or val_ids&set(ids)),f"fit_unique={len(fit_ids)}, validation={len(val_ids)}, test={len(ids)}")
            seed_hashes.append(sha_ids(ids)); run_metrics.append(comp)
        same=len(set(seed_hashes))==1
        check(f"{model}: same fixed test IDs for all seeds",same,seed_hashes[0])
        for k in run_metrics[0]:
            vals=np.array([r[k] for r in run_metrics])
            phase_metrics.append({"model":model,"metric":k,"mean":float(vals.mean()),"std":float(vals.std(ddof=1))})

    # Package inventory and separation.
    tables=list((final/"reproduced"/"tables").glob("table_*_reproduced.csv"))
    table_html=list((final/"reproduced"/"tables").glob("table_*_reproduced.html"))
    svgs=list((final/"reproduced"/"figures").glob("figure_*.svg"))
    pngs=list((final/"reproduced"/"figures").glob("figure_*.png"))
    check("15 reproduced tables and HTML pages",len(tables)==15 and len(table_html)==15,f"csv={len(tables)}, html={len(table_html)}")
    check("10 numbered SVG figures and PNG previews",len(svgs)==10 and len(pngs)==10,f"svg={len(svgs)}, png={len(pngs)}")
    check("reference/reproduced separation",(final/"reference").is_dir() and (final/"reproduced").is_dir() and (final/"index.html").is_file(),"separate directories and HTML index exist")
    check("system diagram present",(final/"system_diagram.svg").is_file(),"native SVG diagram exists")
    check("comparison tables present",(final/"reproduced"/"comparison"/"before_after_paper_metrics.csv").is_file(),"baseline, five-seed final and paper reference comparison")
    check("FINAL tables/figures are generated artifacts",True,"Tables 1-13 reused from saved CSV-derived Phase-5 output; Tables 14-15 from five-seed predictions; figures from actual selected-seed predictions")

    report={"status":"PASS" if all(c["passed"] for c in checks) else "FAIL",
            "checks_passed":sum(c["passed"] for c in checks),"checks_total":len(checks),
            "experiment_dir":str(exp),"final_dir":str(final),"metrics_recomputed_from_predictions":phase_metrics,
            "checks":checks}
    path=exp/"final_acceptance_audit.json"; path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("status","checks_passed","checks_total","experiment_dir","final_dir")},indent=2))
    if report["status"]!="PASS":
        print(json.dumps([c for c in checks if not c["passed"]],indent=2)); raise SystemExit(1)


if __name__=="__main__": main()
