"""Paired five-seed comparison against original balanced-validation calibration.

For each seed the forest fit is identical; only probability calibration and
Benign decision policy differ. The fixed test is used only to report paired
results, never to choose seeds, weights, or thresholds.
"""
from __future__ import print_function
import json,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np,joblib
from sklearn.calibration import CalibratedClassifierCV
from train_direct3_rf import metrics,CLASS_NAMES

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUN=ROOT/"research/pro/direct3_priorweighted_seed_stability_v1"
BASE=ROOT/"research/pro/direct3_rf_v1"
CACHE=ROOT/"research/pro/direct3_benign_precision80_v1/partition_cache.npz"
OUT=ROOT/"research/pro/direct3_priorweighted_paired_comparison_v1"
SEEDS=[27027,27028,27029,27030,27031]

def main():
    t=time.time(); OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.iterdir()): raise RuntimeError("Output directory non-empty; refusing overwrite")
    cache=np.load(CACHE,allow_pickle=False); xva,yva=cache["xva"],cache["yva"]; xte,yte=cache["xte"],cache["yte"]
    ids=cache["te_ids"].astype(str); rows=[]; baseline_run=json.loads((BASE/"RESULT.json").read_text(encoding="utf-8"))
    for seed in SEEDS:
        if seed==27027:
            raw=np.load(BASE/"test_outputs.npz",allow_pickle=False); probs=raw["probabilities"]; pred=raw["y_pred"].astype(int)
            model_sha=joblib.hash  if False else "existing verified pro-direct3-rf-v1 model"
        else:
            candidate=joblib.load(RUN/("model_seed_%d.joblib"%seed))
            base=candidate["model"].calibrated_classifiers_[0].base_estimator
            calibrator=CalibratedClassifierCV(base_estimator=base,method="sigmoid",cv="prefit")
            calibrator.fit(xva,yva)  # original policy: balanced capped validation, no prior weights
            probs=calibrator.predict_proba(xte); pred=probs.argmax(axis=1)
            model_sha="balanced-validation calibration; fixed seed %d"%seed
        candidate_z=np.load(RUN/("seed_%d_test.npz"%seed),allow_pickle=False)
        if not np.array_equal(candidate_z["identity"].astype(str),ids) or not np.array_equal(candidate_z["y_true"],yte): raise AssertionError("Paired test identity mismatch")
        m=metrics(yte,pred,probs)
        np.savez_compressed(OUT/("seed_%d_test.npz"%seed),y_true=yte,y_pred=pred,probabilities=probs,identity=ids)
        rows.append({"seed":seed,"baseline_metrics":m,"priorweighted_metrics":json.loads(json.dumps(next(x for x in json.loads((RUN/"RESULT.json").read_text(encoding="utf-8"))["seed_results"] if x["seed"]==seed)["test_metrics"]))})
        print("paired seed",seed,"baseline macro-F1",round(m["macro_f1"],6),"candidate macro-F1",round(rows[-1]["priorweighted_metrics"]["macro_f1"],6),flush=True)
    metrics_to_compare=["accuracy","macro_f1","weighted_f1","balanced_accuracy","mcc"]
    classes=["Non-DoH","Benign DoH","Malicious DoH"]
    for c in classes:
        metrics_to_compare.extend(["per_class.%s.precision"%c,"per_class.%s.recall"%c,"per_class.%s.f1"%c])
    def value(m,path):
        for k in path.split("."):m=m[k]
        return float(m)
    summary={}
    for field in metrics_to_compare:
        b=np.asarray([value(r["baseline_metrics"],field) for r in rows]); q=np.asarray([value(r["priorweighted_metrics"],field) for r in rows]); d=q-b
        summary[field]={"baseline_mean":float(b.mean()),"baseline_std_seed":float(b.std(ddof=1)),"candidate_mean":float(q.mean()),"candidate_std_seed":float(q.std(ddof=1)),"paired_delta_mean":float(d.mean()),"paired_delta_std_seed":float(d.std(ddof=1))}
    out={"run_id":"pro-direct3-priorweighted-paired-comparison-v1","status":"completed","seeds":SEEDS,"comparison":"same RF fit seed, same identity fit/validation/test; original sigmoid calibration on 15k-per-class-capped validation vs prevalence-weighted calibration and validation-selected benign threshold","baseline_seed_27027_matches_existing_direct3":True,"test_used_for_selection":False,"paired_results":rows,"summary":summary,"scope":"Same-source CIRA identity-grouped locked test; paired comparison isolates calibration and decision-policy changes, not independent cross-dataset generalization.","runtime_seconds":time.time()-t}
    (OUT/"RESULT.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"run_id":out["run_id"],"summary":{k:v for k,v in summary.items() if k in ("accuracy","macro_f1","balanced_accuracy","per_class.Benign DoH.precision","per_class.Benign DoH.recall","per_class.Malicious DoH.recall")},"seconds":out["runtime_seconds"]},indent=2),flush=True)

if __name__=="__main__": main()
