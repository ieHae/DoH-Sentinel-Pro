"""Five-seed stability for prior-weighted direct3 calibration policy.

Seed list and policy are fixed in code before test evaluation. The same identity
locked CIRA test is reported for each seed; no test metric selects a seed or
threshold. Seed 27027 is the already verified first run; the remaining four
models are trained from the cached fit partition.
"""
from __future__ import print_function
import hashlib,json,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from train_direct3_rf import metrics,CLASS_NAMES,FEATURES

ROOT=pathlib.Path(__file__).resolve().parents[2]
CACHE=ROOT/"research/pro/direct3_benign_precision80_v1/partition_cache.npz"
BASE=ROOT/"research/pro/direct3_rf_v1"
FIRST=ROOT/"research/pro/direct3_benign_priorweighted_v1"
OUT=ROOT/"research/pro/direct3_priorweighted_seed_stability_v1"
SEEDS=[27027,27028,27029,27030,27031]
FLOOR=0.80

def split_cal(identity): return int(hashlib.sha256(("direct3-benign-operating-point-v1:"+identity).encode("ascii")).hexdigest()[:8],16)%2==0

def make_weights(y,target):
    counts={c:int((y==c).sum()) for c in range(3)}
    if min(counts.values())==0: raise ValueError("Missing class in validation partition")
    return np.asarray([target[int(v)]/counts[int(v)] for v in y],dtype=float)

def select_threshold(y,p,w):
    choices=[]
    for t in np.unique(np.concatenate(([0.],p,[1.0000001]))):
        s=p>=t
        if not s.any(): continue
        precision=float(w[s&(y==1)].sum()/w[s].sum())
        recall=float(((y==1)&s).sum()/max(1,int((y==1).sum())))
        if precision+1e-12>=FLOOR: choices.append((recall,precision,-float(t),float(t)))
    if not choices: raise RuntimeError("No policy threshold meets validation precision floor")
    return max(choices)

def weighted_model_metrics(y,pred,probs):
    m=metrics(y,pred,probs); cm=confusion_matrix(y,pred,labels=[0,1,2])
    m["non_doh_to_benign_fp"]=int(cm[0,1])
    m["non_doh_to_benign_fpr"]=float(cm[0,1]/max(1,int((y==0).sum())))
    m["malicious_false_negatives"]=int(cm[2,:2].sum())
    return m

def main():
    started=time.time(); OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.iterdir()): raise RuntimeError("Output directory is non-empty; refusing overwrite")
    d=np.load(CACHE,allow_pickle=False)
    xtr,ytr=d["xtr"],d["ytr"]; xva,yva,va_ids=d["xva"],d["yva"],d["va_ids"].astype(str)
    xte,yte,te_ids=d["xte"],d["yte"],d["te_ids"].astype(str)
    source=json.loads((BASE/"RESULT.json").read_text(encoding="utf-8"))
    target={int(c):int(v["validation"]) for c,v in source["protocol"]["source_totals_by_class_partition"].items()}
    cmask=np.asarray([split_cal(i) for i in va_ids]); pmask=~cmask
    calw=make_weights(yva[cmask],target); polw=make_weights(yva[pmask],target)
    base_test=np.load(BASE/"test_outputs.npz",allow_pickle=False)
    if not np.array_equal(te_ids,base_test["identity"].astype(str)) or not np.array_equal(yte,base_test["y_true"]): raise AssertionError("Locked test identity mismatch")
    rows=[]
    for seed in SEEDS:
        if seed==27027:
            prior=ROOT/"research/pro/direct3_benign_priorweighted_v1"
            result=json.loads((prior/"RESULT.json").read_text(encoding="utf-8"))
            z=np.load(prior/"test_predictions.npz",allow_pickle=False)
            probs=z["probabilities"]; pred=z["y_pred"].astype(int); threshold=float(result["policy_validation"]["selected_threshold"])
            val=json.loads((prior/"RESULT.json").read_text(encoding="utf-8"))["policy_validation"]
            model_hash=hashlib.sha256((prior/"model.joblib").read_bytes()).hexdigest()
        else:
            pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("classifier",RandomForestClassifier(n_estimators=180,max_features="sqrt",min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=1,random_state=seed))])
            pipe.fit(xtr,ytr)
            calibrated=CalibratedClassifierCV(base_estimator=pipe,method="sigmoid",cv="prefit")
            calibrated.fit(xva[cmask],yva[cmask],sample_weight=calw)
            vp=calibrated.predict_proba(xva[pmask]); chosen=select_threshold(yva[pmask],vp[:,1],polw); threshold=chosen[3]
            probs=calibrated.predict_proba(xte); pred=probs.argmax(axis=1); pred[probs[:,1]>=threshold]=1
            val={"weighted_precision":chosen[1],"benign_recall":chosen[0],"threshold":threshold}
            model_hash=""
            joblib.dump({"model":calibrated,"features":FEATURES,"class_names":CLASS_NAMES,"schema":"cira-28-direct3-v1","benign_threshold":threshold,"run_id":"direct3-priorweighted-seed-%d"%seed},OUT/("model_seed_%d.joblib"%seed),compress=3)
        m=weighted_model_metrics(yte,pred,probs)
        np.savez_compressed(OUT/("seed_%d_test.npz"%seed),y_true=yte,y_pred=pred,probabilities=probs,identity=te_ids)
        rows.append({"seed":seed,"threshold":threshold,"validation_weighted_benign_precision":val.get("weighted_precision",val.get("validation_weighted_precision")),"validation_benign_recall":val.get("benign_recall",val.get("validation_recall")),"test_metrics":m,"checkpoint_sha256":model_hash})
        print("seed",seed,"accuracy",round(m["accuracy"],6),"macro_f1",round(m["macro_f1"],6),"benign_P/R",round(m["per_class"]["Benign DoH"]["precision"],4),round(m["per_class"]["Benign DoH"]["recall"],4),flush=True)
    metric_paths=[("accuracy",lambda r:r["test_metrics"]["accuracy"]),("macro_f1",lambda r:r["test_metrics"]["macro_f1"]),("balanced_accuracy",lambda r:r["test_metrics"]["balanced_accuracy"]),("benign_precision",lambda r:r["test_metrics"]["per_class"]["Benign DoH"]["precision"]),("benign_recall",lambda r:r["test_metrics"]["per_class"]["Benign DoH"]["recall"]),("benign_f1",lambda r:r["test_metrics"]["per_class"]["Benign DoH"]["f1"]),("malicious_recall",lambda r:r["test_metrics"]["per_class"]["Malicious DoH"]["recall"]),("non_doh_to_benign_fp",lambda r:r["test_metrics"]["non_doh_to_benign_fp"])]
    summary={name:{"mean":float(np.mean([f(r) for r in rows])),"std_seed":float(np.std([f(r) for r in rows],ddof=1))} for name,f in metric_paths}
    out={"run_id":"pro-direct3-priorweighted-seed-stability-v1","status":"completed","seeds":SEEDS,"predeclared_policy":{"validation_precision_floor":FLOOR,"validation_class_prior":"full source validation counts, derived from source rows before 5k-per-class validation cap","calibration_and_policy_ids_disjoint":True,"threshold_selection":"maximize Benign DoH recall subject to weighted validation precision >= 0.80","test_used_for_seed_or_threshold_selection":False},"test_protocol":{"source_run":"pro-direct3-rf-v1","rows":len(yte),"identities_exact_match":True,"class_counts":{CLASS_NAMES[i]:int((yte==i).sum()) for i in range(3)}},"seed_results":rows,"summary_mean_and_sample_std":summary,"scope":"Same-source CIRA identity-grouped locked test; repeated fixed seeds estimate training/calibration stability, not external generalization.","runtime_seconds":time.time()-started}
    (OUT/"RESULT.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"run_id":out["run_id"],"summary":summary,"seconds":out["runtime_seconds"]},indent=2),flush=True)

if __name__=="__main__": main()
