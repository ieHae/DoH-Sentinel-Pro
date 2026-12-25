"""Validation-only benign operating-point candidate for direct3 RF.

Uses the existing identity-hash partitions. The calibration and threshold
selection halves are identity-disjoint. A predeclared >=0.80 Benign DoH
precision constraint is enforced on the threshold-selection half. The locked
test partition is evaluated once after the threshold is frozen.
"""
from __future__ import print_function
import hashlib, json, pathlib, time
import sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from train_direct3_rf import load_partitions, metrics, FEATURES, CLASS_NAMES

ROOT=pathlib.Path(__file__).resolve().parents[2]
BASE=ROOT/"research/pro/direct3_rf_v1"
OUT=ROOT/"research/pro/direct3_benign_precision80_v1"
PRECISION_FLOOR=0.80

def policy_split(identity):
    return int(hashlib.sha256(("direct3-benign-operating-point-v1:"+identity).encode("ascii")).hexdigest()[:8],16)%2

def choose_threshold(y, p):
    candidates=np.unique(np.concatenate(([0.0],p,[1.0000001])))
    valid=[]
    for threshold in candidates:
        selected=p>=threshold
        n=int(selected.sum())
        if not n: continue
        tp=int(((y==1)&selected).sum())
        precision=tp/n
        if precision+1e-12>=PRECISION_FLOOR:
            recall=tp/max(1,int((y==1).sum()))
            valid.append((recall,precision,-float(threshold),float(threshold),n))
    if not valid: raise RuntimeError("No validation threshold met the predeclared precision floor")
    best=max(valid)
    return best[3],{"validation_selected":best[4],"validation_precision":best[1],
                    "validation_recall":best[0],"candidate_thresholds":len(candidates)}

def apply(y, probs, threshold):
    pred=probs.argmax(axis=1)
    benign=probs[:,1]>=threshold
    pred[benign]=1
    return pred

def main():
    t=time.time(); OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"partition_cache.npz"
    if cache.is_file():
        d=np.load(cache,allow_pickle=False)
        xtr,ytr,fit_ids=d["xtr"],d["ytr"],d["fit_ids"].astype(str).tolist()
        xva,yva,va_ids=d["xva"],d["yva"],d["va_ids"].astype(str).tolist()
        xte,yte,te_ids=d["xte"],d["yte"],d["te_ids"].astype(str).tolist()
    else:
        if any(OUT.iterdir()): raise RuntimeError("Output directory already contains artifacts; refusing overwrite")
        parts,_=load_partitions()
        xtr,ytr,fit_ids=parts["fit"]; xva,yva,va_ids=parts["validation"]; xte,yte,te_ids=parts["test"]
        np.savez_compressed(cache,xtr=xtr,ytr=ytr,fit_ids=np.asarray(fit_ids),xva=xva,yva=yva,va_ids=np.asarray(va_ids),xte=xte,yte=yte,te_ids=np.asarray(te_ids))
    calibration=np.asarray([policy_split(i)==0 for i in va_ids])
    policy=~calibration
    if len(set(np.asarray(va_ids)[calibration])&set(np.asarray(va_ids)[policy])):
        raise AssertionError("Calibration and threshold-selection identities overlap")
    pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),
        ("classifier",RandomForestClassifier(n_estimators=180,max_features="sqrt",min_samples_leaf=2,
            class_weight="balanced_subsample",n_jobs=1,random_state=27027))])
    pipe.fit(xtr,ytr)
    calibrated=CalibratedClassifierCV(base_estimator=pipe,method="sigmoid",cv="prefit")
    calibrated.fit(xva[calibration],yva[calibration])
    policy_probs=calibrated.predict_proba(xva[policy])
    threshold,selection=choose_threshold(yva[policy],policy_probs[:,1])
    test_probs=calibrated.predict_proba(xte)
    test_pred=apply(yte,test_probs,threshold)
    m=metrics(yte,test_pred,test_probs)
    m["benign_operating_point"]={"target":"maximize validation recall subject to validation precision >= 0.80",
        "threshold":threshold,"validation_selection":selection,
        "test_benign_precision":m["per_class"]["Benign DoH"]["precision"],
        "test_benign_recall":m["per_class"]["Benign DoH"]["recall"],
        "test_non_doh_to_benign_false_positives":int(confusion_matrix(yte,test_pred,labels=[0,1,2])[0,1]),
        "test_non_doh_false_positive_rate_to_benign":float(confusion_matrix(yte,test_pred,labels=[0,1,2])[0,1]/max(1,(yte==0).sum()))}
    baseline=np.load(BASE/"test_outputs.npz",allow_pickle=False)
    if not np.array_equal(np.asarray(te_ids,dtype=str),baseline["identity"].astype(str)):
        raise AssertionError("Candidate test identities do not exactly match the frozen baseline test")
    base_pred=baseline["y_pred"].astype(int)
    baseline_metrics=metrics(yte,base_pred,baseline["probabilities"])
    result={"run_id":"pro-direct3-benign-precision80-v1","status":"completed",
      "protocol":{"source_run":"pro-direct3-rf-v1","test_identity_match":"exact","threshold_selection":"validation-only; calibration and policy-selection identities disjoint by deterministic hash","test_used_for_selection":False,"classes":CLASS_NAMES,"features":FEATURES,"predeclared_precision_floor":PRECISION_FLOOR,"objective":"maximize Benign DoH recall among empirical thresholds meeting validation Benign DoH precision floor"},
      "calibration":{"identity_count":int(calibration.sum()),"class_counts":{CLASS_NAMES[i]:int((yva[calibration]==i).sum()) for i in range(3)}},
      "policy_validation":{"identity_count":int(policy.sum()),"class_counts":{CLASS_NAMES[i]:int((yva[policy]==i).sum()) for i in range(3)},"selected_threshold":threshold,"selection":selection},
      "baseline_same_test_metrics":baseline_metrics,"metrics":m,
      "artifacts":{"test_predictions":"test_predictions.npz","validation_policy_outputs":"validation_policy_outputs.npz","calibration_identities":"calibration_identities.txt","policy_identities":"policy_identities.txt","test_identities":"test_identities.txt"},
      "runtime_seconds":time.time()-t,
      "scope":"Same-source CIRA identity-grouped three-class candidate; not external validation. Threshold is selected only on the policy-validation subset and test identities exactly match direct3_rf_v1."}
    np.savez_compressed(OUT/"test_predictions.npz",y_true=yte,y_pred=test_pred,probabilities=test_probs,identity=np.asarray(te_ids))
    np.savez_compressed(OUT/"validation_policy_outputs.npz",y_true=yva[policy],probabilities=policy_probs,identity=np.asarray(va_ids)[policy])
    (OUT/"calibration_identities.txt").write_text("\n".join(np.asarray(va_ids)[calibration])+"\n",encoding="ascii")
    (OUT/"policy_identities.txt").write_text("\n".join(np.asarray(va_ids)[policy])+"\n",encoding="ascii")
    (OUT/"test_identities.txt").write_text("\n".join(te_ids)+"\n",encoding="ascii")
    joblib.dump({"model":calibrated,"features":FEATURES,"class_names":CLASS_NAMES,"schema":"cira-28-direct3-v1","benign_threshold":threshold,"run_id":result["run_id"]},OUT/"model.joblib",compress=3)
    (OUT/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"run_id":result["run_id"],"threshold":threshold,"baseline":baseline_metrics["per_class"]["Benign DoH"],"candidate":m["per_class"]["Benign DoH"],"confusion_matrix":m["confusion_matrix_rows_true_cols_pred"],"seconds":result["runtime_seconds"]},indent=2),flush=True)

if __name__=="__main__": main()
