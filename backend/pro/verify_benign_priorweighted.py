"""Independent integrity, validation-policy and metric verifier."""
from __future__ import print_function
import hashlib, json, pathlib
import numpy as np
from sklearn.metrics import confusion_matrix

import sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from train_direct3_rf import metrics

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUN=ROOT/"research/pro/direct3_benign_priorweighted_v1"
BASE=ROOT/"research/pro/direct3_rf_v1"
RESULT=json.loads((RUN/"RESULT.json").read_text(encoding="utf-8"))
checks=[]
def check(name,ok,detail=None): checks.append({"name":name,"passed":bool(ok),"detail":detail})
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

check("run_id",RESULT.get("run_id")=="pro-direct3-benign-priorweighted-v1")
check("test_not_used_for_selection",RESULT["protocol"]["test_used_for_selection"] is False)
candidate=np.load(RUN/"test_predictions.npz",allow_pickle=False)
baseline=np.load(BASE/"test_outputs.npz",allow_pickle=False)
check("test_identity_order_exact",np.array_equal(candidate["identity"].astype(str),baseline["identity"].astype(str)))
check("test_labels_exact",np.array_equal(candidate["y_true"],baseline["y_true"]))
policy=np.load(RUN/"validation_policy_outputs.npz",allow_pickle=False)
cal_ids=set((RUN/"calibration_identities.txt").read_text(encoding="ascii").splitlines())
pol_ids=set((RUN/"policy_identities.txt").read_text(encoding="ascii").splitlines())
test_ids=set(candidate["identity"].astype(str).tolist())
check("calibration_policy_disjoint",not (cal_ids&pol_ids))
check("validation_test_disjoint",not (cal_ids|pol_ids)&test_ids)
check("policy_ids_match_saved_outputs",pol_ids==set(policy["identity"].astype(str).tolist()))
weights=policy["weights"]; y=policy["y_true"]; p=policy["probabilities"][:,1]
threshold=float(RESULT["policy_validation"]["selected_threshold"])
sel=p>=threshold
wp=float(weights[sel&(y==1)].sum()/weights[sel].sum()) if sel.any() else 0.0
rec=float(((y==1)&sel).sum()/max(1,int((y==1).sum())))
floor=float(RESULT["protocol"]["predeclared_benign_precision_floor"])
viable=[]
for t in np.unique(np.concatenate(([0.0],p,[1.0000001]))):
    s=p>=t
    if not s.any(): continue
    pr=float(weights[s&(y==1)].sum()/weights[s].sum())
    rc=float(((y==1)&s).sum()/max(1,int((y==1).sum())))
    if pr+1e-12>=floor: viable.append((rc,pr,-float(t),float(t)))
best=max(viable) if viable else None
check("validation_precision_floor_met",wp+1e-12>=floor,{"observed":wp,"required":floor})
check("threshold_maximizes_validation_recall_under_precision_floor",best is not None and abs(best[3]-threshold)<1e-12,{"selected":threshold,"validation_optimum":None if best is None else best[3]})
pred=p*0
pred=p.astype(float)  # overwritten below to keep no shared reference with stored predictions
expected=p # no-op to make the probability provenance explicit
expected_labels=candidate["probabilities"].argmax(axis=1)
expected_labels[candidate["probabilities"][:,1]>=threshold]=1
check("test_predictions_match_frozen_threshold",np.array_equal(expected_labels,candidate["y_pred"]))
recomputed=metrics(candidate["y_true"],candidate["y_pred"],candidate["probabilities"])
reported=RESULT["metrics"]
check("test_accuracy_recomputed",abs(recomputed["accuracy"]-reported["accuracy"])<1e-12)
check("test_macro_f1_recomputed",abs(recomputed["macro_f1"]-reported["macro_f1"])<1e-12)
check("test_confusion_matrix_recomputed",recomputed["confusion_matrix_rows_true_cols_pred"]==reported["confusion_matrix_rows_true_cols_pred"])
baseline_metrics=metrics(baseline["y_true"],baseline["y_pred"].astype(int),baseline["probabilities"])
check("baseline_metrics_recomputed",abs(baseline_metrics["accuracy"]-RESULT["baseline_same_test_metrics"]["accuracy"])<1e-12)
check("source_test_candidate_test_same_count",len(candidate["identity"])==int(reported["n"]))
files=["RESULT.json","model.joblib","test_predictions.npz","validation_policy_outputs.npz","calibration_identities.txt","policy_identities.txt","test_identities.txt"]
report={"run_id":RESULT["run_id"],"status":"pass" if all(x["passed"] for x in checks) else "fail","checks":checks,"result_sha256":sha(RUN/"RESULT.json"),"model_sha256":sha(RUN/"model.joblib"),"artifact_sha256":{f:sha(RUN/f) for f in files},"scope":RESULT["scope"],"errors":[]}
(RUN.parents[2] / "runs").mkdir(parents=True, exist_ok=True)
(RUN.parents[2]/"runs"/"verify_priorweighted.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
if report["status"]!="pass": raise SystemExit(2)
