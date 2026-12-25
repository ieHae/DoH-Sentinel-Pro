"""Recompute seed stability, locked-test metrics and validation-only thresholds."""
from __future__ import print_function
import hashlib,json,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np,joblib
from train_direct3_rf import metrics,CLASS_NAMES

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUN=ROOT/"research/pro/direct3_priorweighted_seed_stability_v1"
BASE=ROOT/"research/pro/direct3_rf_v1"
FIRST=ROOT/"research/pro/direct3_benign_priorweighted_v1"
CACHE=ROOT/"research/pro/direct3_benign_precision80_v1/partition_cache.npz"
result=json.loads((RUN/"RESULT.json").read_text(encoding="utf-8")); data=np.load(CACHE,allow_pickle=False)
xva,yva,ids=data["xva"],data["yva"],data["va_ids"].astype(str)
xte,yte,teids=data["xte"],data["yte"],data["te_ids"].astype(str)
cmask=np.asarray([int(hashlib.sha256(("direct3-benign-operating-point-v1:"+i).encode("ascii")).hexdigest()[:8],16)%2==0 for i in ids]); pmask=~cmask
base=json.loads((BASE/"RESULT.json").read_text(encoding="utf-8")); target={int(c):int(v["validation"]) for c,v in base["protocol"]["source_totals_by_class_partition"].items()}
expected_features=base["protocol"]["feature_fields"]
counts={c:int((yva[pmask]==c).sum()) for c in range(3)}; weights=np.asarray([target[int(v)]/counts[int(v)] for v in yva[pmask]],dtype=float)
policy_ids=ids[pmask]
base_npz=np.load(BASE/"test_outputs.npz",allow_pickle=False)
checks=[]
def check(name,ok,detail=None): checks.append({"name":name,"passed":bool(ok),"detail":detail})
def pick(y,p,w,floor):
    possible=[]
    for t in np.unique(np.concatenate(([0.],p,[1.0000001]))):
        s=p>=t
        if not s.any(): continue
        precision=float(w[s&(y==1)].sum()/w[s].sum())
        recall=float(((y==1)&s).sum()/max(1,int((y==1).sum())))
        if precision+1e-12>=floor: possible.append((recall,precision,-float(t),float(t)))
    return max(possible) if possible else None
all_ids=[]; per_seed=[]
for row in result["seed_results"]:
    seed=int(row["seed"]); z=np.load(RUN/("seed_%d_test.npz"%seed),allow_pickle=False)
    check("seed_%d_test_identity_order"%seed,np.array_equal(z["identity"].astype(str),teids) and np.array_equal(z["identity"].astype(str),base_npz["identity"].astype(str)))
    check("seed_%d_test_labels"%seed,np.array_equal(z["y_true"],yte) and np.array_equal(z["y_true"],base_npz["y_true"]))
    if seed==27027: model_path=FIRST/"model.joblib"
    else: model_path=RUN/("model_seed_%d.joblib"%seed)
    item=joblib.load(model_path); model=item["model"]; probs=model.predict_proba(xva[pmask]); optimum=pick(yva[pmask],probs[:,1],weights,0.80)
    check("seed_%d_checkpoint_schema"%seed,item.get("features")==expected_features and item.get("schema")=="cira-28-direct3-v1")
    check("seed_%d_policy_threshold_recomputed"%seed,optimum is not None and abs(float(row["threshold"])-optimum[3])<1e-12,{"saved":row["threshold"],"recomputed":None if optimum is None else optimum[3],"weighted_precision":None if optimum is None else optimum[1]})
    check("seed_%d_validation_floor"%seed,optimum is not None and optimum[1]+1e-12>=0.80)
    pred=z["probabilities"].argmax(axis=1); pred[z["probabilities"][:,1]>=float(row["threshold"])]=1
    check("seed_%d_predictions_recomputed"%seed,np.array_equal(pred,z["y_pred"]))
    recomputed=metrics(z["y_true"],z["y_pred"],z["probabilities"])
    check("seed_%d_metrics_recomputed"%seed,abs(recomputed["accuracy"]-row["test_metrics"]["accuracy"])<1e-12 and recomputed["confusion_matrix_rows_true_cols_pred"]==row["test_metrics"]["confusion_matrix_rows_true_cols_pred"])
    row_copy={"seed":seed,"accuracy":recomputed["accuracy"],"macro_f1":recomputed["macro_f1"],"balanced_accuracy":recomputed["balanced_accuracy"],"benign_precision":recomputed["per_class"]["Benign DoH"]["precision"],"benign_recall":recomputed["per_class"]["Benign DoH"]["recall"],"benign_f1":recomputed["per_class"]["Benign DoH"]["f1"],"malicious_recall":recomputed["per_class"]["Malicious DoH"]["recall"],"non_doh_to_benign_fp":int(recomputed["confusion_matrix_rows_true_cols_pred"][0][1])}
    per_seed.append(row_copy); all_ids.extend(policy_ids.tolist())
check("fixed_seed_list",[int(x["seed"]) for x in result["seed_results"]]==result["seeds"] and len(result["seeds"])==5)
check("all_seeds_same_locked_test",all(np.array_equal(np.load(RUN/("seed_%d_test.npz"%int(r["seed"])),allow_pickle=False)["identity"].astype(str),teids) for r in result["seed_results"]))
summary={}
for key in ("accuracy","macro_f1","balanced_accuracy","benign_precision","benign_recall","benign_f1","malicious_recall","non_doh_to_benign_fp"):
    values=[float(x[key]) for x in per_seed]
    summary[key]={"mean":float(np.mean(values)),"std_seed":float(np.std(values,ddof=1))}
for key,value in summary.items():
    saved=result["summary_mean_and_sample_std"][key]
    check("summary_%s_recomputed"%key,abs(value["mean"]-saved["mean"])<1e-12 and abs(value["std_seed"]-saved["std_seed"])<1e-12)
check("test_not_used_for_selection",result["predeclared_policy"]["test_used_for_seed_or_threshold_selection"] is False)
report={"run_id":result["run_id"],"status":"pass" if all(c["passed"] for c in checks) else "fail","checks":checks,"locked_test_identity_count":len(teids),"locked_test_identity_sha256":hashlib.sha256("\n".join(teids).encode("ascii")).hexdigest(),"result_sha256":hashlib.sha256((RUN/"RESULT.json").read_bytes()).hexdigest(),"errors":[],"scope":result["scope"]}
(RUN.parents[2] / "runs").mkdir(parents=True, exist_ok=True)
(RUN.parents[2]/"runs"/"verify_priorweighted_seeds.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
if report["status"]!="pass": raise SystemExit(2)
