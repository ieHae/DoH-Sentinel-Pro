"""Prior-aware benign threshold using existing identity-disjoint cache.

The direct3 RF training run caps validation at 5,000 rows per class, so its
validation sample is not prevalence-representative. This candidate reweights
calibration and policy validation to the full source validation class counts.
It reuses the same fit model and exact locked test identities; test is evaluated
only after the operating point is frozen.
"""
from __future__ import print_function
import json, pathlib, sys, time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
from train_direct3_rf import metrics, CLASS_NAMES, FEATURES
from evaluation_metrics import multiclass_metrics_with_abstention

ROOT=pathlib.Path(__file__).resolve().parents[2]
SOURCE=ROOT/"research/pro/direct3_benign_precision80_v1"
BASE=ROOT/"research/pro/direct3_rf_v1"
OUT=ROOT/"research/pro/direct3_benign_priorweighted_v1"
FLOOR=0.80

def precision_weights(y, probs, weights, threshold):
    selected=probs>=threshold
    if not selected.any(): return 0.0
    true_positive=selected & (y==1)
    return float(weights[true_positive].sum()/weights[selected].sum())

def main():
    started=time.time(); OUT.mkdir(parents=True,exist_ok=True)
    cache=np.load(SOURCE/"partition_cache.npz",allow_pickle=False)
    xva,yva,ids=cache["xva"],cache["yva"],cache["va_ids"].astype(str)
    xte,yte,te_ids=cache["xte"],cache["yte"],cache["te_ids"].astype(str)
    split=np.asarray([int(__import__('hashlib').sha256(("direct3-benign-operating-point-v1:"+i).encode("ascii")).hexdigest()[:8],16)%2 for i in ids])
    cal,policy=split==0,split==1
    if np.any(set(ids[cal])&set(ids[policy])): raise AssertionError("Calibration/policy identities overlap")
    source=json.loads((BASE/"RESULT.json").read_text(encoding="utf-8"))
    natural={int(k):int(v["validation"]) for k,v in source["protocol"]["source_totals_by_class_partition"].items()}
    def weights_for(y, target_counts):
        sample={c:int((y==c).sum()) for c in range(3)}
        if min(sample.values())==0: raise ValueError("Missing class in calibration/selection split")
        return np.asarray([target_counts[int(label)]/sample[int(label)] for label in y],dtype=float)
    calibration_weights=weights_for(yva[cal],natural)
    policy_weights=weights_for(yva[policy],natural)
    previous=joblib.load(SOURCE/"model.joblib")
    # Preserve the exactly same fit-trained RF; only recalibrate its output scale.
    calibrated_base=previous["model"].calibrated_classifiers_[0].base_estimator
    recal=CalibratedClassifierCV(base_estimator=calibrated_base,method="sigmoid",cv="prefit")
    recal.fit(xva[cal],yva[cal],sample_weight=calibration_weights)
    policy_probs=recal.predict_proba(xva[policy])
    candidates=np.unique(np.concatenate(([0.0],policy_probs[:,1],[1.0000001])))
    viable=[]
    for threshold in candidates:
        selected=policy_probs[:,1]>=threshold
        if not selected.any(): continue
        precision=precision_weights(yva[policy],policy_probs[:,1],policy_weights,float(threshold))
        tp=int(((yva[policy]==1)&selected).sum())
        recall=tp/max(1,int((yva[policy]==1).sum()))
        if precision+1e-12>=FLOOR:
            viable.append((recall,precision,-float(threshold),float(threshold),int(selected.sum())))
    if not viable: raise RuntimeError("No prevalence-weighted validation threshold reaches 0.80 precision")
    best=max(viable); threshold=best[3]
    test_probs=recal.predict_proba(xte); test_pred=test_probs.argmax(axis=1); test_pred[test_probs[:,1]>=threshold]=1
    m=metrics(yte,test_pred,test_probs)
    cm=confusion_matrix(yte,test_pred,labels=[0,1,2])
    m["benign_operating_point"]={"threshold":threshold,"predeclared_precision_floor":FLOOR,
      "validation_weighted_precision":best[1],"validation_recall":best[0],
      "test_precision":m["per_class"]["Benign DoH"]["precision"],"test_recall":m["per_class"]["Benign DoH"]["recall"],
      "test_non_doh_to_benign_false_positives":int(cm[0,1]),"test_non_doh_false_positive_rate_to_benign":float(cm[0,1]/max(1,int((yte==0).sum())))}
    baseline=np.load(BASE/"test_outputs.npz",allow_pickle=False)
    if not np.array_equal(te_ids,baseline["identity"].astype(str)) or not np.array_equal(yte,baseline["y_true"]):
        raise AssertionError("Test rows/labels differ from the locked baseline identities")
    base_metrics=metrics(yte,baseline["y_pred"].astype(int),baseline["probabilities"])
    deployed=joblib.load(BASE/"model.joblib")
    ood_scores=deployed["ood_detector"].score_samples(np.nan_to_num(xte,nan=0.0,posinf=0.0,neginf=0.0))
    unknown=ood_scores<float(deployed["ood_threshold"])
    operational=multiclass_metrics_with_abstention(yte,np.where(unknown,3,test_pred),class_labels=(0,1,2),abstain_label=3,malicious_label=2)
    cap=SOURCE/"partition_cache.npz"
    result={"run_id":"pro-direct3-benign-priorweighted-v1","status":"completed",
      "protocol":{"source_run":"pro-direct3-rf-v1","identity_split":"direct3-benign-operating-point-v1 deterministic hash; calibration and policy validation are disjoint","test_identity_match":"exact","test_used_for_selection":False,"validation_caps":{"Non-DoH":5000,"Benign DoH":5000,"Malicious DoH":5000},"natural_full_validation_counts":{CLASS_NAMES[c]:natural[c] for c in range(3)},"predeclared_benign_precision_floor":FLOOR,"objective":"maximize benign recall among thresholds meeting prevalence-weighted validation precision floor"},
      "calibration":{"sample_counts":{CLASS_NAMES[c]:int((yva[cal]==c).sum()) for c in range(3)},"importance_weights":"full source validation class count / sampled calibration class count","weighted_counts_used_for_prior":{CLASS_NAMES[c]:natural[c] for c in range(3)}},
      "policy_validation":{"sample_counts":{CLASS_NAMES[c]:int((yva[policy]==c).sum()) for c in range(3)},"selected_threshold":threshold,"selected_rows":best[4],"weighted_precision":best[1],"unweighted_benign_recall":best[0],"empirical_threshold_count":len(candidates)},
      "baseline_same_test_metrics":base_metrics,"metrics":m,"operational_metrics_unknown_as_error":operational,"decision":"evaluate_candidate_before_activation; test metrics are reported once and do not change the threshold",
      "artifacts":{"test_predictions":"test_predictions.npz","validation_policy_outputs":"validation_policy_outputs.npz","calibration_identities":"calibration_identities.txt","policy_identities":"policy_identities.txt","test_identities":"test_identities.txt","model":"model.joblib","partition_cache":"../direct3_benign_precision80_v1/partition_cache.npz"},"runtime_seconds":time.time()-started,
      "scope":"Same-source identity-grouped CIRA candidate, not external validation. Validation class prior is restored by source partition counts; test identities match direct3_rf_v1 exactly."}
    np.savez_compressed(OUT/"test_predictions.npz",y_true=yte,y_pred=test_pred,probabilities=test_probs,identity=te_ids,unknown=unknown,ood_scores=ood_scores)
    np.savez_compressed(OUT/"validation_policy_outputs.npz",y_true=yva[policy],probabilities=policy_probs,identity=ids[policy],weights=policy_weights)
    (OUT/"calibration_identities.txt").write_text("\n".join(ids[cal])+"\n",encoding="ascii")
    (OUT/"policy_identities.txt").write_text("\n".join(ids[policy])+"\n",encoding="ascii")
    (OUT/"test_identities.txt").write_text("\n".join(te_ids)+"\n",encoding="ascii")
    baseline_result=json.loads((BASE/"RESULT.json").read_text(encoding="utf-8"))
    joblib.dump({"model":recal,"ood_detector":deployed["ood_detector"],"ood_threshold":float(deployed["ood_threshold"]),"features":FEATURES,"class_names":CLASS_NAMES,"schema":"cira-28-direct3-v1","benign_threshold":threshold,"run_id":result["run_id"],"feature_importance":baseline_result["model"]["feature_importance"]["values"]},OUT/"model.joblib",compress=3)
    (OUT/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"run_id":result["run_id"],"threshold":threshold,"validation_weighted_precision":best[1],"validation_recall":best[0],"baseline_benign":base_metrics["per_class"]["Benign DoH"],"candidate_benign":m["per_class"]["Benign DoH"],"confusion_matrix":cm.tolist()},indent=2),flush=True)

if __name__=="__main__": main()
