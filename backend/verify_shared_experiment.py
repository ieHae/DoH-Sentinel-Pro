"""Independently verify split, prediction and metric artifact alignment."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

APP=Path(__file__).resolve().parents[1]
OUT=APP/"research"/"shared_cascade_v1"
manifest=json.loads((OUT/"SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
results=json.loads((OUT/"RESULTS.json").read_text(encoding="utf-8"))
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
for name,digest in manifest["artifact_sha256"].items():
    assert sha(OUT/name)==digest, f"Artifact hash mismatch: {name}"
test=pd.read_csv(OUT/"locked_test_identities.csv")
assert len(test)==manifest["test_rows"] and test._fp.nunique()==len(test)
membership=pd.read_csv(OUT/"identity_partition_membership.csv.gz",dtype={"_fp":str})
test_ids=set(test._fp)
checks={}
for stage,prefix in ((1,"stage1"),(2,"stage2")):
    for source in ("baseline","full"):
        col=f"{source}_{prefix}_effective_fit"
        fit_ids=set(membership.loc[membership[col].astype(bool),"_fp"])
        assert not test_ids.intersection(fit_ids),f"Test overlap in {col}"
        validation_ids=set(membership.loc[membership.validation_partition.astype(bool),"_fp"])
        assert not test_ids.intersection(validation_ids),"Test overlap with validation"
        checks[col]={"fit_rows":len(fit_ids),"test_overlap":0}
for item in results["variants"]:
    variant=item["variant"]
    y=np.where(test._source.eq("l1-nondoh.csv"),0,np.where(test._source.eq("l2-benign.csv"),1,2)).astype(np.int8)
    pred=np.load(OUT/variant/"cascade_test_prediction.npy")
    assert len(pred)==len(y)==item["n"]
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    assert cm.sum()==len(y) and cm.tolist()==item["confusion_matrix"],f"3x3 matrix mismatch for {variant}"
    actual={"accuracy":accuracy_score(y,pred),"precision_macro":precision_score(y,pred,average="macro",zero_division=0),"recall_macro":recall_score(y,pred,average="macro",zero_division=0),"macro_f1":f1_score(y,pred,average="macro",zero_division=0),"malicious_precision":precision_score(y==2,pred==2,zero_division=0),"malicious_recall":recall_score(y==2,pred==2,zero_division=0),"malicious_f1":f1_score(y==2,pred==2,zero_division=0)}
    for metric,value in actual.items():assert abs(float(item[metric])-float(value))<1e-12,f"Metric mismatch {variant} {metric}"
    gate=pd.read_csv(OUT/variant/"layer1"/"test_predictions.csv")
    assert len(gate)==len(y) and gate["fingerprint"].tolist()==test["_fp"].tolist(),f"Layer1 IDs/order mismatch {variant}"
    missed=int(((y==2)&(gate.prediction.to_numpy()==1)).sum())
    assert missed==item["malicious_gate_missed_rows"],f"Gate misses mismatch {variant}"
checks["cascade_metrics"]={r["variant"]:{"rows":r["n"],"matrix_total":sum(map(sum,r["confusion_matrix"])),"malicious_gate_misses":r["malicious_gate_missed_rows"]} for r in results["variants"]}
checks["prior_checkpoint_reused"]=manifest["prior_checkpoints_reused"]
checks["test_used_for_selection"]=manifest["test_used_for_selection"]
assert not checks["prior_checkpoint_reused"] and not checks["test_used_for_selection"]
result={"verified_at_utc":pd.Timestamp.utcnow().isoformat(),"run_id":manifest["run_id"],"test_rows":len(test),"test_unique_ids":int(test._fp.nunique()),"fit_validation_test_disjoint":True,"predictions_and_all_3x3_metrics_recomputed_match":True,"prior_checkpoint_reused":False,"test_used_for_selection":False,"checks":checks,"pass":True}
output = APP / "runs" / "verify_shared_experiment.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"pass":True,"test_rows":len(test),"fit_validation_test_disjoint":True,"variants":len(results["variants"])}))
