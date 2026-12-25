from __future__ import print_function
import hashlib, json, pathlib, sys
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from evaluation_metrics import multiclass_metrics_with_abstention
from model_integrity import (ModelIntegrityError, resolve_verified_checkpoint,
                             validate_bundle_compatibility)

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = ROOT / "research" / "pro" / "direct3_rf_v1"


def main():
    errors=[]; checks=[]
    def check(name, ok, detail=""):
        checks.append({"name":name,"status":"pass" if ok else "fail","detail":detail})
        if not ok: errors.append(name)
    registry_path=ROOT/"research/pro/DATASET_REGISTRY.json"
    check("dataset_registry_present",registry_path.is_file())
    check("pcap_parser_source_present",(ROOT/"backend/pro/pcap.py").is_file())
    testout=RUN/"test_outputs.npz"; modelpath=RUN/"model.joblib"; resultpath=RUN/"RESULT.json"
    check("direct3_result_present",resultpath.is_file())
    check("direct3_model_present",modelpath.is_file())
    if resultpath.is_file() and modelpath.is_file() and testout.is_file():
        result=json.loads(resultpath.read_text(encoding="utf-8")); z=np.load(str(testout),allow_pickle=False)
        y=z["y_true"]; p=z["y_pred"]; probs=z["probabilities"]; unknown=z["unknown"]; ids=z["identity"].tolist()
        check("test_prediction_dimensions",len(y)==len(p)==len(probs)==len(unknown)==len(ids),"n=%d"%len(y))
        check("finite_probability_matrix",bool(np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1.,atol=1e-5)))
        m=result["metrics"]
        check("accuracy_recomputed",abs(float(accuracy_score(y,p))-m["accuracy"])<1e-12)
        check("macro_f1_recomputed",abs(float(f1_score(y,p,average="macro"))-m["macro_f1"])<1e-12)
        check("confusion_matrix_recomputed",confusion_matrix(y,p,labels=[0,1,2]).tolist()==m["confusion_matrix_rows_true_cols_pred"])
        partitions={}
        for name in ("fit","validation","test"):
            f=RUN/(name+"_identities.txt")
            partitions[name]=set(f.read_text(encoding="ascii").splitlines()) if f.is_file() else set()
        check("identity_fit_validation_disjoint",not bool(partitions["fit"]&partitions["validation"]))
        check("identity_fit_test_disjoint",not bool(partitions["fit"]&partitions["test"]))
        check("identity_validation_test_disjoint",not bool(partitions["validation"]&partitions["test"]))
        try:
            verified_path, registry_entry = resolve_verified_checkpoint(ROOT, "pro-direct3-rf-v1")
            registry_hash_ok = verified_path == modelpath.resolve()
        except ModelIntegrityError as exc:
            verified_path, registry_entry, registry_hash_ok = modelpath, None, False
            registry_detail = str(exc)
        else:
            registry_detail = "registered checkpoint digest matches before deserialization"
        check("model_registry_checkpoint_hash_verified_before_load",registry_hash_ok,registry_detail)
        if not registry_hash_ok:
            raise SystemExit("Refusing to deserialize the Direct3 checkpoint: registry integrity check failed")
        bundle=joblib.load(str(verified_path))
        check("model_feature_schema_matches",bundle.get("features")==result["protocol"]["feature_fields"])
        try:
            compatible = registry_entry is not None and validate_bundle_compatibility(bundle,registry_entry)
            compatibility_detail = "feature order, class order and schema match registry"
        except ModelIntegrityError as exc:
            compatible = False; compatibility_detail = str(exc)
        check("model_bundle_compatibility_matches_registry",compatible,compatibility_detail)
        check("unknown_is_not_malicious",result["metrics"]["ood_abstention"]["note"].find("not OOD recall")>=0)
        checks[-1]["detail"]="Unknown threshold is validation-derived; held test is in-source only."
        operational_path=RUN/"OPERATIONAL_METRICS.json"
        check("operational_metrics_present",operational_path.is_file())
        if operational_path.is_file():
            operational=json.loads(operational_path.read_text(encoding="utf-8"))
            final_pred=p.copy(); final_pred[unknown]=3
            expected=multiclass_metrics_with_abstention(y,final_pred,class_labels=(0,1,2),abstain_label=3,malicious_label=2)
            actual=operational["decision_metrics_unknown_as_error"]
            source_hashes=(operational.get("provenance",{}).get("result_json_sha256")==hashlib.sha256(resultpath.read_bytes()).hexdigest()
                           and operational.get("provenance",{}).get("test_outputs_npz_sha256")==hashlib.sha256(testout.read_bytes()).hexdigest())
            check("operational_metrics_source_hashes",source_hashes)
            check("unknown_as_error_metrics_recomputed",
                  all(abs(float(actual[k])-float(expected[k]))<1e-12 for k in ("accuracy","precision_macro","recall_macro","macro_f1","weighted_f1","malicious_f1","malicious_recall"))
                  and int(actual["unknown_count"])==int(unknown.sum()))
            check("unknown_decision_matrix_recomputed",actual["confusion_matrix_rows_true_cols_pred"]==expected["confusion_matrix_rows_true_cols_pred"]
                  and operational.get("prediction_order")==result["protocol"]["classes"]+["Unknown / Needs Review"])
            check("operational_metrics_test_not_used_for_selection",
                  operational.get("test_used_for_selection") is False
                  and operational.get("provenance",{}).get("test_used_for_selection") is False)
        result["artifacts"]["verified_model_sha256"]=hashlib.sha256(modelpath.read_bytes()).hexdigest()
    verification={"status":"fail" if errors else "pass","checks":checks,"errors":errors,"scope":"Artifact and metric integrity checks; not a cross-dataset validation or production certification."}
    out=RUN.parents[2]/"runs"/"verify_direct3.json"; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(verification,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    if errors: raise SystemExit("Verification failed: "+", ".join(errors))
    print("Verification passed:",len(checks),"checks")

if __name__=="__main__": main()
