import hashlib, json, pathlib, datetime

ROOT=pathlib.Path(__file__).resolve().parents[2]
RUN=ROOT/"research/pro/direct3_rf_v1"
MODEL=RUN/"model.joblib"
RESULT=RUN/"RESULT.json"
PRE=RUN/"PREPROCESSING.json"
REG=ROOT/"research/pro/model_registry.json"

def main():
    if not MODEL.is_file() or not RESULT.is_file(): raise SystemExit("Train direct3 model first")
    result=json.loads(RESULT.read_text(encoding="utf-8")); bundle=__import__("joblib").load(str(MODEL)); pipe=bundle["model"].calibrated_classifiers_[0].base_estimator
    prep={"schema":"cira-28-direct3-v1","features":bundle["features"],"imputer":"median fitted on fit partition only","imputer_statistics":{f:float(v) for f,v in zip(bundle["features"],pipe.named_steps["imputer"].statistics_)},"probability_calibration":"sigmoid fitted on validation partition only","unknown_detector":"IsolationForest trained on fit partition; threshold is validation 1st percentile","normalization":"none; Random Forest uses numeric features directly"}
    PRE.write_text(json.dumps(prep,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    entry={"registry_version":1,"model_id":"pro-direct3-rf-v1","version":"1.0.0","status":"candidate_not_default","created_utc":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"family":result["model"]["family"],"dataset_version":"CIRA-CIC-DoHBrw-2020 local source files; see DATASET_REGISTRY.json and run manifest","feature_schema":"cira-28-direct3-v1","feature_count":len(bundle["features"]),"training_configuration":result["model"]["parameters"],"checkpoint":"research/pro/direct3_rf_v1/model.joblib","checkpoint_sha256":hashlib.sha256(MODEL.read_bytes()).hexdigest(),"preprocessing":"research/pro/direct3_rf_v1/PREPROCESSING.json","validation_policy":result["protocol"]["validation_use"],"evaluation_metrics":result["metrics"],"lineage":{"run_id":result["run_id"],"test_used_for_selection":False,"status":"same-source in-dataset; deterministic split is disjoint within this run, source data were previously studied, not external/generalization"},"compatibility":{"input_features":bundle["features"],"class_order":bundle["class_names"],"schema":"cira-28-direct3-v1"},"rollback_target":"Existing DT027 two-stage model registry remains unchanged and is not overwritten."}
    registry={"registry_version":1,"active_model":"legacy-five-model-cascade","candidate_models":[entry],"activation_policy":"Candidate models remain opt-in until full acceptance; never auto-activate after training.","rollback":{"available":True,"target":"legacy-five-model-cascade","source":"models/registry.json"}}
    REG.write_text(json.dumps(registry,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Wrote model registry",REG)

if __name__=="__main__":main()
