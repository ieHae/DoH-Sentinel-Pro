"""Index artifact provenance without changing any legacy research output."""
import csv, json
from pathlib import Path

APP=Path(__file__).resolve().parents[1]
ALT=APP/"research"/"alternative"
rows=[]
def add(path,group,protocol,model,run_id,test_set,source,notes=""):
    # All artifact/source paths in the CSV resolve from DT027_FINAL_PRODUCT.
    def root_relative(value):
        if isinstance(value,str) and (value.startswith("alternative/") or value.startswith("shared_cascade_v1/") or value.startswith("shared_cascade_seed_stability_v1/") or value.startswith("active_figures/")):
            return "research/"+value
        return value
    path=root_relative(path)
    source=root_relative(source)
    rows.append({"artifact_path":path,"source_group":group,"protocol":protocol,"model":model,"run_id":run_id,"test_set":test_set,"source_data_or_prediction":source,"notes":notes})

models=["fcn","lstm","bilstm","gru","deeprnn"]
for i in range(1,16):
    path=f"alternative/tables/table_{i:02d}_reproduced.csv"
    if i==1:add(path,"Reproduced descriptive data","raw CSV inventory","all","dataset_inventory","not_applicable","CSVs/CSVs/Total_CSVs/*.csv","Counts from the four released source files")
    elif 2<=i<=11:
        model=models[(i-2)//2]; layer=1 if i%2==0 else 2
        add(path,"Reproduced architecture","reconstructed Keras architecture table",model,f"architecture_audit-{model}-layer{layer}","not_applicable","models.py plus packaged architecture export","Parameter/shape table; no test metric")
    elif i==12:
        add(path,"Reproduced Phase 5 summary","Phase 5 TF 2.4.1 five-model Layer 1 summary","FCN,LSTM,BiLSTM,GRU,deepRNN","Phase5-layer1-seeds-1-to-5","Per-model seed test views; see baseline/phase5 and source metrics","baseline/phase5/reproduced","Aggregate means; not one shared system test")
    elif i==13:
        add(path,"Reproduced Phase 5/6 summary","saved project runs with model-specific test protocols","FCN,LSTM,BiLSTM,GRU,deepRNN","per-model-and-seed; see row-level output manifests","Per-model test set; see source prediction/manifest paths","alternative tables plus project output manifests","Aggregate table; test sizes can differ")
    elif i==14:
        add(path,"Reproduced Phase 6 fit summary","five-seed Layer 2 fit predictions; macro metrics","FCN,LSTM,BiLSTM,GRU,deepRNN","phase6-final-five-seed-fit-summary","Training fit rows; no test set","output/final_audit_branch/phase6_final_five_seed/tables/five_seed_run_metrics.csv","Aggregated from actual model fit predictions")
    elif i==15:
        add(path,"Reproduced Phase 6 test summary","five-seed Layer 2 test predictions; macro means","FCN,LSTM,BiLSTM,GRU,deepRNN","phase6-final-five-seed-test-summary","Model-specific fixed Phase-5 seed-1 L2 IDs; counts and IDs recorded in five_seed_test_metrics_mean_std.csv and run_manifest.json","output/final_audit_branch/phase6_final_five_seed/tables/five_seed_test_metrics_mean_std.csv","Actual predictions; distinct model-specific test supports")

figures=[("fcn",1),("fcn",2),("lstm",1),("lstm",2),("bilstm",1),("bilstm",2),("gru",1),("gru",2),("deeprnn",1),("deeprnn",2)]
for i,(model,layer) in enumerate(figures,1):
    path=f"alternative/figures/figure_{i:02d}_{model}_layer{layer}.png"
    if layer==1:
        run=f"phase5-tf241-{model}-seed1-layer1"; test="Layer 1 Phase 5 seed-1 test view; source metrics in baseline/phase5/reproduced/layer1_tf241/"+model+"/seed_1/metrics.json"; pred="Phase 5 test predictions/checkpoint source under project output/phase5"
    else:
        run=f"active-reconstruction-{model}-selected"; test="Model-specific active Layer 2 locked test; exact protocol/test IDs in alternative/tables/active_layer2_metrics.csv and selected_by_validation.csv"; pred=f"alternative/experiment/selected/{model}/test_predictions.csv"
    add(path,"Alternative reconstruction / reproduced figure","paper-layout confusion matrix from project prediction artifact",model,run,test,pred,"Source test protocol differs by layer/model")

metrics={r["model"]:r for r in csv.DictReader((ALT/"tables"/"active_layer2_metrics.csv").open(encoding="utf-8-sig"))}
for n,model in enumerate(models,1):
    r=metrics.get(model,{})
    add(f"alternative/active_figures/figure_{2*n:02d}_{model}_layer2_active.svg","Improved active result","Layer 2 confusion matrix redrawn from saved prediction",model,f"active-{model}-{r.get('configuration','selected')}",f"{r.get('protocol','model-specific locked protocol')}; N={r.get('test_N','?')}; test ID hash={r.get('test_ids_sha256','see active_layer2_metrics.csv')}",f"alternative/experiment/selected/{model}/test_predictions.csv","Separate from end-to-end cascade test")
    add(f"alternative/active_figures/figure_{2*n:02d}_{model}_layer2_active_data.csv","Improved active result","confusion matrix source counts",model,f"active-{model}-{r.get('configuration','selected')}",f"{r.get('protocol','model-specific locked protocol')}; N={r.get('test_N','?')}; test ID hash={r.get('test_ids_sha256','see active_layer2_metrics.csv')}",f"alternative/experiment/selected/{model}/test_predictions.csv")
add("alternative/system_diagram.svg","System architecture","two-stage DoH gate diagram","all","system-diagram-v1","not_applicable","implementation flow","Diagram, not a metric")

experiment=APP/"research"/"shared_cascade_v1"
manifest=json.loads((experiment/"SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
for path in ("SHARED_CASCADE_TECHNICAL_REPORT.md","DEFENSE_SUMMARY.md","RESULTS.json","VERIFICATION.json","cascade_comparison.csv","cascade_confusion_matrices.svg","index.html","SPLIT_MANIFEST.json","locked_test_identities.csv","identity_partition_membership.csv.gz"):
    add(f"shared_cascade_v1/{path}","Fresh shared-test experiment",manifest["protocol"],"BiLSTM","shared-cascade-v1-bilstm","shared_cascade_v1/locked_test_identities.csv; SHA-256 in SPLIT_MANIFEST.json",f"shared_cascade_v1/{path}","Fresh checkpoints; no packaged checkpoint reused")
for variant in ("baseline_undersample","full_unweighted","full_class_weighted_candidate"):
    for layer in (1,2):
        base=f"shared_cascade_v1/{variant}/layer{layer}"
        add(base+"/best_validation.h5","Fresh shared-test experiment",manifest["protocol"],f"BiLSTM Layer {layer}",f"shared-cascade-v1-bilstm-{variant}-l{layer}","shared_cascade_v1/locked_test_identities.csv",base+"/best_validation.h5","Checkpoint selected by validation loss; never selected by test")
        add(base+"/test_predictions.csv","Fresh shared-test experiment",manifest["protocol"],f"BiLSTM Layer {layer}",f"shared-cascade-v1-bilstm-{variant}-l{layer}","shared_cascade_v1/locked_test_identities.csv",base+"/test_predictions.csv")
add("shared_cascade_v1/baseline_improved_locked_comparison.csv","Shared-test BiLSTM Baseline versus Improved","common locked identity test; confusion matrix/metrics from saved cascade predictions","BiLSTM","shared-cascade-v1-bilstm-pair","shared_cascade_v1/locked_test_identities.csv","shared_cascade_v1/RESULTS.json","All table values computed from the two variant results")
add("shared_cascade_v1/BASELINE_IMPROVED_COMPARISON.md","Shared-test BiLSTM Baseline versus Improved","common locked identity test","BiLSTM","shared-cascade-v1-bilstm-pair","shared_cascade_v1/locked_test_identities.csv","shared_cascade_v1/RESULTS.json","Contains 3x3 matrices; separate from publication reference")
seed_root=APP/"research"/"shared_cascade_seed_stability_v1"
seed_results_path=seed_root/"RESULTS.json"
if seed_results_path.is_file():
    seed_results=json.loads(seed_results_path.read_text(encoding="utf-8"))
    for rel in ("RESULTS.json","VERIFICATION.json","seed_metrics.csv"):
        if (seed_root/rel).is_file():add("shared_cascade_seed_stability_v1/"+rel,"Five-seed Improved stability","fixed shared identity test; full-unweighted BiLSTM; validation-selected checkpoints","BiLSTM",seed_results["experiment"],"shared_cascade_v1/locked_test_identities.csv", "shared_cascade_seed_stability_v1/"+rel,"Improved-only five-seed stability; baseline reference is one seed")
    for seed in seed_results["seed_list"]:
        base=f"shared_cascade_seed_stability_v1/seed_{seed}"
        for rel in ("RESULT.json","test_cascade_prediction.npy","test_gate_prediction.npy","test_layer2_prediction.npy","layer1/best_validation.h5","layer1/run.json","layer1/preprocessing.json","layer2/best_validation.h5","layer2/run.json","layer2/preprocessing.json"):
            if (APP/"research"/base/rel).is_file():add(base+"/"+rel,"Five-seed Improved stability",seed_results["fit_protocol_source"],"BiLSTM",f"shared-cascade-stability-bilstm-{seed}","shared_cascade_v1/locked_test_identities.csv",base+"/"+rel,"Test prediction saved and independently recomputed")
cohort_dir=APP/"research"/"pro"/"cira_grouped_cohort_v1"
cohort_result_path=cohort_dir/"RESULT.json"
if cohort_result_path.is_file():
    cohort=json.loads(cohort_result_path.read_text(encoding="utf-8")); cohort_run=cohort["run_id"]
    cohort_test="Firefox/Separate/dump.003ce1.csv + MaliciousDoH-CSVs/CSVs/dnscat2/all.csv; identities and hashes in RESULT.json"
    cohort_source="CIRA-CIC-DoHBrw-2020 local aggregate train CSVs and held-out capture/tool cohorts"
    for rel in ("RESULT.json","REPORT.md","VERIFICATION.json","model.joblib","test_predictions.npz","fit_identities.txt","validation_identities.txt","test_identities.txt"):
        if (cohort_dir/rel).is_file():
            add("research/pro/cira_grouped_cohort_v1/"+rel,"CIRA capture/session and tool holdout","identity-disjoint within-dataset grouped cohort; not cross-dataset", "RandomForest + sigmoid calibration + IsolationForest",cohort_run,cohort_test,cohort_source,"Metrics derive from saved test predictions; see source SHA-256 and verification in the run folder")
for rel in ("01_overview.png","02_analyze_bilstm_improved.png","03_alerts.png","04_history.png","05_models_product_catalog.png","06_models_bilstm_variants.png","07_compare_locked_research_test.png","08_compare_five_models.png","09_compare_baseline_improved_upload.png","10_research_groups.png","11_research_artifacts.png","12_research_methods.png","CAPTURE_MANIFEST.json"):
    if (APP/"DEMO_READY"/"screenshots"/rel).is_file():add("DEMO_READY/screenshots/"+rel,"Product UI evidence","real browser screenshot per capture manifest","DoH Sentinel","headless-edge-ui-capture","local app screenshot; see manifest","DEMO_READY/screenshots/"+rel,"Actual interface capture; visual inspected status recorded in handover")
if (APP/"DEMO_READY"/"screenshots"/"CAPTURE_STATUS.json").is_file():add("DEMO_READY/screenshots/CAPTURE_STATUS.json","Product UI acceptance","browser screenshot capture attempt record","DoH Sentinel","headless-browser-availability-check","not_applicable","DEMO_READY/screenshots/CAPTURE_STATUS.json","No screenshot artifact is claimed; records environment access failures")
add("research/active_figures/doh_sentinel_product_architecture.svg","Product architecture diagram","derived from current application implementation","DoH Sentinel","product-architecture-v1","not_applicable","backend/build_architecture_diagram.py","Source paths and product flow only; no metrics embedded")
add("MASTER_HANDOVER.md","Defense handover","generated from results, acceptance and provenance artifacts","all","final-handover-2026-12-07","multiple; exact run IDs/sets in linked manifests","backend/build_master_handover.py","Word/PPT outline and final claim boundaries")
add("research/benchmarks/five_model_runtime.csv","Product runtime benchmark","POST /api/compare; warmed local service","FCN,LSTM,BiLSTM,GRU,deepRNN","runtime-benchmark-2026-12-07","No quality test; bootstrap repeats are for runtime only","research/benchmarks/manifest.json","Runtime only; do not interpret scores")
add("research/benchmarks/manifest.json","Product runtime benchmark","POST /api/compare; warmed local service","FCN,LSTM,BiLSTM,GRU,deepRNN","runtime-benchmark-2026-12-07","No quality test; row repeats are runtime-only","research/benchmarks/manifest.json","No quality metric used")
add("research/APP_ACCEPTANCE.json","Product acceptance","five-cascade, five-model compare, labeled/unlabeled and schema smoke checks","FCN,LSTM,BiLSTM,GRU,deepRNN","app-api-acceptance-2026-12-07","demo_mixed.csv / demo_unlabeled.csv","research/APP_ACCEPTANCE.json","API acceptance; not the research test")
add("research/APP_LIFECYCLE.json","Product lifecycle acceptance","stop, verify listener stopped, start without browser, verify API ready","DoH Sentinel","app-lifecycle-2026-12-07","not_applicable","research/APP_LIFECYCLE.json","Lifecycle only; not a model result")
add("research/TECHNICAL_REPORT_LATEST.md","Product and research handoff","consolidated report generated from machine-readable results/manifests","all","latest-handoff-2026-12-07","multiple; see linked group-specific manifest","backend/build_latest_report.py","Separates operational compare from locked shared-test research metrics")
add("alternative/paper_reference_and_phase1_6_baseline/reference/tables/tables12_15_paper_reference.csv","Paper reference","DT027 2023 reference transcription","FCN,LSTM,BiLSTM,GRU,deepRNN","paper-2023-tables-12-to-15","Paper-reported layer-specific supports; not shared with the fresh test","DT027 paper reference values","Reference data only; no direct metric delta without matching metric definition")

registry=json.loads((APP/"models"/"registry.json").read_text(encoding="utf-8"))
for model in models:
    m=registry["models"][model]
    add(f"models/layer1/{model}/model.keras","Operational app checkpoint","Phase 5 TF 2.4.1 Layer 1",model,f"phase5-{model}-seed-{m.get('layer1_seed','1')}","Phase 5 Layer 1 test protocol; not the shared cascade test",f"models/layer1/{model}/model.keras","Product comparison is not the fresh research experiment")
    add(f"models/layer2/{model}/model.h5","Operational app checkpoint","validation-selected Layer 2 alternative",model,f"active-{model}-{m.get('layer2_reference_metrics',{}).get('selected_trial_id','selected')}",m.get('layer2_reference_metrics',{}).get('protocol','model-specific L2 test'),f"models/layer2/{model}/model.h5","Product comparison is not the fresh research experiment")

out=APP/"research"/"ARTIFACT_PROVENANCE.csv"
with out.open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for target in (APP/"DEMO_READY"/"ARTIFACT_PROVENANCE.csv", APP/"DEMO_READY"/"RESEARCH_ARTIFACTS"/"ARTIFACT_PROVENANCE.csv"):
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(out.read_bytes())
print(f"Wrote {len(rows)} provenance rows to {out}")
