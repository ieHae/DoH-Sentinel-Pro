"""Refresh the defense convenience bundle from canonical, already-verified outputs."""
import hashlib, json, shutil
from pathlib import Path

APP=Path(__file__).resolve().parents[1]
DEST=APP/'DEMO_READY'/'RESEARCH_ARTIFACTS'
def copy(src,rel):
    target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)

# Refresh only handoff copies. Canonical shared_cascade_v1 and legacy outputs are untouched.
for src,rel in [
 (APP/'research'/'ARTIFACT_PROVENANCE.csv','ARTIFACT_PROVENANCE.csv'),
 (APP/'research'/'TECHNICAL_REPORT_LATEST.md','TECHNICAL_REPORT_LATEST.md'),
 (APP/'DEMO_READY'/'ONE_PAGE_RESEARCH_SUMMARY.md','ONE_PAGE_RESEARCH_SUMMARY.md'),
 (APP/'research'/'active_figures'/'doh_sentinel_product_architecture.svg','doh_sentinel_product_architecture.svg'),
 (APP/'research'/'shared_cascade_v1'/'baseline_improved_locked_comparison.csv','shared_cascade_v1/baseline_improved_locked_comparison.csv'),
 (APP/'research'/'shared_cascade_v1'/'BASELINE_IMPROVED_COMPARISON.md','shared_cascade_v1/BASELINE_IMPROVED_COMPARISON.md'),
 (APP/'research'/'shared_cascade_v1'/'RESULTS.json','shared_cascade_v1/RESULTS.json'),
 (APP/'research'/'shared_cascade_v1'/'VERIFICATION.json','shared_cascade_v1/VERIFICATION.json'),
 (APP/'research'/'shared_cascade_v1'/'SHARED_CASCADE_TECHNICAL_REPORT.md','shared_cascade_v1/SHARED_CASCADE_TECHNICAL_REPORT.md'),
 (APP/'research'/'shared_cascade_v1'/'cascade_confusion_matrices.svg','shared_cascade_v1/cascade_confusion_matrices.svg'),
 (APP/'research'/'shared_cascade_seed_stability_v1'/'RESULTS.json','shared_cascade_seed_stability_v1/RESULTS.json'),
 (APP/'research'/'shared_cascade_seed_stability_v1'/'VERIFICATION.json','shared_cascade_seed_stability_v1/VERIFICATION.json'),
 (APP/'research'/'shared_cascade_seed_stability_v1'/'seed_metrics.csv','shared_cascade_seed_stability_v1/seed_metrics.csv'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'REPORT.md','cira_grouped_cohort_v1/REPORT.md'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'RESULT.json','cira_grouped_cohort_v1/RESULT.json'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'VERIFICATION.json','cira_grouped_cohort_v1/VERIFICATION.json'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'model.joblib','cira_grouped_cohort_v1/model.joblib'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'test_predictions.npz','cira_grouped_cohort_v1/test_predictions.npz'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'fit_identities.txt','cira_grouped_cohort_v1/fit_identities.txt'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'validation_identities.txt','cira_grouped_cohort_v1/validation_identities.txt'),
 (APP/'research'/'pro'/'cira_grouped_cohort_v1'/'test_identities.txt','cira_grouped_cohort_v1/test_identities.txt'),
 (APP/'MASTER_HANDOVER.md','MASTER_HANDOVER.md'),
 (APP/'DEMO_READY'/'DEMO_READY_GUIDE.md','DEMO_READY_GUIDE.md'),
 (APP/'research'/'APP_ACCEPTANCE.json','APP_ACCEPTANCE.json'),
 (APP/'research'/'APP_LIFECYCLE.json','APP_LIFECYCLE.json'),
 (APP/'DEMO_READY'/'screenshots'/'CAPTURE_STATUS.json','CAPTURE_STATUS.json'),
]:
    if src.is_file():copy(src,rel)

index='''# Research artifacts bundled for the defense

Convenience copies for presentation. Canonical outputs remain under `../../research` and are not modified by this bundle.

- `tables/`: reproduced Tables 1–15 in CSV/HTML formats.
- `figures/`: 10 paper-layout figures (PNG/SVG).
- `active_figures/`: alternative active Layer 2 figures and count data.
- `doh_sentinel_product_architecture.svg`: current DoH Sentinel product architecture.
- `shared_cascade_v1/`: common-test results, baseline/improved comparison, confusion matrices and technical report.
- `shared_cascade_seed_stability_v1/`: five-seed Improved metrics, predictions verification and run metrics.
- `cira_grouped_cohort_v1/`: identity-disjoint Firefox-session and DNScat2 holdout within CIRA; not an external-dataset evaluation.
- `ARTIFACT_PROVENANCE.csv`: source group, protocol, run ID and test lineage.
- `MASTER_HANDOVER.md`: detailed Word/PPT and defense handover.
- `TECHNICAL_REPORT_LATEST.md`: generated consolidated report.
- `MANIFEST.json`: SHA-256 for every bundled file except the manifest itself.

Paper reference, legacy reproduced data and the shared-test alternative remain separate evidence groups.
'''
(DEST/'INDEX.md').write_text(index,encoding='utf-8')
files=[]
for p in sorted(DEST.rglob('*')):
    if p.is_file() and p.name!='MANIFEST.json':
        b=p.read_bytes();files.append({'path':p.relative_to(DEST.parent).as_posix()+'/'+p.name if False else p.relative_to(DEST.parent).as_posix(),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
manifest={'package':'DoH Sentinel research handoff copy','canonical_root':'../../research','files':files}
(DEST/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'files':len(files),'manifest':str(DEST/'MANIFEST.json')}))
