"""Recompute five-seed metrics from saved predictions and locked identities."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

APP=Path(__file__).resolve().parents[1]
ROOT=APP/'research'/'shared_cascade_seed_stability_v1'
LOCKED=APP/'research'/'shared_cascade_v1'
manifest=json.loads((ROOT/'RESULTS.json').read_text(encoding='utf-8'))
ids=pd.read_csv(LOCKED/'locked_test_identities.csv',dtype={'_fp':str})
fp_hash=hashlib.sha256('\n'.join(ids['_fp'].astype(str)).encode()).hexdigest()
assert fp_hash==manifest['test_fingerprint_sequence_sha256']
assert len(ids)==manifest['test_rows'] and ids['_fp'].nunique()==len(ids)
y=np.where(ids['_source'].eq('l1-nondoh.csv'),0,np.where(ids['_source'].eq('l2-benign.csv'),1,2)).astype(np.int8)
verified=[]
for seed in manifest['seed_list']:
    d=ROOT/f'seed_{seed}'; stored=json.loads((d/'RESULT.json').read_text(encoding='utf-8'))
    pred=np.load(d/'test_cascade_prediction.npy')
    gate=np.load(d/'test_gate_prediction.npy')
    assert len(pred)==len(gate)==len(y)==stored['n']==manifest['test_rows']
    cm=confusion_matrix(y,pred,labels=[0,1,2]).tolist()
    assert cm==stored['confusion_matrix'],f'seed {seed}: confusion matrix differs'
    metrics={'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),
             'malicious_precision':precision_score(y==2,pred==2,zero_division=0),
             'malicious_recall':recall_score(y==2,pred==2,zero_division=0),
             'malicious_f1':f1_score(y==2,pred==2,zero_division=0)}
    for k,v in metrics.items(): assert abs(float(stored[k])-float(v))<1e-12,f'seed {seed}: {k} differs'
    missed=int(((y==2)&(gate==1)).sum())
    assert missed==stored['malicious_gate_missed_rows']
    assert stored['test_fingerprint_sha256']==fp_hash
    assert stored['fit_membership_hashes']['test_fingerprint_sha256']==fp_hash
    for stage in (1,2):
        run=json.loads((d/f'layer{stage}'/'run.json').read_text(encoding='utf-8'))
        assert run['best_epoch']<=run['epochs_run']<=manifest['epochs_cap']
        assert (d/f'layer{stage}'/'best_validation.h5').is_file()
    verified.append({'seed':seed,'rows':len(y),'matrix':cm,'accuracy':metrics['accuracy'],'macro_f1':metrics['macro_f1'],'malicious_missed_rows':missed,'test_ids_match':True,'best_validation_checkpoints_present':True})
assert len(verified)==5
out={'pass':True,'test_rows':len(y),'test_fingerprint_sequence_sha256':fp_hash,'unique_test_identities':int(ids['_fp'].nunique()),'all_seeds_recomputed_from_saved_predictions':True,'metrics_match':True,'malicious_gate_misses_match':True,'best_validation_checkpoints_present':True,'runs':verified}
output = APP / "runs" / "verify_bilstm_seed_stability.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({'pass':True,'seeds':len(verified),'test_rows':len(y)}))
