"""Rebuild ID/fingerprint/split manifests and fit/validation metrics for runs.

This is a post-run audit pass for older phase-3 runs created before the
manifest writer was added. It repeats deterministic data preparation and
verifies that the saved L2 test predictions are reproduced exactly.
"""
from __future__ import annotations
import argparse, gc, json
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from models import build_model
from preprocess import read_layer
from run_cascade import prep_layer1
from phase3_run_l2 import _evaluate_partition

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--layer1-runs',type=Path,default=Path('output/runs_full'))
    ap.add_argument('--l2-dir',type=Path,default=Path('output/phase3/paper_resplit_80_20/table28'))
    ap.add_argument('--feature-set',choices=['table28','prose26','prose26_response_std'],default='table28')
    ap.add_argument('--batch-size',type=int,default=1024)
    ap.add_argument('--validation-split',type=float,default=.2)
    ap.add_argument('--target-per-class',type=int,default=3269)
    ap.add_argument('--legacy-tf241-rnn-defaults',action='store_true')
    args=ap.parse_args(); all_flat=[]
    for model_name in ('fcn','lstm','bilstm','gru','deeprnn'):
      is_rnn=model_name!='fcn'
      for seed in (1,2,3,4,5):
        out=args.l2_dir/model_name/f'seed_{seed}'
        mp=out/'metrics.json'
        if not mp.exists(): continue
        print(f'Rebuilding manifests/fit metrics: {model_name} seed {seed}',flush=True)
        result=json.loads(mp.read_text(encoding='utf-8'))
        meta,num,x1,features,l1_train_ids,l1_test_ids=prep_layer1(args.data_dir,seed,args.feature_set)
        l1ck=args.layer1_runs/'layer1'/model_name/f'seed_{seed}'/'best.keras'
        l1model=tf.keras.models.load_model(l1ck)
        xpred=x1.reshape((-1,1,len(features))) if is_rnn else x1
        phat=l1model.predict(xpred,batch_size=args.batch_size,verbose=0).argmax(1).astype(np.int8)
        del l1model,xpred,x1,num
        dohmask=meta._source_file.eq('l1-doh.csv').to_numpy()
        dohm=meta.loc[dohmask].reset_index(drop=True)
        dohpred=phat[dohmask]
        rawcols=[c for c in pd.read_csv(args.data_dir/'l1-doh.csv',nrows=0).columns if c!='Label']
        l1raw=pd.read_csv(args.data_dir/'l1-doh.csv',low_memory=False)[rawcols]
        l2raw=pd.concat([pd.read_csv(args.data_dir/'l2-benign.csv',low_memory=False),
                         pd.read_csv(args.data_dir/'l2-malicious.csv',low_memory=False)],ignore_index=True)[rawcols]
        h1=pd.util.hash_pandas_object(l1raw,index=False).to_numpy(np.uint64)
        h2=pd.util.hash_pandas_object(l2raw,index=False).to_numpy(np.uint64)
        if len(set(map(int,h1)))!=len(h1) or len(set(map(int,h2)))!=len(h2): raise ValueError('Non-unique 34-column fingerprints')
        q=defaultdict(deque)
        for rid,pred,h in zip(dohm._row_id,dohpred,h1): q[int(h)].append((rid,int(pred)))
        ids=[];preds=[]
        for h in h2:
            rid,pred=q[int(h)].popleft();ids.append(rid);preds.append(pred)
        if sum(len(v) for v in q.values()): raise ValueError('Not every L1 DoH record matched L2')
        gate=np.asarray(preds,dtype=np.int8)==0
        l2meta,l2num,lf=read_layer(args.data_dir,2,args.feature_set)
        y=l2meta._y.to_numpy(dtype=np.int8)
        candidate_y=y[gate];candidate_ids=np.asarray(ids,dtype=object)[gate]
        candidate_meta=l2meta.loc[gate].reset_index(drop=True)
        candidate_x=l2num.loc[gate].reset_index(drop=True)
        candidate_hash=h2[gate]
        ix=np.arange(len(candidate_y)); tr,te=train_test_split(ix,test_size=.2,random_state=seed,stratify=candidate_y)
        xtr=candidate_x.iloc[tr].copy(); xte=candidate_x.iloc[te].copy(); ytr=candidate_y[tr]; yte=candidate_y[te]
        ids_tr=candidate_ids[tr];ids_te=candidate_ids[te]
        modes=xtr.mode(dropna=True).iloc[0].fillna(0.);xtr=xtr.fillna(modes);xte=xte.fillna(modes)
        q1,q3=xtr.quantile(.25),xtr.quantile(.75);iqr=q3-q1
        xtr=xtr.clip(lower=q1-1.5*iqr,upper=q3+1.5*iqr,axis='columns');xte=xte.clip(lower=q1-1.5*iqr,upper=q3+1.5*iqr,axis='columns')
        rng=np.random.default_rng(seed);target=min(args.target_per_class,int(min((ytr==0).sum(),(ytr==1).sum())))
        pick=np.concatenate([rng.choice(np.flatnonzero(ytr==c),target,replace=False) for c in (0,1)]);rng.shuffle(pick)
        xtr=xtr.iloc[pick];ytr=ytr[pick];ids_bal=ids_tr[pick];global_bal=tr[pick]
        scaler=MinMaxScaler((0,1),clip=True).fit(xtr);xtrain=scaler.transform(xtr).astype(np.float32);xtest=scaler.transform(xte).astype(np.float32)
        if is_rnn: xtrain=xtrain.reshape((-1,1,len(features)));xtest=xtest.reshape((-1,1,len(features)))
        cut=int(len(ytr)*(1.-args.validation_split))
        split=np.full(len(candidate_y),'excluded',object);split[tr]='train_before_undersampling';split[te]='test'
        retained=np.zeros(len(candidate_y),bool);retained[global_bal]=True
        fitval=np.full(len(candidate_y),'not_used',object);fitval[global_bal[:cut]]='fit';fitval[global_bal[cut:]]='validation'
        pd.DataFrame({'l1_source_row_id':candidate_ids,'l2_source_row_id':candidate_meta._row_id.to_numpy(),
          'fingerprint_34_predictors_uint64':candidate_hash.astype(np.uint64),'layer1_prediction':0,'layer2_true_label':candidate_y,
          'layer2_partition':split,'retained_for_balanced_training':retained,'keras_fit_validation_partition':fitval
          }).to_csv(out/'aligned_id_fingerprint_manifest.csv.gz',index=False,compression='gzip')
        # Save all non-DoH false positives as unmatched, with no fabricated L2 label.
        nondohmask=~dohmask;nondohmeta=meta.loc[nondohmask].reset_index(drop=True);nondohpred=phat[nondohmask]
        if np.any(nondohpred==0):
            nraw=pd.read_csv(args.data_dir/'l1-nondoh.csv',low_memory=False)[rawcols];fpix=np.flatnonzero(nondohpred==0)
            fph=pd.util.hash_pandas_object(nraw.iloc[fpix],index=False).to_numpy(np.uint64)
            pd.DataFrame({'l1_source_row_id':nondohmeta.iloc[fpix]._row_id.to_numpy(),
              'fingerprint_34_predictors_uint64':fph.astype(np.uint64),'layer1_prediction':0,'layer2_match':False,
              'layer2_label':pd.NA,'handling':'excluded: no exact matching record/label exists in L2 exports'
              }).to_csv(out/'unmatched_false_positive_manifest.csv.gz',index=False,compression='gzip')
        model=tf.keras.models.load_model(out/'best.keras')
        fitm=_evaluate_partition(model,xtrain[:cut],ytr[:cut],args.batch_size,'fit')
        valm=_evaluate_partition(model,xtrain[cut:],ytr[cut:],args.batch_size,'validation')
        predfile=pd.read_csv(out/'predictions.csv')
        ptest=model.predict(xtest,batch_size=args.batch_size,verbose=0).argmax(1)
        identical=(np.array_equal(predfile.row_id.to_numpy(),ids_te) and np.array_equal(predfile.y_true.to_numpy(),yte) and np.array_equal(predfile.y_pred.to_numpy(),ptest))
        result.update(fitm);result.update(valm)
        result['layer2_gate_candidate_class_counts']={str(int(c)):int((candidate_y==c).sum()) for c in (0,1)}
        result['layer2_gate_candidate_benign_fraction']=float(np.mean(candidate_y==0))
        result['reconstruction_audit_exactly_matches_saved_test_predictions']=bool(identical)
        result['alignment_manifest_file']='aligned_id_fingerprint_manifest.csv.gz'
        result['unmatched_false_positive_manifest_file']='unmatched_false_positive_manifest.csv.gz'
        if not identical: raise ValueError(f'Saved test prediction mismatch for {model_name} seed {seed}')
        mp.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
        all_flat.append({k:v for k,v in result.items() if not isinstance(v,(dict,list))})
        del model,meta,candidate_x,l2num,l2raw,l1raw
        gc.collect()
    if all_flat: pd.DataFrame(all_flat).to_csv(args.l2_dir/'metrics.csv',index=False)
    print(f'Wrote identity/split manifests and fit metrics for {len(all_flat)} runs.')

if __name__=='__main__': main()
