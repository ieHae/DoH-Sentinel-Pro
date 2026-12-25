"""DT027 2023 hypothesis: gate Layer 2 using only the Layer-1 test predictions.

This is a new, separately named protocol. It does not overwrite Phase 3's
full-population `paper_resplit_80_20` results. Layer-1 predictions.csv files
contain the held-out partition only. Predicted DoH rows are joined to Layer 2
using an exact 34-predictor fingerprint; unmatched L1 false positives are
audited and excluded because no Layer-2 ground-truth label exists for them.
"""
from __future__ import annotations

import argparse, gc, hashlib, json, random, time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn, tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from models import build_model
from preprocess import read_layer
from paper2021 import PUBLISHED_2021


def raw_fingerprint(df: pd.DataFrame) -> np.ndarray:
    # Hash all predictors exactly as stored in the released CSV, before any
    # imputation, clipping, feature selection, or scaling.
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def build_2023_lstm_with_2021_cell_hypothesis(n_features: int):
    """2023 Table-5 L2 topology with the 2021 LSTM-cell settings transferred.

    Keeps the published 2023 Dense/output and second Dropout layers intact;
    maps 2021 activation=softsign and dropout=0.9 to the corresponding first
    LSTM and its following Dropout layer.
    """
    model=tf.keras.Sequential([
        tf.keras.Input((1,n_features)),
        tf.keras.layers.LSTM(30,activation='softsign',name='lstm1'),
        tf.keras.layers.Dropout(.9,name='dropout2'),
        tf.keras.layers.Dense(30,activation='relu',name='dense2'),
        tf.keras.layers.Dropout(.5,name='dropout3'),
        tf.keras.layers.Dense(2,activation='softmax',name='dense3')],name='lstm_l2_2021_hypothesis')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                  loss='categorical_crossentropy',metrics=['accuracy'])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--layer1-runs', type=Path, default=Path('output/runs_full'))
    ap.add_argument('--output-dir', type=Path, default=Path('output/phase4/paper_test_only_resplit'))
    ap.add_argument('--feature-set', choices=['table28','prose26','prose26_response_std'], default='table28')
    ap.add_argument('--models', default='lstm,bilstm')
    ap.add_argument('--seeds', default='1,2,3,4,5')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=256,
                    help='Fallback for FCN; LSTM/BiLSTM use the published 2021 Layer-2 batch setting.')
    ap.add_argument('--transfer-2021-cell-hparams', action='store_true',
                    help='Also apply the matching 2021 L2 recurrent activation/dropout to 2023 layers where a direct structural mapping exists.')
    ap.add_argument('--train-target-per-class', type=int, default=3269)
    ap.add_argument('--validation-split', type=float, default=.2)
    ap.add_argument('--oversample-train-to-target', action='store_true',
                    help='Phase-5 hypothesis: over/undersample fit rows to target; test rows are never sampled.')
    ap.add_argument('--separate-validation', action='store_true',
                    help='Split validation from training before resampling to keep duplicate oversamples out of validation.')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve exact column order/types on both sides of join.
    l1_path, l2_b_path, l2_m_path = args.data_dir/'l1-doh.csv', args.data_dir/'l2-benign.csv', args.data_dir/'l2-malicious.csv'
    raw_cols = [c for c in pd.read_csv(l1_path, nrows=0).columns if c != 'Label']
    l1_raw = pd.read_csv(l1_path, low_memory=False, usecols=raw_cols)
    l2_raw = pd.concat([pd.read_csv(l2_b_path, low_memory=False, usecols=raw_cols),
                        pd.read_csv(l2_m_path, low_memory=False, usecols=raw_cols)], ignore_index=True)
    h1, h2 = raw_fingerprint(l1_raw), raw_fingerprint(l2_raw)
    if len(set(map(int,h1))) != len(h1) or len(set(map(int,h2))) != len(h2):
        raise ValueError('34-predictor fingerprint is not unique within a source export; exact join would be ambiguous')
    l2_meta, l2_numeric, features = read_layer(args.data_dir, 2, args.feature_set)
    l2_y = l2_meta._y.to_numpy(np.int8)
    rows=[]
    for model_name in map(str.strip,args.models.split(',')):
      for seed in map(int,args.seeds.split(',')):
        out=args.output_dir/model_name/f'seed_{seed}'; mpath=out/'metrics.json'
        if mpath.exists() and not args.overwrite:
            rows.append(json.loads(mpath.read_text(encoding='utf-8'))); continue
        ppath=args.layer1_runs/'layer1'/model_name/f'seed_{seed}'/'predictions.csv'
        if not ppath.exists():
            ppath=args.layer1_runs/model_name/f'seed_{seed}'/'predictions.csv'
        if not ppath.exists(): raise FileNotFoundError(f'Required Layer-1 test-only predictions missing: {ppath}')
        pred=pd.read_csv(ppath)
        # The saved L1 test predictions contain DoH and non-DoH records. Keep
        # the DoH source rows for the exact L2 join; record non-DoH false
        # positives separately because they have no L2 label/export match.
        doh_mask=pred.row_id.str.startswith('l1-doh.csv:')
        non_mask=pred.row_id.str.startswith('l1-nondoh.csv:')
        if not (doh_mask | non_mask).all():
            raise ValueError('L1 test predictions contain unexpected row IDs')
        false_positive_non=int(((~doh_mask) & (pred.y_true.to_numpy()==1) & (pred.y_pred.to_numpy()==0)).sum())
        pred_doh_rows=pred.loc[doh_mask].copy()
        src_idx=pred_doh_rows.row_id.str.rsplit(':',n=1).str[-1].astype(np.int64).to_numpy()
        if (src_idx<0).any() or (src_idx>=len(h1)).any(): raise ValueError('L1 row ID outside source file')
        h_test=h1[src_idx]
        pred_doh=pred_doh_rows.y_pred.to_numpy(np.int8)==0
        # Exact join only: L2 rows each map to one L1 DoH test prediction.
        q={int(hv):(int(yh),str(rid)) for hv,yh,rid in zip(h_test,pred_doh_rows.y_pred,pred_doh_rows.row_id)}
        l2_gate=np.array([q.get(int(hv),(None,None))[0] == 0 for hv in h2],dtype=bool)
        aligned_l1ids=np.array([q.get(int(hv),(None,None))[1] for hv in h2],dtype=object)
        exact_matches=int(np.sum(np.array([int(hv) in q for hv in h2])))
        candidate=np.flatnonzero(l2_gate)
        if not len(candidate): raise ValueError('No exactly joined predicted-DoH L1 test rows')
        # Fresh stratified 80/20 split on aligned, accepted test-only candidates.
        tr_ix,te_ix=train_test_split(candidate,test_size=.2,random_state=seed,stratify=l2_y[candidate])
        if args.separate_validation:
            fit_local,val_local=train_test_split(np.arange(len(tr_ix)),test_size=args.validation_split,
                random_state=seed+100_000,stratify=l2_y[tr_ix])
            fit_ix,val_ix=tr_ix[fit_local],tr_ix[val_local]
        else:
            fit_ix,val_ix=tr_ix,np.array([],dtype=np.int64)
        xfit=l2_numeric.iloc[fit_ix].copy(); xval=l2_numeric.iloc[val_ix].copy(); xte=l2_numeric.iloc[te_ix].copy()
        yfit,yval,yte=l2_y[fit_ix],l2_y[val_ix],l2_y[te_ix]
        modes=xfit.mode(dropna=True).iloc[0].fillna(0.)
        xfit,xval,xte=xfit.fillna(modes),xval.fillna(modes),xte.fillna(modes)
        q1,q3=xfit.quantile(.25),xfit.quantile(.75); iqr=q3-q1
        lo,hi=q1-1.5*iqr,q3+1.5*iqr
        xfit=xfit.clip(lower=lo,upper=hi,axis='columns'); xval=xval.clip(lower=lo,upper=hi,axis='columns'); xte=xte.clip(lower=lo,upper=hi,axis='columns')
        before={str(c):int((yfit==c).sum()) for c in (0,1)}
        target=min(args.train_target_per_class,min(before.values()))
        rng=np.random.default_rng(seed)
        picks_by_class=[]; sampling_by_class={}
        for c in (0,1):
            class_ix=np.flatnonzero(yfit==c)
            if args.oversample_train_to_target:
                picks_c=rng.choice(class_ix,args.train_target_per_class,replace=(len(class_ix)<args.train_target_per_class))
                sampling_by_class[str(c)]='oversample_with_replacement' if len(class_ix)<args.train_target_per_class else 'undersample_without_replacement'
            else:
                picks_c=rng.choice(class_ix,target,replace=False)
                sampling_by_class[str(c)]='undersample_without_replacement'
            picks_by_class.append(picks_c)
        picks=np.concatenate(picks_by_class); rng.shuffle(picks)
        xfit=xfit.iloc[picks]; yfit=yfit[picks]
        scaler=MinMaxScaler((0,1),clip=True).fit(xfit)
        xa=scaler.transform(xfit).astype(np.float32)
        xv=scaler.transform(xval).astype(np.float32)
        xb=scaler.transform(xte).astype(np.float32)
        is_rnn=model_name!='fcn'
        if is_rnn:
            xa=xa.reshape((-1,1,len(features))); xv=xv.reshape((-1,1,len(features))); xb=xb.reshape((-1,1,len(features)))
        params=PUBLISHED_2021.get((model_name,2),{})
        batch=int(params.get('batch_size',args.batch_size)); lr=float(params.get('learning_rate',.001)); opt=str(params.get('optimizer','adam'))
        # Transfer the 2021 Layer-2 optimizer/batch settings as a motivated
        # hypothesis; retain the 2023 Table-parameter-count architecture.
        random.seed(seed+200_000); np.random.seed(seed+200_000); tf.random.set_seed(seed+200_000)
        tf.keras.backend.clear_session(); gc.collect()
        if args.transfer_2021_cell_hparams and model_name=='lstm':
            model=build_2023_lstm_with_2021_cell_hypothesis(len(features))
        else:
            model=build_model(model_name,2,len(features),legacy_tf241_rnn_defaults=is_rnn)
        if opt=='adam': model.optimizer.learning_rate.assign(lr)
        elif opt=='nadam': model.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=lr),loss='categorical_crossentropy',metrics=['accuracy'])
        transferred_cell_hparams=None
        if args.transfer_2021_cell_hparams and model_name in ('lstm','bilstm'):
            if model_name=='lstm':
                # 2023 L2 has a 30-unit LSTM followed by an explicit dropout;
                # transfer activation/rate to that matching recurrent block.
                # Keep its additional Dense/dropout/output structure intact.
                transferred_cell_hparams={'lstm_activation':params['activation'],'dropout_after_lstm':float(params['dropout']),
                                          'additional_2023_dense_dropout_retained':0.5}
            elif model_name=='bilstm':
                # 2021 BiLSTM L2 has tanh/no-dropout; 2023 BiLSTM L2 already
                # uses default tanh and has no dropout, so no layer mutation.
                transferred_cell_hparams={'activation':'tanh','dropout':0.0,'already_matches_2023_layer_defaults':True}
        out.mkdir(parents=True,exist_ok=True)
        (out/'model_summary.txt').write_text(model.to_json(),encoding='utf-8')
        started=time.perf_counter()
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(filepath=str(out/'latest.h5'),save_best_only=False,verbose=0),
            tf.keras.callbacks.CSVLogger(str(out/'training_log.csv'),append=True),
        ]
        initial_epoch=0
        checkpoint=out/'latest.h5'; log_path=out/'training_log.csv'
        if checkpoint.exists():
            model=tf.keras.models.load_model(checkpoint)
            if log_path.exists():
                logged=pd.read_csv(log_path)
                if len(logged) and 'epoch' in logged:
                    initial_epoch=int(logged['epoch'].max())+1
        fit_kwargs={'initial_epoch':initial_epoch,'epochs':args.epochs,'batch_size':batch,'shuffle':True,'verbose':2,'callbacks':callbacks}
        if args.separate_validation:
            fit_kwargs['validation_data']=(xv,tf.keras.utils.to_categorical(yval,2))
        else:
            fit_kwargs['validation_split']=args.validation_split
        hist=model.fit(xa,tf.keras.utils.to_categorical(yfit,2),**fit_kwargs)
        train_sec=time.perf_counter()-started
        started=time.perf_counter(); probs=model.predict(xb,batch_size=batch,verbose=0); pred_y=probs.argmax(1)
        infer_sec=time.perf_counter()-started
        model.save(out/'final.keras')
        cm=confusion_matrix(yte,pred_y,labels=[0,1])
        test_ids=l2_meta._row_id.iloc[te_ix].to_numpy()
        result={'protocol':'paper_test_only_resplit','model':model_name,'seed':seed,'feature_set':args.feature_set,
          'runtime_versions':{'python':__import__('sys').version.split()[0],'tensorflow':tf.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'numpy':np.__version__},
          'feature_count':len(features),'fingerprint_predictor_columns':len(raw_cols),'exact_l1_test_to_l2_matches':exact_matches,
          'l1_test_prediction_rows':len(pred),'l1_test_doh_source_rows_predicted_doh':int(pred_doh.sum()),
          'l1_test_non_doh_false_positives_unmatchable':false_positive_non,
          'l1_test_predicted_doh_exact_l2_rows':len(candidate),'unmatched_predicted_doh_source_rows':int(pred_doh.sum()-len(candidate)),
          'layer2_candidate_rows':len(candidate),'layer2_train_split_rows':len(tr_ix),'layer2_test_rows':len(te_ix),
          'layer2_candidate_class_counts':{str(c):int((l2_y[candidate]==c).sum()) for c in (0,1)},
          'layer2_train_class_counts_before_resampling':before,
          'layer2_fit_class_counts_after_resampling':{str(c):int((yfit==c).sum()) for c in (0,1)},
          'layer2_fit_rows_after_resampling':len(yfit),
          'layer2_validation_class_counts':{str(c):int((yval==c).sum()) for c in (0,1)} if len(yval) else None,
          'train_sampling_by_class':sampling_by_class,'train_target_per_class':args.train_target_per_class,
          'resampling_replacement_applied_to_fit_only':bool(args.oversample_train_to_target),
          'layer2_test_class_counts':{str(c):int((yte==c).sum()) for c in (0,1)},
          'published_2023_cm_total':None,'confusion_matrix_0_1':cm.tolist(),'confusion_matrix_total':int(cm.sum()),
          'accuracy':accuracy_score(yte,pred_y),'precision_macro':precision_score(yte,pred_y,average='macro',zero_division=0),
          'recall_macro':recall_score(yte,pred_y,average='macro',zero_division=0),'f1_macro':f1_score(yte,pred_y,average='macro',zero_division=0),
          'report':classification_report(yte,pred_y,labels=[0,1],output_dict=True,zero_division=0),
          'transferred_2021_layer2_settings':({'batch_size':batch,'optimizer':opt,'learning_rate':lr,'epochs':args.epochs} if params else None),
          'transfer_2021_cell_hparams_requested':args.transfer_2021_cell_hparams,
          'transferred_2021_activation_dropout_hypothesis':transferred_cell_hparams,
          'reproduced_batch_size':batch,'nonpublished_fallback_settings_for_fcn':({'batch_size':batch,'optimizer':'Adam default','learning_rate':.001,'epochs':args.epochs} if not params else None),
          'architecture_source':'2023 published parameter-count reconstruction','train_seconds':train_sec,'inference_seconds':infer_sec,
          'final_model_sha256':sha256_file(out/'final.keras'),
          'epochs_completed':initial_epoch+len(hist.history.get('loss',[])),
          'epochs_completed_this_call':len(hist.history.get('loss',[])),'layer1_predictions_source':str(ppath),
          'layer2_test_row_ids':test_ids.tolist(),
          'protocol_note':'Only Layer-1 held-out prediction rows were admitted; exact 34-predictor match required; fresh stratified 80/20 Layer-2 split; optional validation is carved from train before fit-only resampling; test rows are never resampled.'}
        pd.DataFrame({'row_id':test_ids,'y_true':yte,'y_pred':pred_y,'p0':probs[:,0],'p1':probs[:,1]}).to_csv(out/'predictions.csv',index=False)
        result['test_predictions_sha256']=sha256_file(out/'predictions.csv')
        pd.DataFrame(cm,index=['actual_benign','actual_malicious'],columns=['predicted_benign','predicted_malicious']).to_csv(out/'confusion_matrix.csv')
        # Save exact aligned selected IDs and their split assignment as an auditable manifest.
        partition=np.full(len(candidate),'train_before_validation_and_resampling',dtype=object)
        if len(val_ix): partition[np.isin(candidate,val_ix)]='validation'
        partition[np.isin(candidate,te_ix)]='test'
        manifest=pd.DataFrame({'l2_row_id':l2_meta._row_id.iloc[candidate].to_numpy(),
          'l1_test_row_id':aligned_l1ids[candidate],'fingerprint_34_predictors':h2[candidate].astype(np.uint64),
          'layer2_label':l2_y[candidate],'partition':partition})
        manifest.to_csv(out/'aligned_test_only_manifest.csv.gz',index=False,compression='gzip')
        (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        rows.append(result)
        print(f"{model_name} seed={seed}: L1 test N={len(pred):,}, L2 candidate N={len(candidate):,}, L2 test N={len(te_ix):,}, CM N={cm.sum():,}",flush=True)
    # compact model/seed summary
    pd.DataFrame([{k:v for k,v in x.items() if k not in ('report','layer2_test_row_ids')} for x in rows]).to_json(args.output_dir/'summary.json',orient='records',indent=2)

if __name__=='__main__': main()
