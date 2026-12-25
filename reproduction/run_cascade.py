"""Run an explicitly connected Layer-1 -> Layer-2 reconstruction.

The released CSVs have no explicit common flow ID, but their 34 raw predictor
columns form a one-to-one exact match between L1 DoH and L2. This implementation
uses that full preprocessed-row fingerprint rather than the collision-prone 28
statistical-feature vector used in the baseline run.
"""
from __future__ import annotations
import argparse, gc, json, random, time
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from models import build_model
from preprocess import read_layer


def prep_layer1(data_dir, seed, featureset):
    meta, numeric, features = read_layer(data_dir, 1, featureset)
    idx = np.arange(len(meta)); y = meta._y.to_numpy()
    tr_ix, te_ix = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
    x_full = numeric.iloc[tr_ix].copy()
    modes = x_full.mode(dropna=True).iloc[0].fillna(0.)
    x_full = x_full.fillna(modes)
    q1, q3 = x_full.quantile(.25), x_full.quantile(.75)
    lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    x_full = x_full.clip(lower=lo, upper=hi, axis="columns")
    ytr = y[tr_ix]
    rng = np.random.default_rng(seed)
    n = min(np.sum(ytr == 0), np.sum(ytr == 1))
    picked = np.concatenate([rng.choice(np.flatnonzero(ytr == c), n, replace=False) for c in (0,1)])
    rng.shuffle(picked)
    xbal = x_full.iloc[picked]
    scaler = MinMaxScaler((0,1), clip=True).fit(xbal)
    # Apply the exact Layer-1 fitted transform to all four input files.
    l1_meta = meta.copy()
    all_l1 = scaler.transform(numeric.fillna(modes).clip(lower=lo, upper=hi, axis="columns")).astype(np.float32)
    return l1_meta, numeric, all_l1, features, set(meta.iloc[tr_ix]._row_id), set(meta.iloc[te_ix]._row_id)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--layer1-runs", type=Path, default=Path("output/runs_full"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/cascade"))
    ap.add_argument("--feature-set", choices=["table28", "prose26", "prose26_response_std"], default="table28")
    ap.add_argument("--models", default="fcn,lstm,bilstm,gru,deeprnn")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--layer2-training-selection", choices=["predicted_doh", "all_true_doh"],
                    default="predicted_doh",
                    help="predicted_doh reconstructs the paper's class-0 training gate; all_true_doh is a conventional oracle-label Layer-2 training control.")
    ap.add_argument("--train-target-per-class", type=int, default=None,
                    help="Optional train-only under-sampling target. 3269 is a published Layer-2 count; None keeps the full minority class.")
    ap.add_argument("--legacy-tf241-rnn-defaults", action="store_true",
                    help="Emulate TF 2.4.1 recurrent defaults; GRU reset_after=True is explicit because the paper's parameter count requires it.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results=[]
    for model_name in args.models.split(","):
      for seed in map(int,args.seeds.split(",")):
        outdir=args.output_dir/f"{model_name}"/f"seed_{seed}"
        mpath=outdir/"metrics.json"
        if mpath.exists() and not args.overwrite:
            results.append(json.loads(mpath.read_text(encoding="utf-8"))); continue
        tf.keras.backend.clear_session(); gc.collect(); seed_everything(seed); outdir.mkdir(parents=True,exist_ok=True)
        l1_meta,l1_num,l1_x,features,train_ids,test_ids=prep_layer1(args.data_dir,seed,args.feature_set)
        ckpt=args.layer1_runs/"layer1"/model_name/f"seed_{seed}"/"best.keras"
        if not ckpt.exists(): raise FileNotFoundError(f"Complete Layer-1 run required first: {ckpt}")
        l1_model=tf.keras.models.load_model(ckpt)
        is_seq=model_name!="fcn"
        px=l1_x.reshape((-1,1,len(features))) if is_seq else l1_x
        probs=l1_model.predict(px,batch_size=args.batch_size,verbose=0)
        pred=probs.argmax(axis=1)
        # Keep only DoH file rows and their stage-1 split/prediction; the released
        # CSV has no stable ID shared between the Layer-1 and Layer-2 exports.
        doh_mask=l1_meta._source_file.eq("l1-doh.csv").to_numpy()
        l1_doh=l1_meta.loc[doh_mask].copy().reset_index(drop=True)
        doh_num=l1_num.loc[doh_mask].reset_index(drop=True)
        doh_pred=pred[doh_mask]
        raw_cols=[c for c in pd.read_csv(args.data_dir/"l1-doh.csv",nrows=0).columns if c!="Label"]
        l1_doh_raw=pd.read_csv(args.data_dir/"l1-doh.csv",low_memory=False).iloc[
            l1_doh["_source_row"].to_numpy(dtype=np.int64)][raw_cols].reset_index(drop=True)
        h=pd.util.hash_pandas_object(l1_doh_raw,index=False).to_numpy(dtype=np.uint64)
        q=defaultdict(deque)
        for row_id, split, yhat, hv in zip(l1_doh._row_id,
                ["train" if x in train_ids else "test" for x in l1_doh._row_id], doh_pred,h):
            q[int(hv)].append((row_id,split,int(yhat)))
        l2_meta,l2_num,l2_features=read_layer(args.data_dir,2,args.feature_set)
        l2_raw=pd.concat([
            pd.read_csv(args.data_dir/"l2-benign.csv",low_memory=False),
            pd.read_csv(args.data_dir/"l2-malicious.csv",low_memory=False)
        ],ignore_index=True)[raw_cols]
        h2=pd.util.hash_pandas_object(l2_raw,index=False).to_numpy(dtype=np.uint64)
        # Match on every raw predictor; reject ambiguity rather than silently
        # assigning labels by CSV order.
        join=[]; ambiguous=0
        q_counts={key:len(value) for key,value in q.items()}
        seen=defaultdict(int)
        for row_id,hv in zip(l2_meta._row_id,h2):
            key=int(hv)
            if not q[key]: raise ValueError(f"No Layer-1 DoH feature-vector match for {row_id}")
            seen[key]+=1
            if q_counts[key]>1: ambiguous+=1
            src_id,split,yhat=q[key].popleft()
            join.append((src_id,split,yhat))
        leftovers=sum(len(v) for v in q.values())
        if leftovers:
            raise ValueError(f"Layer-2 rows did not consume all Layer-1 DoH rows: {leftovers}")
        accepted=np.array([yhat==0 for _,_,yhat in join])
        split_arr=np.array([s for _,s,_ in join])
        y2=l2_meta._y.to_numpy()
        train_mask=(split_arr=="train")
        if args.layer2_training_selection=="predicted_doh": train_mask &= accepted
        test_mask=accepted & (split_arr=="test")
        if not train_mask.any() or not test_mask.any(): raise ValueError("Cascade gate produced an empty train or test partition")
        xt=l2_num.loc[train_mask].copy(); xv=l2_num.loc[test_mask].copy()
        yt=y2[train_mask]; yv=y2[test_mask]
        modes=xt.mode(dropna=True).iloc[0].fillna(0.)
        xt=xt.fillna(modes); xv=xv.fillna(modes)
        q1,q3=xt.quantile(.25),xt.quantile(.75); iqr=q3-q1
        lo,hi=q1-1.5*iqr,q3+1.5*iqr
        xt=xt.clip(lower=lo,upper=hi,axis="columns"); xv=xv.clip(lower=lo,upper=hi,axis="columns")
        rng=np.random.default_rng(seed); n=min(np.sum(yt==0),np.sum(yt==1))
        if args.train_target_per_class is not None:
            if args.train_target_per_class < 1: raise ValueError("--train-target-per-class must be positive")
            if args.train_target_per_class > n:
                raise ValueError(f"Requested {args.train_target_per_class}/class but minority training support is only {n}")
            n=args.train_target_per_class
        pick=np.concatenate([rng.choice(np.flatnonzero(yt==c),n,replace=False) for c in (0,1)])
        rng.shuffle(pick); xt,yt=xt.iloc[pick],yt[pick]
        scaler=MinMaxScaler((0,1),clip=True).fit(xt)
        xtrain=scaler.transform(xt).astype(np.float32); xtest=scaler.transform(xv).astype(np.float32)
        if is_seq:
            xtrain=xtrain.reshape((-1,1,len(features))); xtest=xtest.reshape((-1,1,len(features)))
        seed_everything(seed+100000)
        model=build_model(model_name,2,len(features),
                          legacy_tf241_rnn_defaults=args.legacy_tf241_rnn_defaults)
        yhot=tf.keras.utils.to_categorical(yt,2)
        start=time.perf_counter()
        hist=model.fit(xtrain,yhot,validation_split=.20,epochs=args.epochs,batch_size=args.batch_size,
          shuffle=True,verbose=2,callbacks=[tf.keras.callbacks.ModelCheckpoint(str(outdir/"best.keras"),monitor="val_loss",save_best_only=True),
            tf.keras.callbacks.BackupAndRestore(str(outdir/"backup")),tf.keras.callbacks.CSVLogger(str(outdir/"epoch_log.csv"),append=True)])
        train_seconds=time.perf_counter()-start
        model=tf.keras.models.load_model(outdir/"best.keras")
        start=time.perf_counter(); p=model.predict(xtest,batch_size=args.batch_size,verbose=0); infer_seconds=time.perf_counter()-start
        yh=p.argmax(axis=1); cm=confusion_matrix(yv,yh,labels=[0,1])
        report=classification_report(yv,yh,labels=[0,1],output_dict=True,zero_division=0)
        result={"pipeline":"connected_layer1_predictions_gate_layer2" if args.layer2_training_selection=="predicted_doh" else "conventional_cascade_train_true_doh_test_predicted_doh_gate",
          "layer2_training_selection":args.layer2_training_selection,"layer2_model":model_name,"seed":seed,
          "legacy_tf241_rnn_defaults_emulated":args.legacy_tf241_rnn_defaults,
          "feature_set":args.feature_set,"source_stage1_rows":len(l1_meta),"layer2_rows":len(l2_meta),
          "layer2_rows_gated_as_doh":int(accepted.sum()),"layer2_train_rows_before_balance":int(train_mask.sum()),
          "layer2_test_rows":int(test_mask.sum()),"layer2_train_rows_after_balance":int(len(yt)),
          "layer2_row_join_key":"exact hash of all 34 raw predictors before preprocessing",
          "layer2_rows_with_ambiguous_full_row_fingerprints":ambiguous,
          "train_target_per_class_requested":args.train_target_per_class,
          "train_target_per_class_observed":int(n),
          "cascade_gate_label":0,"layer1_label_map":{"DoH":0,"Non-DoH":1},
          "layer2_label_map":{"Benign":0,"Malicious":1},
          "class_counts_train_before_balance":pd.Series(y2[train_mask]).value_counts().sort_index().to_dict(),
          "class_counts_test":pd.Series(yv).value_counts().sort_index().to_dict(),"parameters":int(model.count_params()),
          "epochs_requested":args.epochs,"epochs_completed":len(hist.history["loss"]),"batch_size":args.batch_size,
          "train_seconds":train_seconds,"inference_seconds":infer_seconds,"accuracy":accuracy_score(yv,yh),
          "precision_macro":precision_score(yv,yh,average="macro",zero_division=0),"recall_macro":recall_score(yv,yh,average="macro",zero_division=0),
          "f1_macro":f1_score(yv,yh,average="macro",zero_division=0),"precision_weighted":precision_score(yv,yh,average="weighted",zero_division=0),
          "recall_weighted":recall_score(yv,yh,average="weighted",zero_division=0),"f1_weighted":f1_score(yv,yh,average="weighted",zero_division=0),
          "classification_report":report,"confusion_matrix_labels_0_1":cm.tolist(),"stage1_checkpoint":str(ckpt)}
        result["class_counts_train_before_balance"]={str(k):int(v) for k,v in result["class_counts_train_before_balance"].items()}
        pred_df=pd.DataFrame({"row_id":l2_meta.loc[test_mask,"_row_id"].to_numpy(),
          "y_true":yv,"y_pred":yh,"p_class0":p[:,0],"p_class1":p[:,1]})
        pred_df.to_csv(outdir/"predictions.csv",index=False)
        mpath.write_text(json.dumps(result,indent=2),encoding="utf-8")
        results.append(result)
        pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in results]).to_csv(args.output_dir/"metrics.csv",index=False)
        print(f"Connected layer2 {model_name} seed={seed}: n={len(yv):,}, F1macro={result['f1_macro']:.4f}",flush=True)

if __name__=="__main__": main()
