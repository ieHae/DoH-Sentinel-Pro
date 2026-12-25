"""Fresh, identity-grouped shared-test cascade experiment (BiLSTM).

The test partition is derived only from source identities and frozen before any
model fitting. No packaged checkpoint is used for the reported experiment.
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight

APP = Path(__file__).resolve().parents[1]
ROOT = APP / "reproduction"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = APP / "data" / "Total_CSVs"
OUT = APP / "runs" / "shared_cascade_v1"
FEATURES = [
    "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate",
    "PacketLengthVariance", "PacketLengthStandardDeviation", "PacketLengthMean",
    "PacketLengthMedian", "PacketLengthMode", "PacketLengthSkewFromMedian",
    "PacketLengthSkewFromMode", "PacketLengthCoefficientofVariation",
    "PacketTimeVariance", "PacketTimeStandardDeviation", "PacketTimeMean",
    "PacketTimeMedian", "PacketTimeMode", "PacketTimeSkewFromMedian",
    "PacketTimeSkewFromMode", "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeVariance", "ResponseTimeTimeStandardDeviation",
    "ResponseTimeTimeMean", "ResponseTimeTimeMedian", "ResponseTimeTimeMode",
    "ResponseTimeTimeSkewFromMedian", "ResponseTimeTimeSkewFromMode",
    "ResponseTimeTimeCoefficientofVariation",
]
IDENTITY = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"] + FEATURES
CLASSES = ["Non-DoH", "Benign DoH", "Malicious DoH"]
SEED = 27027


def canonical(v):
    if pd.isna(v):
        return "<NA>"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return format(float(v), ".17g")
    return str(v).strip()


def fingerprint(frame):
    vals = frame[IDENTITY].astype(object).to_numpy()
    return np.array([hashlib.sha256("\x1f".join(canonical(v) for v in row).encode("utf-8")).hexdigest() for row in vals])


def read_source(filename, label):
    path = DATA / filename
    header = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in IDENTITY if c in header]
    missing = sorted(set(IDENTITY) - set(usecols))
    if missing:
        raise ValueError(f"{filename}: missing identity/features {missing}")
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df = df[IDENTITY]
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["_y"] = label
    df["_source"] = filename
    df["_row"] = np.arange(len(df), dtype=np.int64)
    df["_fp"] = fingerprint(df)
    return df


def part(fp):
    # Stable identity grouping. 10% test, 10% validation, 80% fit pool.
    bucket = int(fp[:16], 16) % 10
    return "test" if bucket == 0 else ("validation" if bucket == 1 else "fit")


def model_array(x):
    return x.reshape((-1, 1, x.shape[1])).astype(np.float32)


def make_model():
    from models import build_model
    return build_model("bilstm", 2, len(FEATURES), legacy_tf241_rnn_defaults=True)


def prep_fit(train, validation, test, state=None):
    xtr = train[FEATURES].copy()
    xva = validation[FEATURES].copy()
    xte = test[FEATURES].copy()
    if state is None:
        fill = xtr.mode(dropna=True).iloc[0].fillna(0.)
        clean=xtr.fillna(fill)
        q1, q3 = clean.quantile(.25), clean.quantile(.75)
        iqr = q3-q1; lo, hi = q1-1.5*iqr, q3+1.5*iqr
        clipped=clean.clip(lower=lo,upper=hi,axis="columns")
        scaler=MinMaxScaler((0.,1.),clip=True).fit(clipped)
        state={"fill":{k:float(v) for k,v in fill.items()},"q1":{k:float(v) for k,v in q1.items()},"q3":{k:float(v) for k,v in q3.items()},"scaler_min":scaler.min_.tolist(),"scaler_scale":scaler.scale_.tolist()}
    fill=pd.Series(state["fill"]).reindex(FEATURES).fillna(0.)
    q1=pd.Series(state["q1"]).reindex(FEATURES); q3=pd.Series(state["q3"]).reindex(FEATURES)
    iqr=q3-q1; lo,hi=q1-1.5*iqr,q3+1.5*iqr
    xtr = xtr.fillna(fill).clip(lower=lo,upper=hi,axis="columns")
    xva = xva.fillna(fill).clip(lower=lo,upper=hi,axis="columns")
    xte = xte.fillna(fill).clip(lower=lo,upper=hi,axis="columns")
    mn=np.asarray(state["scaler_min"],dtype=np.float32); scale=np.asarray(state["scaler_scale"],dtype=np.float32)
    a=np.clip(xtr.to_numpy(dtype=np.float32)*scale+mn,0.,1.)
    b=np.clip(xva.to_numpy(dtype=np.float32)*scale+mn,0.,1.)
    c=np.clip(xte.to_numpy(dtype=np.float32)*scale+mn,0.,1.)
    return a,b,c,state


def fixed_cap(frame, cap, seed):
    rng=np.random.RandomState(seed)
    selected=[]
    for cls in sorted(frame._y.unique()):
        ix=np.flatnonzero(frame._y.to_numpy()==cls)
        n=min(len(ix),int(cap[int(cls)]))
        selected.extend(rng.choice(ix,n,replace=False).tolist())
    return frame.iloc[np.sort(selected)].copy()


def get_fit_variant(fit, variant):
    if variant == "baseline_undersample":
        counts=fit._y.value_counts()
        n=int(counts.min())
        rng=np.random.RandomState(SEED)
        out=pd.concat([g.sample(n=n,replace=False,random_state=SEED) for _,g in fit.groupby("_y")],ignore_index=True)
        return out.sample(frac=1,random_state=SEED).reset_index(drop=True),None
    if variant in ("full_unweighted", "full_class_weighted_candidate"):
        weights=None
        if variant == "full_class_weighted_candidate":
            c=np.unique(fit._y.to_numpy())
            w=compute_class_weight("balanced",classes=c,y=fit._y.to_numpy())
            weights={int(k):float(v) for k,v in zip(c,w)}
        return fit.reset_index(drop=True),weights
    raise ValueError(variant)


def binary_metrics(y,p):
    cm=confusion_matrix(y,p,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    return {"n":int(len(y)),"accuracy":float(accuracy_score(y,p)),"precision_macro":float(precision_score(y,p,average="macro",zero_division=0)),"recall_macro":float(recall_score(y,p,average="macro",zero_division=0)),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"confusion_matrix":cm.tolist(),"fpr_class1":float(fp/(fp+tn)) if fp+tn else None,"fnr_class1":float(fn/(fn+tp)) if fn+tp else None}


def score_pipeline(test, p_gate, p_l2, elapsed):
    true=np.where(test._source.eq("l1-nondoh.csv"),0,np.where(test._source.eq("l2-benign.csv"),1,2))
    pred=np.zeros(len(test),dtype=np.int8)
    gate_doh=p_gate==0
    pred[~gate_doh]=0
    pred[gate_doh]=np.where(p_l2[gate_doh]==0,1,2)
    cm=confusion_matrix(true,pred,labels=[0,1,2])
    mal_tp=int(cm[2,2]); mal_fn=int(cm[2,:].sum()-mal_tp); mal_fp=int(cm[:,2].sum()-mal_tp); mal_tn=int(cm.sum()-mal_tp-mal_fn-mal_fp)
    return {"n":int(len(true)),"class_counts":{CLASSES[i]:int((true==i).sum()) for i in range(3)},"accuracy":float(accuracy_score(true,pred)),"precision_macro":float(precision_score(true,pred,average="macro",zero_division=0)),"recall_macro":float(recall_score(true,pred,average="macro",zero_division=0)),"macro_f1":float(f1_score(true,pred,average="macro",zero_division=0)),"malicious_precision":float(precision_score(true==2,pred==2,zero_division=0)),"malicious_recall":float(recall_score(true==2,pred==2,zero_division=0)),"malicious_f1":float(f1_score(true==2,pred==2,zero_division=0)),"malicious_fpr":float(mal_fp/(mal_fp+mal_tn)) if mal_fp+mal_tn else None,"malicious_fnr":float(mal_fn/(mal_fn+mal_tp)) if mal_fn+mal_tp else None,"confusion_matrix_labels":CLASSES,"confusion_matrix":cm.tolist(),"end_to_end_inference_seconds":float(elapsed)}


def train_one(stage, variant, fit, val, test, prep, out, epochs, patience, cap):
    run=out/variant/f"layer{stage}"
    metrics_path=run/"metrics.json"
    if metrics_path.is_file():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    run.mkdir(parents=True,exist_ok=True)
    fitvariant,weights=get_fit_variant(fit,variant)
    _,_,_,state=prep_fit(fit,val,test)
    tx,vx,ex,_=prep_fit(fitvariant,val,test,state)
    (run/"preprocessing.json").write_text(json.dumps(state,indent=2),encoding="utf-8")
    y=fitvariant._y.to_numpy(dtype=np.int32); vy=val._y.to_numpy(dtype=np.int32); ty=test._y.to_numpy(dtype=np.int32)
    fitx=model_array(tx); valx=model_array(vx); testx=model_array(ex)
    tf.keras.backend.clear_session(); random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    net=make_model()
    checkpoint=run/"best_validation.h5"
    callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor="val_loss",save_best_only=True,save_weights_only=False,verbose=0),tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=patience,restore_best_weights=True,verbose=0),tf.keras.callbacks.CSVLogger(str(run/"training.csv"))]
    start=time.perf_counter()
    history=net.fit(fitx,tf.keras.utils.to_categorical(y,2),validation_data=(valx,tf.keras.utils.to_categorical(vy,2)),epochs=epochs,batch_size=512,callbacks=callbacks,class_weight=weights,verbose=2)
    train_time=time.perf_counter()-start
    # Use best checkpoint from validation loss, then produce predictions once.
    net=tf.keras.models.load_model(str(checkpoint),compile=False)
    p=net.predict(testx,batch_size=1024,verbose=0).argmax(axis=1).astype(np.int8)
    np.save(run/"test_prediction.npy",p)
    result={"run_id":f"shared-v1-{variant}-l{stage}","stage":stage,"variant":variant,"training_rows":int(len(fitvariant)),"training_class_counts":{str(k):int(v) for k,v in fitvariant._y.value_counts().sort_index().items()},"validation_rows":int(len(val)),"test_rows":int(len(test)),"epochs_run":len(history.history["loss"]),"best_epoch":int(np.argmin(history.history["val_loss"])+1),"train_seconds":float(train_time),"test_stage_metrics":binary_metrics(ty,p),"class_weight":weights,"checkpoint":checkpoint.name,"seed":SEED}
    metrics_path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame({"source":test._source.to_numpy(),"source_row":test._row.to_numpy(),"fingerprint":test._fp.to_numpy(),"truth":ty,"prediction":p}).to_csv(run/"test_predictions.csv",index=False)
    return result


def main():
    global DATA
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",type=Path,default=DATA); ap.add_argument("--output-dir",type=Path,default=OUT)
    ap.add_argument("--epochs",type=int,default=18); ap.add_argument("--patience",type=int,default=4)
    ap.add_argument("--l1-cap-doh",type=int,default=30000); ap.add_argument("--l1-cap-nondoh",type=int,default=90000)
    ap.add_argument("--l2-cap-benign",type=int,default=30000); ap.add_argument("--l2-cap-malicious",type=int,default=90000)
    args=ap.parse_args()
    try: tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError: pass
    DATA=args.data_dir.resolve(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    print("Reading and fingerprinting 34 predictors...",flush=True)
    sources={"l1-doh.csv":read_source("l1-doh.csv",0),"l1-nondoh.csv":read_source("l1-nondoh.csv",1),"l2-benign.csv":read_source("l2-benign.csv",0),"l2-malicious.csv":read_source("l2-malicious.csv",1)}
    # Detect ambiguous labels for the same exact flow fingerprint and exclude them.
    labels_by_fp={}
    for fn,df in sources.items():
        semantic={"l1-doh.csv":"DoH_cohort","l1-nondoh.csv":"Non-DoH","l2-benign.csv":"Benign DoH","l2-malicious.csv":"Malicious DoH"}[fn]
        for fp in df._fp.unique(): labels_by_fp.setdefault(fp,set()).add(semantic)
    ambiguous={fp for fp,labels in labels_by_fp.items() if "Non-DoH" in labels and len(labels)>1 or "Benign DoH" in labels and "Malicious DoH" in labels}
    for fn in sources: sources[fn]=sources[fn][~sources[fn]._fp.isin(ambiguous)].copy()
    tri=pd.concat([sources["l1-nondoh.csv"],sources["l2-benign.csv"],sources["l2-malicious.csv"]],ignore_index=True)
    # For repeated exact vectors within a semantic class, preserve one canonical test row.
    tri=tri.sort_values(["_source","_row"]).drop_duplicates("_fp",keep="first").copy()
    tri["_part"]=tri._fp.map(part)
    test=tri[tri._part.eq("test")].copy().reset_index(drop=True)
    # L1 train/validation includes all DoH rows and Non-DoH rows, but all identities
    # are partitioned by the same fingerprint rule as the three-class test.
    l1=pd.concat([sources["l1-doh.csv"],sources["l1-nondoh.csv"]],ignore_index=True)
    l1["_part"]=l1._fp.map(part)
    l1train=l1[l1._part.eq("fit")].copy(); l1val=l1[l1._part.eq("validation")].copy()
    # The source-level Layer-2 files are the exact DoH cohort used for this test.
    l2=pd.concat([sources["l2-benign.csv"],sources["l2-malicious.csv"]],ignore_index=True)
    l2["_part"]=l2._fp.map(part)
    l2train=l2[l2._part.eq("fit")].copy(); l2val=l2[l2._part.eq("validation")].copy()
    # Bound fit rows using a predeclared, per-class random sample; all variants share it.
    l1caps={0:args.l1_cap_doh,1:args.l1_cap_nondoh}; l2caps={0:args.l2_cap_benign,1:args.l2_cap_malicious}
    l1fit=fixed_cap(l1train,l1caps,SEED)
    l2fit=fixed_cap(l2train,l2caps,SEED+1)
    l1fit_keys=set(zip(l1fit._source.astype(str),l1fit._row.astype(int)))
    l2fit_keys=set(zip(l2fit._source.astype(str),l2fit._row.astype(int)))
    l1baseline=get_fit_variant(l1fit,"baseline_undersample")[0]
    l2baseline=get_fit_variant(l2fit,"baseline_undersample")[0]
    l1baseline_keys=set(zip(l1baseline._source.astype(str),l1baseline._row.astype(int)))
    l2baseline_keys=set(zip(l2baseline._source.astype(str),l2baseline._row.astype(int)))
    split={"protocol":"identity_grouped_three_class_shared_test_v1","run_id":"shared-cascade-v1-bilstm","seed":SEED,"fingerprint_fields":IDENTITY,"fingerprint":"SHA-256 of canonicalized 34 predictor values; same fingerprint always maps to one partition","partition_rule":"int(first 16 hex digits,16) mod 10: 0=test, 1=validation, 2-9=fit","test_rows":len(test),"test_class_counts":{str(k):int(v) for k,v in test._source.value_counts().sort_index().items()},"test_unique_fingerprints":int(test._fp.nunique()),"ambiguous_fingerprints_excluded":len(ambiguous),"all_stage_fit_fingerprints_disjoint_test":not bool(set(l1fit._fp)&set(test._fp)) and not bool(set(l2fit._fp)&set(test._fp)),"all_stage_validation_fingerprints_disjoint_test":not bool(set(l1val._fp)&set(test._fp)) and not bool(set(l2val._fp)&set(test._fp)),"rows":{"l1_fit_before_cap":len(l1train),"l1_fit_after_cap":len(l1fit),"l1_validation":len(l1val),"l2_fit_before_cap":len(l2train),"l2_fit_after_cap":len(l2fit),"l2_validation":len(l2val)},"training_caps":{"l1_by_class":{"doh":args.l1_cap_doh,"non_doh":args.l1_cap_nondoh},"l2_by_class":{"benign":args.l2_cap_benign,"malicious":args.l2_cap_malicious}},"test_used_for_selection":False,"prior_checkpoints_reused":False,"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    if not split["all_stage_fit_fingerprints_disjoint_test"] or not split["all_stage_validation_fingerprints_disjoint_test"]: raise AssertionError("Identity leakage into test")
    test[["_source","_row","_fp","_part"]].to_csv(out/"locked_test_identities.csv",index=False)
    membership=[]
    for fn,df in sources.items():
        m=df[["_source","_row","_fp"]].copy(); m["partition"]=m._fp.map(part)
        m["stage1_fit_sample"]=[(s,int(r)) in l1fit_keys for s,r in zip(m._source,m._row)]
        m["stage2_fit_sample"]=[(s,int(r)) in l2fit_keys for s,r in zip(m._source,m._row)]
        m["baseline_stage1_effective_fit"]=[(s,int(r)) in l1baseline_keys for s,r in zip(m._source,m._row)]
        m["full_stage1_effective_fit"]=[(s,int(r)) in l1fit_keys for s,r in zip(m._source,m._row)]
        m["baseline_stage2_effective_fit"]=[(s,int(r)) in l2baseline_keys for s,r in zip(m._source,m._row)]
        m["full_stage2_effective_fit"]=[(s,int(r)) in l2fit_keys for s,r in zip(m._source,m._row)]
        m["validation_partition"]=m._fp.map(part).eq("validation")
        m["shared_test_class"]=m._fp.map(dict(zip(test._fp,test._source))).fillna("")
        membership.append(m)
    pd.concat(membership,ignore_index=True).to_csv(out/"identity_partition_membership.csv.gz",index=False,compression="gzip")
    for key in ("locked_test_identities.csv","identity_partition_membership.csv.gz"):
        digest=hashlib.sha256((out/key).read_bytes()).hexdigest()
        split.setdefault("artifact_sha256",{})[key]=digest
    (out/"SPLIT_MANIFEST.json").write_text(json.dumps(split,indent=2),encoding="utf-8")
    # Shared train/validation inputs; the only experimental difference is sampling/weighting.
    variants=["baseline_undersample","full_unweighted","full_class_weighted_candidate"]
    l2test=tri[tri._part.eq("test") & tri._source.isin(["l2-benign.csv","l2-malicious.csv"])].copy().reset_index(drop=True)
    stage_metrics={}
    for stage,fit,val,stest in ((1,l1fit,l1val,test),(2,l2fit,l2val,l2test)):
        stage_metrics[str(stage)]={}
        for variant in variants:
            print(f"Training {variant} Layer {stage}: fit={len(fit):,}, val={len(val):,}",flush=True)
            stage_metrics[str(stage)][variant]=train_one(stage,variant,fit,val,stest,None,out,args.epochs,args.patience,0)
    # Evaluate complete cascades on identical test rows. Each variant uses its own L1/L2,
    # and Layer 2 is called only where that L1 predicts DoH.
    results=[]
    y3=np.where(test._source.eq("l1-nondoh.csv"),0,np.where(test._source.eq("l2-benign.csv"),1,2))
    X1,_,Xt1,state1=prep_fit(l1fit,l1val,test)
    x1=model_array(Xt1)
    for variant in variants:
        model1=tf.keras.models.load_model(str(out/variant/"layer1"/"best_validation.h5"),compile=False)
        t=time.perf_counter(); p1=model1.predict(x1,batch_size=1024,verbose=0).argmax(axis=1).astype(np.int8); l1seconds=time.perf_counter()-t
        gate=p1==0; p2=np.full(len(test),-1,dtype=np.int8); l2seconds=0.
        if gate.any():
            X2,_,Xt2,state2=prep_fit(l2fit,l2val,test.iloc[np.flatnonzero(gate)])
            x2=model_array(Xt2)
            model2=tf.keras.models.load_model(str(out/variant/"layer2"/"best_validation.h5"),compile=False)
            t=time.perf_counter(); p2[gate]=model2.predict(x2,batch_size=1024,verbose=0).argmax(axis=1).astype(np.int8); l2seconds=time.perf_counter()-t
        pred=np.where(p1==1,0,np.where(p2==0,1,2)).astype(np.int8)
        # The metric function consumes stage outputs and explicitly includes gate misses.
        cascade=score_pipeline(test,p1,p2,l1seconds+l2seconds)
        cascade["variant"]=variant; cascade["run_id"]=f"shared-cascade-v1-bilstm-{variant}"; cascade["baseline_improved_comparison_test_ids"]="locked_test_identities.csv"
        cascade["gate_missed_doh_rows"]=int(((y3!=0)&(p1==1)).sum())
        cascade["malicious_gate_missed_rows"]=int(((y3==2)&(p1==1)).sum())
        np.save(out/variant/"cascade_test_prediction.npy",pred)
        results.append(cascade)
    result={"experiment":"shared_cascade_v1","model":"BiLSTM","protocol":split,"variants":results,"stage_metrics":stage_metrics,"ablation":{"baseline_undersample":"balanced random undersampling; no class weights","full_unweighted":"same full capped fit cohorts as full_class_weighted_candidate; no class weights","full_class_weighted_candidate":"same full capped fit cohorts as full_unweighted; balanced class weights","isolated_change":"class weighting (full_unweighted -> full_class_weighted_candidate)"},"runtime_total_seconds":float(time.perf_counter()-started),"metric_definitions":{"precision_recall_f1":"macro averages over classes Non-DoH, Benign DoH, Malicious DoH unless metric name explicitly says malicious","malicious_fpr":"one-vs-rest FP/(FP+TN) for Malicious","malicious_fnr":"one-vs-rest FN/(FN+TP) for Malicious; includes gate misses","timing":"sum of the two model predict calls over the complete common test; excludes CSV loading/preprocessing"}}
    (out/"RESULTS.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame(results).to_csv(out/"cascade_comparison.csv",index=False)
    print(json.dumps({"test_counts":split["test_class_counts"],"results":results,"output":str(out)},indent=2),flush=True)

if __name__=="__main__": main()
