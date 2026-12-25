"""Five-seed stability check for the predeclared full-unweighted BiLSTM policy.

Uses the immutable shared_cascade_v1 split, fit caps and preprocessing recipe.
The fit cohort and configuration stay fixed; only initialization/shuffle seed
changes. Test predictions are produced once per fitted seed and never select a
configuration. This writes to a separate artifact group and does not modify v1.
"""
from __future__ import annotations
import hashlib, json, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

APP=Path(__file__).resolve().parents[1]
ROOT=APP/"reproduction"
sys.path.insert(0,str(APP/"backend"))
import shared_cascade_experiment as exp

OUT=APP/"runs"/"shared_cascade_seed_stability_v1"
LOCKED=APP/"research"/"shared_cascade_v1"
SEEDS=(27028,27029,27030,27031,27032)
EPOCHS=12
PATIENCE=4
BATCH_SIZE=512

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def source_cohorts():
    sources={"l1-doh.csv":exp.read_source("l1-doh.csv",0),
             "l1-nondoh.csv":exp.read_source("l1-nondoh.csv",1),
             "l2-benign.csv":exp.read_source("l2-benign.csv",0),
             "l2-malicious.csv":exp.read_source("l2-malicious.csv",1)}
    labels_by_fp={}
    semantic={"l1-doh.csv":"DoH_cohort","l1-nondoh.csv":"Non-DoH","l2-benign.csv":"Benign DoH","l2-malicious.csv":"Malicious DoH"}
    for fn,df in sources.items():
        for fp in df._fp.unique():labels_by_fp.setdefault(fp,set()).add(semantic[fn])
    ambiguous={fp for fp,labels in labels_by_fp.items() if ("Non-DoH" in labels and len(labels)>1) or ("Benign DoH" in labels and "Malicious DoH" in labels)}
    for fn in sources:sources[fn]=sources[fn][~sources[fn]._fp.isin(ambiguous)].copy()
    tri=pd.concat([sources["l1-nondoh.csv"],sources["l2-benign.csv"],sources["l2-malicious.csv"]],ignore_index=True)
    tri=tri.sort_values(["_source","_row"]).drop_duplicates("_fp",keep="first").copy();tri["_part"]=tri._fp.map(exp.part)
    test=tri[tri._part.eq("test")].copy().reset_index(drop=True)
    locked=pd.read_csv(LOCKED/"locked_test_identities.csv",dtype={"_fp":str})
    if test[["_source","_row","_fp"]].astype(str).to_numpy().tolist()!=locked[["_source","_row","_fp"]].astype(str).to_numpy().tolist():
        raise AssertionError("Rebuilt common test identities/order differ from the immutable v1 test")
    l1=pd.concat([sources["l1-doh.csv"],sources["l1-nondoh.csv"]],ignore_index=True);l1["_part"]=l1._fp.map(exp.part)
    l2=pd.concat([sources["l2-benign.csv"],sources["l2-malicious.csv"]],ignore_index=True);l2["_part"]=l2._fp.map(exp.part)
    caps1={0:30000,1:90000};caps2={0:30000,1:90000}
    l1fit=exp.fixed_cap(l1[l1._part.eq("fit")].copy(),caps1,27027)
    l2fit=exp.fixed_cap(l2[l2._part.eq("fit")].copy(),caps2,27028)
    l1val=l1[l1._part.eq("validation")].copy();l2val=l2[l2._part.eq("validation")].copy()
    return sources,tri,test,l1fit,l1val,l2fit,l2val

def fit_stage(seed,stage,fit,val,eval_frame,run_dir):
    run_dir.mkdir(parents=True,exist_ok=True)
    tx,vx,_,state=exp.prep_fit(fit,val,eval_frame)
    (run_dir/"preprocessing.json").write_text(json.dumps(state,indent=2),encoding="utf-8")
    fx=exp.model_array(tx);vx=exp.model_array(vx)
    y=fit._y.to_numpy(dtype=np.int32);vy=val._y.to_numpy(dtype=np.int32)
    tf.keras.backend.clear_session();random.seed(seed);np.random.seed(seed);tf.random.set_seed(seed)
    net=exp.make_model();checkpoint=run_dir/"best_validation.h5"
    callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor="val_loss",save_best_only=True,save_weights_only=False,verbose=0),
               tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=PATIENCE,restore_best_weights=True,verbose=0),
               tf.keras.callbacks.CSVLogger(str(run_dir/"training.csv"))]
    t=time.perf_counter()
    hist=net.fit(fx,tf.keras.utils.to_categorical(y,2),validation_data=(vx,tf.keras.utils.to_categorical(vy,2)),
                 epochs=EPOCHS,batch_size=BATCH_SIZE,callbacks=callbacks,verbose=0,shuffle=True)
    seconds=time.perf_counter()-t
    val_loss=np.asarray(hist.history["val_loss"],dtype=np.float64)
    return {"checkpoint":str(checkpoint),"state":state,"best_epoch":int(np.argmin(val_loss)+1),"epochs_run":len(val_loss),
            "best_validation_loss":float(val_loss.min()),"training_seconds":float(seconds),"fit_rows":len(fit),"validation_rows":len(val)}

def main():
    try:tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:pass
    OUT.mkdir(parents=True,exist_ok=True)
    sources,tri,test,l1fit,l1val,l2fit,l2val=source_cohorts()
    test_ids=test._fp.astype(str).tolist();test_ids_hash=hashlib.sha256("\n".join(test_ids).encode()).hexdigest()
    fit1_ids=sorted(set(l1fit._fp.astype(str)));fit2_ids=sorted(set(l2fit._fp.astype(str)))
    val1_ids=sorted(set(l1val._fp.astype(str)));val2_ids=sorted(set(l2val._fp.astype(str)))
    if set(test_ids)&(set(fit1_ids)|set(fit2_ids)|set(val1_ids)|set(val2_ids)):raise AssertionError("Identity leakage in seed sensitivity inputs")
    membership={"test_fingerprint_sha256":test_ids_hash,"l1_fit_fingerprint_sha256":hashlib.sha256("\n".join(fit1_ids).encode()).hexdigest(),
                "l2_fit_fingerprint_sha256":hashlib.sha256("\n".join(fit2_ids).encode()).hexdigest(),
                "l1_validation_fingerprint_sha256":hashlib.sha256("\n".join(val1_ids).encode()).hexdigest(),
                "l2_validation_fingerprint_sha256":hashlib.sha256("\n".join(val2_ids).encode()).hexdigest()}
    reference=json.loads((LOCKED/"RESULTS.json").read_text(encoding="utf-8"))
    ref_improved=next(r for r in reference["variants"] if r["variant"]=="full_unweighted")
    baseline=next(r for r in reference["variants"] if r["variant"]=="baseline_undersample")
    all_rows=[];start_all=time.perf_counter()
    for seed in SEEDS:
        print(f"seed {seed}: train fixed full-unweighted BiLSTM L1/L2",flush=True)
        root=OUT/f"seed_{seed}"
        # Fixed capped fit membership/preprocessing recipe; seed only affects model initialization and batch shuffling.
        l1meta=fit_stage(seed,1,l1fit,l1val,test,root/"layer1")
        l2meta=fit_stage(seed,2,l2fit,l2val,tri[tri._source.isin(["l2-benign.csv","l2-malicious.csv"])].copy(),root/"layer2")
        l1net=tf.keras.models.load_model(l1meta["checkpoint"],compile=False)
        l2net=tf.keras.models.load_model(l2meta["checkpoint"],compile=False)
        l1x=exp.model_array(exp.prep_fit(l1fit,l1val,test,l1meta["state"])[2])
        inference_started=time.perf_counter()
        p1=l1net.predict(l1x,batch_size=1024,verbose=0).argmax(axis=1).astype(np.int8)
        gate=p1==0;p2=np.full(len(test),-1,dtype=np.int8);pred=np.where(p1==1,0,2).astype(np.int8)
        if gate.any():
            gated=test.iloc[np.flatnonzero(gate)]
            x2=exp.model_array(exp.prep_fit(l2fit,l2val,gated,l2meta["state"])[2])
            p2[gate]=l2net.predict(x2,batch_size=1024,verbose=0).argmax(axis=1).astype(np.int8)
            pred[gate]=p2[gate]+1
        y=np.where(test._source.eq("l1-nondoh.csv"),0,np.where(test._source.eq("l2-benign.csv"),1,2)).astype(np.int8)
        metrics=exp.score_pipeline(test,p1,p2,time.perf_counter()-inference_started)
        metrics["malicious_gate_missed_rows"]=int(((y==2)&(p1==1)).sum())
        np.save(root/"test_gate_prediction.npy",p1);np.save(root/"test_layer2_prediction.npy",p2);np.save(root/"test_cascade_prediction.npy",pred)
        for stage,meta in ((1,l1meta),(2,l2meta)):
            meta.pop("state",None);meta["seed"]=seed;meta["stage"]=stage;meta["model"]="BiLSTM";meta["fit_policy"]="full_unweighted_fixed_cohort"
            (root/f"layer{stage}"/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        row={"seed":seed,"run_id":f"shared-cascade-stability-bilstm-{seed}","variant":"full_unweighted_fixed_cohort",**{k:v for k,v in metrics.items() if k not in ("confusion_matrix_labels","confusion_matrix","class_counts")},"confusion_matrix_labels":metrics["confusion_matrix_labels"],"confusion_matrix":metrics["confusion_matrix"],"training_seconds_layer1":l1meta["training_seconds"],"training_seconds_layer2":l2meta["training_seconds"],"best_epoch_layer1":l1meta["best_epoch"],"best_epoch_layer2":l2meta["best_epoch"],"test_prediction":"test_cascade_prediction.npy","test_fingerprint_sha256":test_ids_hash,"fit_membership_hashes":membership}
        all_rows.append(row)
        (root/"RESULT.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
        print(json.dumps({"seed":seed,"accuracy":row["accuracy"],"macro_f1":row["macro_f1"],"malicious_f1":row["malicious_f1"],"malicious_missed_rows":row["confusion_matrix"][2][0]+row["confusion_matrix"][2][1]},ensure_ascii=True),flush=True)
    metrics=["accuracy","macro_f1","malicious_precision","malicious_recall","malicious_f1","malicious_fpr","malicious_fnr","end_to_end_inference_seconds"]
    aggregate={}
    for key in metrics:
        vals=np.asarray([r[key] for r in all_rows],dtype=np.float64);aggregate[key]={"mean":float(vals.mean()),"std_sample":float(vals.std(ddof=1)),"values":vals.tolist()}
    missed=np.asarray([r["confusion_matrix"][2][0]+r["confusion_matrix"][2][1] for r in all_rows],dtype=np.int64)
    aggregate["malicious_missed_rows"]={"mean":float(missed.mean()),"std_sample":float(missed.std(ddof=1)),"values":missed.tolist()}
    manifest={"experiment":"shared_cascade_seed_stability_v1","model":"BiLSTM","variant":"full_unweighted_fixed_cohort","seed_list":list(SEEDS),"fit_protocol_source":"shared_cascade_v1 full_unweighted fit cohort and locked identity split","fixed_split_manifest_sha256":sha(LOCKED/"SPLIT_MANIFEST.json"),"test_identities_sha256":sha(LOCKED/"locked_test_identities.csv"),"source_data_sha256":{name:sha(exp.DATA/name) for name in ("l1-doh.csv","l1-nondoh.csv","l2-benign.csv","l2-malicious.csv")},"test_fingerprint_sequence_sha256":test_ids_hash,"fit_membership_hashes":membership,"test_rows":len(test),"test_class_counts":reference["protocol"]["test_class_counts"],"fit_rows":{"layer1":len(l1fit),"layer2":len(l2fit)},"validation_rows":{"layer1":len(l1val),"layer2":len(l2val)},"epochs_cap":EPOCHS,"patience":PATIENCE,"batch_size":BATCH_SIZE,"test_used_for_selection":False,"configuration_changed_after_test_review":False,"prior_seed_checkpoint_reused":False,"baseline_reference":{"run_id":baseline["run_id"],"seed":27027,"accuracy":baseline["accuracy"],"macro_f1":baseline["macro_f1"],"malicious_f1":baseline["malicious_f1"],"malicious_missed_rows":baseline["confusion_matrix"][2][0]+baseline["confusion_matrix"][2][1],"note":"single seed 27027 baseline anchor; not a paired five-seed baseline comparison"},"original_full_unweighted_reference":{"run_id":ref_improved["run_id"],"seed":27027,"accuracy":ref_improved["accuracy"],"macro_f1":ref_improved["macro_f1"],"malicious_f1":ref_improved["malicious_f1"],"malicious_missed_rows":ref_improved["confusion_matrix"][2][0]+ref_improved["confusion_matrix"][2][1]},"aggregate":aggregate,"runs":[{k:v for k,v in r.items() if k!="fit_membership_hashes"} for r in all_rows],"total_training_wall_seconds":float(time.perf_counter()-start_all),"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    (OUT/"RESULTS.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    pd.DataFrame([{**{k:r[k] for k in ("seed","run_id","accuracy","macro_f1","malicious_precision","malicious_recall","malicious_f1","malicious_fpr","malicious_fnr","malicious_gate_missed_rows","training_seconds_layer1","training_seconds_layer2","best_epoch_layer1","best_epoch_layer2")},"malicious_missed_rows":int(r["confusion_matrix"][2][0]+r["confusion_matrix"][2][1])} for r in all_rows]).to_csv(OUT/"seed_metrics.csv",index=False)
    print(json.dumps({"output":str(OUT),"seeds":list(SEEDS),"mean_accuracy":aggregate["accuracy"]["mean"],"mean_macro_f1":aggregate["macro_f1"]["mean"],"training_wall_seconds":manifest["total_training_wall_seconds"]},indent=2),flush=True)

if __name__=="__main__":main()
