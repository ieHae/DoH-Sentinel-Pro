"""Backfill training-set metrics for completed runs created by earlier script revisions."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score,precision_score,recall_score
from preprocess import prepare_split,read_layer

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",type=Path,required=True)
    ap.add_argument("--runs-dir",type=Path,default=Path("output/runs_full")); ap.add_argument("--batch-size",type=int,default=1024)
    args=ap.parse_args(); cache={}; rows=[]
    for metrics_path in args.runs_dir.glob("layer*/**/seed_*/metrics.json"):
        m=json.loads(metrics_path.read_text(encoding="utf-8")); layer=int(m["layer"]); seed=int(m["seed"])
        key=(layer,m["features"])
        if key not in cache: cache[key]=read_layer(args.data_dir,layer,m["features"])
        meta,numeric,features=cache[key]
        tr,_,_=prepare_split(meta,numeric,features,seed,m.get("balance","undersample"),m.get("test_size",.2),m.get("test_balance","none"))
        x=tr.x if m["model"]=="fcn" else tr.x.reshape((-1,1,tr.x.shape[1]))
        model=tf.keras.models.load_model(metrics_path.parent/"best.keras")
        start=time.perf_counter(); probs=model.predict(x,batch_size=args.batch_size,verbose=0); elapsed=time.perf_counter()-start
        pred=probs.argmax(axis=1); y=tr.y; cm=confusion_matrix(y,pred,labels=[0,1])
        report=classification_report(y,pred,labels=[0,1],output_dict=True,zero_division=0)
        fit_rows=int(len(y)*(1-float(m.get("validation_split",.2)))); vy=y[fit_rows:]; vp=pred[fit_rows:]
        vreport=classification_report(vy,vp,labels=[0,1],output_dict=True,zero_division=0)
        vcm=confusion_matrix(vy,vp,labels=[0,1])
        m.update({"train_evaluation_seconds":elapsed,"train_accuracy":accuracy_score(y,pred),
          "train_precision_macro":precision_score(y,pred,average="macro",zero_division=0),
          "train_recall_macro":recall_score(y,pred,average="macro",zero_division=0),
          "train_f1_macro":f1_score(y,pred,average="macro",zero_division=0),
          "train_precision_weighted":precision_score(y,pred,average="weighted",zero_division=0),
          "train_recall_weighted":recall_score(y,pred,average="weighted",zero_division=0),
          "train_f1_weighted":f1_score(y,pred,average="weighted",zero_division=0),
          "train_classification_report":report,"train_confusion_matrix_labels_0_1":cm.tolist(),
          "train_split_rows_after_balance":len(y),"fit_rows":fit_rows,"validation_rows":len(y)-fit_rows,
          "test_rows":int(m.get("test_rows",0)),
          "validation_accuracy":accuracy_score(vy,vp),
          "validation_precision_macro":precision_score(vy,vp,average="macro",zero_division=0),
          "validation_recall_macro":recall_score(vy,vp,average="macro",zero_division=0),
          "validation_f1_macro":f1_score(vy,vp,average="macro",zero_division=0),
          "validation_precision_weighted":precision_score(vy,vp,average="weighted",zero_division=0),
          "validation_recall_weighted":recall_score(vy,vp,average="weighted",zero_division=0),
          "validation_f1_weighted":f1_score(vy,vp,average="weighted",zero_division=0),
          "validation_classification_report":vreport,"validation_confusion_matrix_labels_0_1":vcm.tolist()})
        metrics_path.write_text(json.dumps(m,indent=2),encoding="utf-8")
        rows.append(m); print(f"Backfilled layer{layer}/{m['model']}/seed{seed}: train macro-F1={m['train_f1_macro']:.4f}",flush=True)
    flat=[{k:v for k,v in m.items() if not isinstance(v,(dict,list))} for m in rows]
    pd.DataFrame(flat).to_csv(args.runs_dir/"metrics_with_training.csv",index=False)
if __name__=="__main__":main()
