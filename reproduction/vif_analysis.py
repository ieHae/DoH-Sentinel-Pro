"""Compute streaming complete-case VIFs over all rows for both classification layers."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_dataset import STAT28

SOURCES={1:["l1-doh.csv","l1-nondoh.csv"],2:["l2-benign.csv","l2-malicious.csv"]}

def streaming_cov(paths, chunksize):
    n=0; mean=None; m2=None; rows_in=0; rows_used=0
    for path in paths:
      for df in pd.read_csv(path,usecols=STAT28,low_memory=False,chunksize=chunksize):
        rows_in+=len(df)
        x=df.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna().to_numpy(dtype=np.float64)
        if not len(x): continue
        bn=len(x); bm=x.mean(axis=0); centered=x-bm; bc=centered.T@centered
        if mean is None: mean=bm; m2=bc; n=bn
        else:
            delta=bm-mean; total=n+bn
            m2 += bc + np.outer(delta,delta)*(n*bn/total)
            mean += delta*(bn/total); n=total
        rows_used+=bn
    cov=m2/max(1,n-1)
    sd=np.sqrt(np.diag(cov))
    corr=cov/np.outer(sd,sd)
    cond=float(np.linalg.cond(corr))
    try:
        inv=np.linalg.inv(corr); method="inverse"
    except np.linalg.LinAlgError:
        inv=np.linalg.pinv(corr,hermitian=True); method="pseudoinverse"
    vif=np.diag(inv)
    return rows_in,rows_used,corr,cond,method,vif

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,default=Path("output/vif")); ap.add_argument("--chunksize",type=int,default=100_000)
    args=ap.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True); records=[]
    for layer,names in SOURCES.items():
        print(f"VIF layer {layer}: streaming {names}",flush=True)
        rows,used,corr,cond,method,vif=streaming_cov([args.data_dir/n for n in names],args.chunksize)
        for name,value in zip(STAT28,vif):
            records.append({"layer":layer,"feature":name,"vif":float(value),"rows_total":rows,
              "complete_case_rows":used,"complete_case_rows_dropped":rows-used,"correlation_condition_number":cond,
              "matrix_inverse_method":method,"data_was_iqr_clipped":False})
        pd.DataFrame(corr,index=STAT28,columns=STAT28).to_csv(args.output_dir/f"correlation_layer{layer}.csv")
    pd.DataFrame(records).to_csv(args.output_dir/"vif_values.csv",index=False)
    print(f"Saved {len(records)} VIF rows under {args.output_dir.resolve()}")
if __name__=="__main__":main()
