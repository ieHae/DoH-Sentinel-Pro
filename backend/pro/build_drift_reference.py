"""Freeze empirical feature-reference distributions from the direct3 fit IDs only."""
import json, pathlib, sys
import numpy as np

if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_direct3_rf import DATA, FEATURES, OUT, SOURCES, identity


def main():
    ids_path=OUT/"fit_identities.txt"
    if not ids_path.is_file(): raise SystemExit("Train direct3 model first")
    wanted=set(ids_path.read_text(encoding="ascii").splitlines()); found={};
    for name,label in SOURCES:
        print("Collecting fit-only reference from",name,flush=True)
        import csv
        with (DATA/name).open("r",encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                fp=identity(row)
                if fp not in wanted: continue
                vals=[]
                for feature in FEATURES:
                    try:
                        x=float(row.get(feature,"")); vals.append(x if np.isfinite(x) else np.nan)
                    except (TypeError,ValueError): vals.append(np.nan)
                found[fp]=vals
    if set(found)!=wanted:
        raise ValueError("Fit reference identity mismatch: found %d expected %d"%(len(found),len(wanted)))
    matrix=np.asarray(list(found.values()),dtype=np.float64); features={}
    qs=np.linspace(0,1,11)
    for i,name in enumerate(FEATURES):
        col=matrix[:,i]; valid=col[np.isfinite(col)]
        if not len(valid):
            features[name]={"missing_rate":1.0,"edges":[],"proportions":[],"q01":None,"q99":None,"median":None}; continue
        edges=np.unique(np.quantile(valid,qs)).astype(float).tolist()
        if len(edges)<2:
            props=[1.0]
        else:
            hist,_=np.histogram(valid,bins=edges)
            props=(hist/max(1,hist.sum())).astype(float).tolist()
        features[name]={"missing_rate":float(1.-len(valid)/len(col)),"edges":edges,"proportions":props,
                        "q01":float(np.quantile(valid,.01)),"q99":float(np.quantile(valid,.99)),
                        "median":float(np.median(valid))}
    out={"schema":"direct3-fit-only-distribution-v1","source_run":"pro-direct3-rf-v1",
         "reference_rows":int(len(matrix)),"source_files":[x[0] for x in SOURCES],
         "partition":"fit identities only; validation and test excluded","features":features,
         "drift_thresholds":{"psi_attention":0.10,"psi_high":0.25,"note":"Heuristic monitoring thresholds; do not interpret as measured accuracy loss."}}
    path=OUT/"reference_distribution.json"; path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Wrote",path,"reference rows",len(matrix),flush=True)

if __name__=="__main__": main()
