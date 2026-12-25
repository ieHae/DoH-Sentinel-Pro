"""Runtime-only benchmark for the five-model compare endpoint.

Rows beyond the packaged 540-row sample are bootstrap repeats used only to
measure inference throughput. No accuracy or quality metric is reported.
"""
import csv, json, tempfile, time
from pathlib import Path
import pandas as pd
import requests

APP=Path(__file__).resolve().parents[1]
DEMO=APP/"data"/"demo"/"demo_mixed.csv"
OUT=APP/"research"/"benchmarks"
BASE="http://127.0.0.1:8765"
SIZES=(540,2500,10000,20000)
frame=pd.read_csv(DEMO,low_memory=False)
rows=[]
with tempfile.TemporaryDirectory(prefix="doh_sentinel_bench_") as tmp:
    for n in SIZES:
        sample=frame if n==len(frame) else frame.sample(n=n,replace=n>len(frame),random_state=27027).reset_index(drop=True)
        path=Path(tmp)/f"benchmark_{n}.csv"; sample.to_csv(path,index=False)
        start=time.perf_counter()
        with path.open("rb") as f: response=requests.post(BASE+"/api/compare",files={"file":(path.name,f,"text/csv")},timeout=600)
        elapsed=time.perf_counter()-start; response.raise_for_status(); result=response.json(); summary=result["summary"]
        rec={"rows":n,"input_mb":round(path.stat().st_size/1024/1024,3),"client_elapsed_seconds":round(elapsed,4),"server_request_elapsed_seconds":round(summary["request_elapsed_seconds"],4),"sum_model_predict_seconds":round(summary["total_model_prediction_seconds"],4),"unanimous_rows":summary["unanimous_rows"],"disagreement_rows":summary["disagreement_rows"],"scored":False,"sample_method":"bootstrap/repeated rows for runtime only; no metric interpretation"}
        for model,metric in summary["models"].items():rec[model+"_seconds"]=round(metric["prediction_seconds"],4)
        rows.append(rec); print(json.dumps(rec),flush=True)
OUT.mkdir(parents=True,exist_ok=True)
with (OUT/"five_model_runtime.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
manifest={"endpoint":"POST /api/compare","measured":"runtime only","sizes":list(SIZES),"repeat_rows_for_sizes_above_demo":True,"accuracy_or_f1_used":False,"base_sample":str(DEMO.relative_to(APP)).replace("\\","/"),"runtime":"TensorFlow 2.4.1 portable; CPU path (CUDA/cuDNN DLLs missing)","results":"five_model_runtime.csv"}
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
