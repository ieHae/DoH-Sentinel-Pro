"""Throughput-only benchmark on repeated local feature rows; never scores quality."""
import os
import csv, json, pathlib, sys, time, ctypes
from ctypes import wintypes
import numpy as np
import joblib

ROOT=pathlib.Path(__file__).resolve().parents[2]
DATA=pathlib.Path(os.environ.get("DT027_DATA_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "data" / "Total_CSVs")))
RUN=ROOT/"research/pro/direct3_rf_v1"

def working_set_mb():
    try:
        class Counters(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
        c=Counters(); c.cb=ctypes.sizeof(c)
        get_info=ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        get_info.restype=wintypes.BOOL
        get_current=ctypes.windll.kernel32.GetCurrentProcess
        get_current.restype=wintypes.HANDLE
        if get_info(get_current(),ctypes.byref(c),ctypes.sizeof(c)): return float(c.WorkingSetSize)/(1024*1024)
    except Exception: pass
    return None

def process_cpu_seconds():
    try:
        class FILETIME(ctypes.Structure):
            _fields_=[("dwLowDateTime",wintypes.DWORD),("dwHighDateTime",wintypes.DWORD)]
        creation=FILETIME(); exit_time=FILETIME(); kernel=FILETIME(); user=FILETIME()
        get_times=ctypes.windll.kernel32.GetProcessTimes
        get_times.argtypes=[wintypes.HANDLE,ctypes.POINTER(FILETIME),ctypes.POINTER(FILETIME),ctypes.POINTER(FILETIME),ctypes.POINTER(FILETIME)]
        get_times.restype=wintypes.BOOL
        get_current=ctypes.windll.kernel32.GetCurrentProcess; get_current.restype=wintypes.HANDLE
        if not get_times(get_current(),ctypes.byref(creation),ctypes.byref(exit_time),ctypes.byref(kernel),ctypes.byref(user)): return None
        ticks=lambda x: (int(x.dwHighDateTime)<<32)+int(x.dwLowDateTime)
        return (ticks(kernel)+ticks(user))/10_000_000.0
    except Exception: return None

def main():
    t0=time.perf_counter(); bundle=joblib.load(str(RUN/"model.joblib")); load_s=time.perf_counter()-t0
    features=bundle["features"]; sample=[]
    with (DATA/"l2-malicious.csv").open("r",encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            vals=[]
            for name in features:
                try:
                    x=float(row[name]); vals.append(x if np.isfinite(x) else np.nan)
                except Exception: vals.append(np.nan)
            sample.append(vals)
            if len(sample)>=128: break
    base=np.asarray(sample,dtype=np.float32); outputs=[]
    for n in (1000,10000,100000):
        x=np.tile(base,(int(np.ceil(n/len(base))),1))[:n]
        cpu_before=process_cpu_seconds(); t=time.perf_counter(); probs=bundle["model"].predict_proba(x); prep=time.perf_counter()-t
        t=time.perf_counter(); imputed=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.); scores=bundle["ood_detector"].score_samples(imputed); ood=time.perf_counter()-t
        wall=prep+ood; cpu_after=process_cpu_seconds(); cpu_used=None if cpu_before is None or cpu_after is None else max(0.,cpu_after-cpu_before)
        outputs.append({"rows":n,"model_prediction_seconds":prep,"ood_scoring_seconds":ood,"end_to_end_seconds":wall,"rows_per_second":float(n/wall) if wall else None,"process_cpu_seconds":cpu_used,"process_cpu_percent_of_one_core":None if cpu_used is None or not wall else 100.0*cpu_used/wall,"output_rows":int(len(probs)),"unknown_scores_rows":int(len(scores)),"max_prediction_probability":float(probs.max()),"memory_working_set_mb_after":working_set_mb()})
        del x,probs,scores,imputed
    result={"benchmark_id":"pro-direct3-rf-throughput-v1","role":"runtime_only_no_quality_metrics","data_source":"128 rows from local CIRA malicious cohort repeated only for throughput measurement","model_load_seconds":load_s,"model":"pro-direct3-rf-v1","hardware":{"processor":"CPU-only execution path; no GPU used"},"results":outputs,"note":"Repeated rows are not used to calculate classification quality. Working set is process-level and approximate."}
    p=ROOT/"research/pro/BENCHMARK_RUNTIME.json"; p.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps(result,indent=2))

if __name__=="__main__":main()
