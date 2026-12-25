"""Train one direct three-class CPU baseline with identity-grouped partitions.

This is an additional in-dataset experiment, not a cross-dataset or paper result.
The validation set is used only for probability calibration and an OOD threshold;
the fixed test partition is evaluated once and does not select configuration.
"""
from __future__ import print_function
import os
import csv, hashlib, heapq, json, math, pathlib, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, log_loss, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score)
import joblib

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("DT027_DATA_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "data" / "Total_CSVs")))
OUT = ROOT / "research" / "pro" / "direct3_rf_v1"
FEATURES = json.loads((ROOT / "models/layer2/bilstm/preprocessing.json").read_text(encoding="utf-8"))["features"]
IDENTITY = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"] + FEATURES
SOURCES = [("l1-nondoh.csv", 0), ("l2-benign.csv", 1), ("l2-malicious.csv", 2)]
CLASS_NAMES = ["Non-DoH", "Benign DoH", "Malicious DoH"]
CAPS = {"fit": 30000, "validation": 5000, "test": 200000}


def canon(v):
    if v is None: return "<NA>"
    s = str(v).strip()
    try:
        f = float(s)
        if math.isnan(f): return "<NA>"
        if math.isinf(f): return "<INF>" if f > 0 else "<-INF>"
        return format(f, ".17g")
    except (ValueError, TypeError):
        return s


def identity(row):
    raw = "\x1f".join(canon(row.get(k)) for k in IDENTITY).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def partition(fp):
    n = int(fp[:16], 16) % 10
    return "test" if n == 0 else "validation" if n == 1 else "fit"


def insert(heap, cap, fp, values):
    # Keep a deterministic, identity-ranked sample inside each partition.
    rank = int(hashlib.sha256(("direct3-rf-v1:" + fp).encode("ascii")).hexdigest()[:16], 16)
    item = (-rank, fp, values)
    if len(heap) < cap: heapq.heappush(heap, item)
    elif item > heap[0]: heapq.heapreplace(heap, item)


def load_partitions():
    heaps = {(c, p): [] for c in range(3) for p in CAPS}
    totals = {c: {p: 0 for p in CAPS} for c in range(3)}
    seen = set(); cross_conflicts = set()
    for name, label in SOURCES:
        path = DATA / name
        print("Reading", name, flush=True)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = set(IDENTITY) - set(reader.fieldnames or [])
            if missing: raise ValueError("Feature contract mismatch %s: %s" % (name, sorted(missing)))
            for row in reader:
                fp = identity(row)
                # The official phase artifact previously verified no cross-class
                # duplicates among these three labeled source cohorts. Keep a
                # defensive duplicate check for this new run.
                key = (fp, label)
                if key in seen: continue
                if any((fp, other) in seen for other in range(3)):
                    cross_conflicts.add(fp); continue
                seen.add(key)
                part = partition(fp); totals[label][part] += 1
                vals = []
                for feature in FEATURES:
                    try:
                        v = float(row.get(feature, ""))
                        vals.append(v if math.isfinite(v) else np.nan)
                    except (ValueError, TypeError): vals.append(np.nan)
                insert(heaps[(label, part)], CAPS[part], fp, vals)
    if cross_conflicts: raise ValueError("Conflicting labels for %d predictor identities; aborting" % len(cross_conflicts))
    parts = {}
    for p in CAPS:
        x, y, ids = [], [], []
        for c in range(3):
            # Stored as negative rank; sorting by rank fixes stable row order.
            for _, fp, values in sorted(heaps[(c, p)], key=lambda z: -z[0]):
                x.append(values); y.append(c); ids.append(fp)
        order = sorted(range(len(ids)), key=lambda i: ids[i])
        parts[p] = (np.asarray([x[i] for i in order], dtype=np.float32),
                    np.asarray([y[i] for i in order], dtype=np.int8),
                    [ids[i] for i in order])
    return parts, totals


def metrics(y, pred, probs):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    per = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum() - tp); fn = int(cm[i, :].sum() - tp)
        per[name] = {"precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                     "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
                     "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
                     "support": int(cm[i, :].sum())}
    ybin = np.eye(3)[y]
    try: auc = float(roc_auc_score(ybin, probs, average="macro", multi_class="ovr"))
    except Exception: auc = None
    try: pr = {CLASS_NAMES[i]: float(average_precision_score(ybin[:, i], probs[:, i])) for i in range(3)}
    except Exception: pr = None
    return {"n": int(len(y)), "class_counts": {CLASS_NAMES[i]: int((y == i).sum()) for i in range(3)},
       "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
       "weighted_f1": float(f1_score(y, pred, average="weighted")),
       "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "mcc": float(matthews_corrcoef(y, pred)),
       "confusion_matrix_rows_true_cols_pred": cm.tolist(), "per_class": per,
       "roc_auc_ovr_macro": auc, "average_precision_per_class": pr,
       "log_loss": float(log_loss(y, probs, labels=[0, 1, 2]))}


def main():
    global OUT
    OUT = pathlib.Path(os.environ.get("DT027_RF_OUTPUT", str(ROOT / "runs" / "direct3_rf_v1"))).resolve()
    if OUT == (ROOT / "research" / "pro" / "direct3_rf_v1").resolve():
        raise ValueError("Choose a new output directory for training.")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=False)
    parts, totals = load_partitions()
    xtr, ytr, idtr = parts["fit"]; xva, yva, idva = parts["validation"]; xte, yte, idte = parts["test"]
    if min(int((ytr == c).sum()) for c in range(3)) < 1000 or min(int((yte == c).sum()) for c in range(3)) < 100:
        raise ValueError("Insufficient samples in at least one fit/test class")
    pipe = __import__("sklearn.pipeline", fromlist=["Pipeline"]).Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("classifier", RandomForestClassifier(n_estimators=180, max_features="sqrt", min_samples_leaf=2,
          class_weight="balanced_subsample", n_jobs=1, random_state=27027))])
    print("Training fixed RandomForest config", xtr.shape, flush=True); pipe.fit(xtr, ytr)
    # Probability calibration uses only the separate validation partition.
    calibrated = CalibratedClassifierCV(base_estimator=pipe, method="sigmoid", cv="prefit")
    calibrated.fit(xva, yva)
    # OOD score distribution also uses fit-only; threshold is the 1st percentile
    # of validation scores (a predeclared 1% in-distribution abstention target).
    detector = IsolationForest(n_estimators=120, max_samples=min(10000, len(xtr)), contamination="auto",
                               random_state=27027, n_jobs=1)
    detector.fit(np.nan_to_num(xtr, nan=0.0, posinf=0.0, neginf=0.0))
    va_scores = detector.score_samples(np.nan_to_num(xva, nan=0.0, posinf=0.0, neginf=0.0))
    threshold = float(np.quantile(va_scores, .01))
    probs = calibrated.predict_proba(xte); pred = probs.argmax(axis=1)
    te_scores = detector.score_samples(np.nan_to_num(xte, nan=0.0, posinf=0.0, neginf=0.0))
    unknown = te_scores < threshold
    test_metrics = metrics(yte, pred, probs)
    accepted = ~unknown
    test_metrics["ood_abstention"] = {"threshold_source":"validation 1st percentile of IsolationForest score_samples",
      "threshold":threshold,"unknown_rows":int(unknown.sum()),"unknown_rate":float(unknown.mean()),
      "coverage":float(accepted.mean()),"accepted_accuracy":float(accuracy_score(yte[accepted], pred[accepted])) if accepted.any() else None,
      "accepted_rows":int(accepted.sum()),"note":"All test rows are from the same CIRA source family; this measures abstention rate, not OOD recall."}
    import sklearn
    joblib.dump({"model":calibrated,"ood_detector":detector,"ood_threshold":threshold,
                 "features":FEATURES,"class_names":CLASS_NAMES,"schema":"cira-28-direct3-v1"}, OUT/"model.joblib", compress=3)
    np.savez_compressed(OUT/"test_outputs.npz", y_true=yte, y_pred=pred, probabilities=probs,
                        unknown=unknown, identity=np.asarray(idte))
    for p, ids in (("fit",idtr),("validation",idva),("test",idte)):
        (OUT/(p+"_identities.txt")).write_text("\n".join(ids)+"\n",encoding="ascii")
    result={"run_id":"pro-direct3-rf-v1","status":"completed","protocol":{"type":"identity_grouped_in_dataset_three_class","source_files":[x[0] for x in SOURCES],"classes":CLASS_NAMES,"identity_fields":IDENTITY,"feature_fields":FEATURES,"partition_rule":"SHA-256 identity of 34 fields; numeric CSV strings are parsed to binary float and normalized with .17g, first 16 hex digits mod 10: 0=test, 1=validation, 2-9=fit; no identity can cross partitions","source_totals_by_class_partition":totals,"selected_rows_by_partition_class":{p:{CLASS_NAMES[c]:int((parts[p][1]==c).sum()) for c in range(3)} for p in CAPS},"test_protocol_note":"Same CIRA source family as DT027 research, so this is not external or blind at the source-data level. This run computes its own deterministic split from raw CSV values; binary-float normalization can produce identity hashes different from the prior pandas-based manifest. Within this RF run the partitions are disjoint and the full test is not used for configuration selection.","validation_use":"sigmoid probability calibration and 1% IsolationForest score threshold only","test_used_for_selection":False},"model":{"family":"RandomForestClassifier + sigmoid calibration + IsolationForest abstention","parameters":{"n_estimators":180,"max_features":"sqrt","min_samples_leaf":2,"class_weight":"balanced_subsample","n_jobs":1,"random_state":27027},"feature_importance":{"method":"RandomForest impurity-based global importance; not causal or local attribution","values":{f:float(v) for f,v in zip(FEATURES,pipe.named_steps["classifier"].feature_importances_)} }},"metrics":test_metrics,"runtime":{"seconds":time.time()-t0,"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__},"artifacts":{"model":"model.joblib","test_outputs":"test_outputs.npz","identity_lists":["fit_identities.txt","validation_identities.txt","test_identities.txt"]}}
    (OUT/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Saved",OUT,"accuracy",test_metrics["accuracy"],"macro-F1",test_metrics["macro_f1"],"in",round(time.time()-t0,1),"s",flush=True)

if __name__ == "__main__": main()
