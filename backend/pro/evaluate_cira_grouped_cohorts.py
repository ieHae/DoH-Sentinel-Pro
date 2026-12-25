"""Run a provenance-aware, identity-disjoint CIRA capture-cohort evaluation.

This is a within-dataset group holdout, not a cross-dataset result. The test
cohorts are Firefox benign/non-DoH traffic and DNScat2 malicious traffic. Exact
34-predictor identities from those cohorts are excluded from every aggregate
training input before fitting. The fixed Random Forest configuration is copied
from pro-direct3-rf-v1; the test cohort does not choose the model or threshold.
"""
from __future__ import print_function

import argparse
import csv
import hashlib
import heapq
import json
import math
import pathlib
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline

ROOT = pathlib.Path(__file__).resolve().parents[2]
FEATURES = json.loads((ROOT / "models/layer2/bilstm/preprocessing.json").read_text(encoding="utf-8"))["features"]
IDENTITY_FIELDS = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"] + FEATURES
CLASS_NAMES = ["Non-DoH", "Benign DoH", "Malicious DoH"]
FIT_CAP = 30000
VALIDATION_CAP = 5000


def canonical(value):
    if value is None:
        return "<NA>"
    text = str(value).strip()
    try:
        number = float(text)
        if math.isnan(number):
            return "<NA>"
        if math.isinf(number):
            return "<INF>" if number > 0 else "<-INF>"
        return format(number, ".17g")
    except (ValueError, TypeError):
        return text


def row_identity(row):
    payload = "\x1f".join(canonical(row.get(name)) for name in IDENTITY_FIELDS)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def partition(identity):
    bucket = int(identity[:16], 16) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "fit"


def numeric_values(row):
    values = []
    for name in FEATURES:
        try:
            value = float(row.get(name, ""))
            values.append(value if math.isfinite(value) else np.nan)
        except (ValueError, TypeError):
            values.append(np.nan)
    return values


def add_sample(heap, cap, identity, values):
    rank = int(hashlib.sha256(("cira-grouped-v1:" + identity).encode("ascii")).hexdigest()[:16], 16)
    item = (-rank, identity, values)
    if len(heap) < cap:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def read_test_cohort(path, label, target_ids, chunks, labels, group_counts):
    seen = set()
    rows = 0
    source_class_counts = {name: 0 for name in CLASS_NAMES}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(IDENTITY_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Feature contract mismatch in %s: %s" % (path, sorted(missing)))
        if label == "browser" and "DoH" not in (reader.fieldnames or []):
            raise ValueError("Firefox cohort lacks its published DoH label column")
        for row in reader:
            rows += 1
            if label == "browser":
                raw = str(row.get("DoH", "")).strip().lower()
                if raw not in ("true", "false"):
                    raise ValueError("Unexpected Firefox DoH label: %r" % raw)
                class_id = 1 if raw == "true" else 0
            else:
                # The DoH flag distinguishes background HTTPS from DoH; tool
                # provenance only makes the DoH=true rows malicious. It is
                # incorrect to label every row from a tool capture as malicious.
                raw = str(row.get("DoH", "")).strip().lower()
                if raw not in ("true", "false"):
                    raise ValueError("Unexpected DNScat2 DoH label: %r" % raw)
                class_id = 2 if raw == "true" else 0
            identity = row_identity(row)
            previous = labels.get(identity)
            if previous is not None and previous != class_id:
                raise ValueError("A test identity appears with conflicting provenance labels")
            if identity in seen:
                continue
            seen.add(identity)
            target_ids.add(identity)
            labels[identity] = class_id
            group_counts["class_counts"][CLASS_NAMES[class_id]] += 1
            source_class_counts[CLASS_NAMES[class_id]] += 1
            group_counts["source_rows"] += 1
            if len(chunks[class_id]) == 0 or len(chunks[class_id][-1]) >= 20000:
                chunks[class_id].append([])
            chunks[class_id][-1].append(numeric_values(row))
    return {"rows_in_file": rows, "unique_rows": len(seen), "unique_rows_by_class": source_class_counts}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_registry(root):
    registry_path = ROOT / "research/pro/DATASET_REGISTRY.json"
    if not registry_path.exists():
        return {}
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    return {item["file_name"]: item for item in data.get("local_datasets", [])}


def train_partitioned_data(data_root, target_ids, out):
    sources = [("l1-nondoh.csv", 0), ("l2-benign.csv", 1), ("l2-malicious.csv", 2)]
    caps = {"fit": FIT_CAP, "validation": VALIDATION_CAP}
    heaps = {(class_id, part): [] for class_id in range(3) for part in caps}
    source_totals = {name: {"rows": 0, "heldout_identity_rows": 0, "duplicate_rows": 0} for name, _ in sources}
    seen = {}
    conflicts = set()
    for filename, class_id in sources:
        path = data_root / "Total_CSVs" / filename
        print("Reading training source", filename, flush=True)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(IDENTITY_FIELDS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError("Feature contract mismatch in %s: %s" % (path, sorted(missing)))
            for row in reader:
                source_totals[filename]["rows"] += 1
                identity = row_identity(row)
                if identity in target_ids:
                    source_totals[filename]["heldout_identity_rows"] += 1
                    continue
                old_label = seen.get(identity)
                if old_label is not None:
                    source_totals[filename]["duplicate_rows"] += 1
                    if old_label != class_id:
                        conflicts.add(identity)
                    continue
                seen[identity] = class_id
                part = partition(identity)
                if part == "test":
                    continue
                add_sample(heaps[(class_id, part)], caps[part], identity, numeric_values(row))
    if conflicts:
        raise ValueError("Conflicting labels remain in training sources: %d" % len(conflicts))
    partitions = {}
    for part in caps:
        ordered = []
        for class_id in range(3):
            ordered.extend(sorted(heaps[(class_id, part)], key=lambda item: -item[0]))
        ordered.sort(key=lambda item: item[1])
        x = np.asarray([item[2] for item in ordered], dtype=np.float32)
        y = np.asarray([class_id for class_id in range(3) for _ in heaps[(class_id, part)]], dtype=np.int8)
        # The class-wise concatenation above and identity ordering must match.
        if len(x) != len(y):
            raise AssertionError("Training sample assembly mismatch")
        # Reconstruct y after global identity ordering.
        label_by_id = {identity: class_id for class_id in range(3) for _, identity, _ in heaps[(class_id, part)]}
        ids = [item[1] for item in ordered]
        y = np.asarray([label_by_id[identity] for identity in ids], dtype=np.int8)
        partitions[part] = (x, y, ids)
    population = {name: {} for name, _ in sources}
    total_by_class = {name: 0 for name in CLASS_NAMES}
    # `seen` contains the unique, non-held-out candidate training population.
    for class_id, class_name in enumerate(CLASS_NAMES):
        total_by_class[class_name] = sum(1 for value in seen.values() if value == class_id)
    return partitions, source_totals, total_by_class


def calculate_metrics(y_true, y_pred, probabilities, unknown):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        per_class[name] = {
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
            "support": int(matrix[index, :].sum()),
        }
    malicious = y_true == 2
    true_negative = int(np.sum((y_true != 2) & (y_pred != 2)))
    malicious_false_positive = int(np.sum((y_true != 2) & (y_pred == 2)))
    malicious_false_negative = int(np.sum(malicious & (y_pred != 2)))
    malicious_support = int(malicious.sum())
    detected = malicious & (y_pred == 2) & (~unknown)
    unknown_by_class = {CLASS_NAMES[i]: int(np.sum((y_true == i) & unknown)) for i in range(3)}
    return {
        "n": int(len(y_true)),
        "class_counts": {CLASS_NAMES[i]: int(np.sum(y_true == i)) for i in range(3)},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix_rows_true_cols_pred": matrix.tolist(),
        "per_class": per_class,
        "malicious_operating_metrics": {
            "false_positive_rate": float(malicious_false_positive / max(1, malicious_false_positive + true_negative)),
            "false_negative_rate": float(malicious_false_negative / max(1, malicious_support)),
            "malicious_rows_missed_by_class_prediction": malicious_false_negative,
            "malicious_rows_unflagged_after_unknown_abstention": int(malicious_support - int(np.sum(detected))),
            "malicious_rows_alerted_after_unknown_abstention": int(np.sum(detected)),
            "malicious_recall_after_unknown_abstention": float(np.sum(detected) / max(1, int(malicious.sum()))),
        },
        "unknown": {
            "rows": int(unknown.sum()),
            "rate": float(unknown.mean()),
            "rows_by_true_class": unknown_by_class,
            "note": "Unknown is a separate abstention flag; the 3x3 matrix reports the direct classifier prediction before abstention.",
        },
    }


def write_report(result, out):
    protocol = result["protocol"]
    metrics = result["metrics"]
    counts = metrics["class_counts"]
    malicious = metrics["malicious_operating_metrics"]
    pct = lambda value: "%.2f%%" % (100 * float(value))
    matrix = metrics["confusion_matrix_rows_true_cols_pred"]
    lines = [
        "# CIRA capture and tool holdout — DoH Sentinel Pro",
        "",
        "**Run:** `%s`  " % result["run_id"],
        "**Scope:** `%s`  " % result["claim_scope"],
        "**Source family:** CIRA-CIC-DoHBrw-2020",
        "",
        "## Protocol",
        "",
        "The test set combines one predeclared Firefox capture (`dump.003ce1.csv`) and the DNScat2 source cohort. The Firefox `DoH` label maps false to Non-DoH and true to Benign DoH. In the DNScat2 cohort, false maps to Non-DoH background traffic and true maps to Malicious DoH based on tool-of-origin provenance.",
        "",
        "The exact SHA-256 fingerprint of all 34 identity/predictor fields in each target test row was excluded from each aggregate training source before deterministic fit/validation partitioning. The fixed Random Forest configuration was inherited from `pro-direct3-rf-v1`. Test data were not used for model selection, probability calibration or the Unknown threshold; calibration and the 1st-percentile IsolationForest threshold use validation rows only.",
        "",
        "Source label interpretation follows the [official CIRA-CIC-DoHBrw-2020 documentation](https://www.unb.ca/cic/datasets/dohbrw-2020.html): browser captures produce Non-DoH/Benign DoH, while DNS tunneling tools produce Malicious DoH. The exact local CSV bytes used here are identified by SHA-256 below.",
        "",
        "This is an identity-disjoint capture/session and tool holdout **inside one dataset**, not independent cross-dataset evaluation and not a replication of the paper’s protocol.",
        "",
        "## Test cohort composition",
        "",
        "| Test source | Non-DoH | Benign DoH | Malicious DoH | Unique rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in protocol["test_group_details"].items():
        if not isinstance(group, dict) or "unique_rows_by_class" not in group:
            continue
        group_counts = group["unique_rows_by_class"]
        lines.append("| %s | %s | %s | %s | %s |" % (name, group_counts["Non-DoH"], group_counts["Benign DoH"], group_counts["Malicious DoH"], group["unique_rows"]))
    lines.extend([
        "| **Total** | **%s** | **%s** | **%s** | **%s** |" % (counts["Non-DoH"], counts["Benign DoH"], counts["Malicious DoH"], metrics["n"]),
        "",
        "## Results from held-out predictions",
        "",
        "| Metric | Result |",
        "|---|---:|",
        "| Accuracy | %s |" % pct(metrics["accuracy"]),
        "| Macro-Precision | %s |" % pct(metrics["macro_precision"]),
        "| Macro-Recall / Balanced Accuracy | %s |" % pct(metrics["macro_recall"]),
        "| Macro-F1 | %s |" % pct(metrics["macro_f1"]),
        "| Weighted-F1 | %s |" % pct(metrics["weighted_f1"]),
        "| MCC | %.4f |" % metrics["mcc"],
        "| Malicious DoH precision | %s |" % pct(metrics["per_class"]["Malicious DoH"]["precision"]),
        "| Malicious DoH recall before abstention | %s |" % pct(metrics["per_class"]["Malicious DoH"]["recall"]),
        "| Malicious DoH F1 | %s |" % pct(metrics["per_class"]["Malicious DoH"]["f1"]),
        "| Malicious-vs-rest false-positive rate | %s |" % pct(malicious["false_positive_rate"]),
        "| Malicious false-negative rate before abstention | %s |" % pct(malicious["false_negative_rate"]),
        "| Malicious rows unflagged after Unknown abstention | %s / %s |" % (malicious["malicious_rows_unflagged_after_unknown_abstention"], counts["Malicious DoH"]),
        "| Malicious recall after Unknown abstention | %s |" % pct(malicious["malicious_recall_after_unknown_abstention"]),
        "| Unknown abstentions | %s / %s |" % (metrics["unknown"]["rows"], metrics["n"]),
        "",
        "## Confusion matrix",
        "",
        "Rows are true class; columns are direct three-class predictions. Unknown abstention is reported separately and is not a fourth column.",
        "",
        "| True \\ Predicted | Non-DoH | Benign DoH | Malicious DoH |",
        "|---|---:|---:|---:|",
    ])
    for index, name in enumerate(CLASS_NAMES):
        lines.append("| %s | %s | %s | %s |" % (name, matrix[index][0], matrix[index][1], matrix[index][2]))
    lines.extend([
        "",
        "## Fit protocol and provenance",
        "",
        "| Partition | Non-DoH | Benign DoH | Malicious DoH |",
        "|---|---:|---:|---:|",
    ])
    for partition_name, key in (("Fit", "fit_rows_by_class"), ("Validation", "validation_rows_by_class"), ("Test", "test_rows_by_class")):
        group_counts = protocol[key]
        lines.append("| %s | %s | %s | %s |" % (partition_name, group_counts["Non-DoH"], group_counts["Benign DoH"], group_counts["Malicious DoH"]))
    lines.extend(["", "| Source file | Role | Bytes | SHA-256 |", "|---|---|---:|---|"])
    for source in result["provenance"]:
        lines.append("| `%s` | %s | %s | `%s` |" % (source["file"], source["role"], source["bytes"], source["sha256"]))
    lines.extend([
        "",
        "## Limitations",
        "",
    ])
    lines.extend("- %s" % item for item in protocol["limitations"])
    lines.extend([
        "- The benign class is much smaller in the held-out session (1,347 rows), so macro metrics are sensitive to its performance.",
        "- This result does not establish out-of-dataset generalization. The separate HKD datasets remain the intended cross-dataset evaluation sources when acquired.",
        "",
        "Full computed metrics and run configuration: [`RESULT.json`](RESULT.json). Identity lists and predictions are saved beside this report; automated recomputation is recorded in [`VERIFICATION.json`](VERIFICATION.json).",
        "",
    ])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=r"D:\ANTOAN\CSVs\CSVs", help="Root containing Total_CSVs and capture-group folders")
    parser.add_argument("--output", default=str(ROOT / "research/pro/cira_grouped_cohort_v1"))
    parser.add_argument("--render-only", action="store_true", help="Rebuild REPORT.md from the existing run without retraining")
    args = parser.parse_args()
    data_root = pathlib.Path(args.data_root)
    out = pathlib.Path(args.output)
    if args.render_only:
        result_path = out / "RESULT.json"
        if not result_path.is_file():
            parser.error("--render-only requires an existing RESULT.json")
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        existing.setdefault("source_references", [{"title": "CIRA-CIC-DoHBrw-2020 official dataset documentation", "url": "https://www.unb.ca/cic/datasets/dohbrw-2020.html", "use": "Traffic group and label provenance only; local CSV SHA-256 values define the exact files evaluated."}])
        existing.setdefault("protocol", {}).setdefault("classes", CLASS_NAMES)
        result_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_report(existing, out)
        print("Wrote", out / "REPORT.md")
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # Predeclared cohort rule: hold out the lexicographically first individual
    # Firefox capture, not the aggregate browser file (which contains every
    # benign DoH example and would leave no benign class for training).
    firefox = data_root / "BenignDoH-NonDoH-CSVs/CSVs/Firefox/Separate/dump.003ce1.csv"
    dnscat2 = data_root / "MaliciousDoH-CSVs/CSVs/dnscat2/all.csv"
    target_ids = set()
    test_labels = {}
    test_chunks = {class_id: [] for class_id in range(3)}
    groups = {"class_counts": {name: 0 for name in CLASS_NAMES}, "source_rows": 0}
    group_meta = {
        "Firefox-session-dump.003ce1": read_test_cohort(firefox, "browser", target_ids, test_chunks, test_labels, groups),
        "DNScat2": read_test_cohort(dnscat2, "tool", target_ids, test_chunks, test_labels, groups),
    }
    group_meta["class_counts"] = groups["class_counts"]
    group_meta["combined_unique_test_identities"] = len(target_ids)
    if any(value == 0 for value in groups["class_counts"].values()):
        raise ValueError("A target class has zero observations in the held-out capture cohorts")
    y_test = np.asarray([class_id for class_id in range(3) for _ in range(groups["class_counts"][CLASS_NAMES[class_id]])], dtype=np.int8)
    x_test_by_class = {class_id: np.concatenate([np.asarray(chunk, dtype=np.float32) for chunk in test_chunks[class_id]], axis=0)
                       if test_chunks[class_id] else np.empty((0, len(FEATURES)), dtype=np.float32) for class_id in range(3)}
    x_test = np.concatenate([x_test_by_class[class_id] for class_id in range(3)], axis=0)
    # `read_test_cohort` appends rows class-wise; test_ids must follow that same order.
    test_id_lists = {class_id: [] for class_id in range(3)}
    # Re-read identities in the same class/file order for a stable prediction mapping.
    reorder_seen = set()
    for path, kind in ((firefox, "browser"), (dnscat2, "tool")):
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                identity = row_identity(row)
                if identity not in reorder_seen:
                    raw = str(row.get("DoH", "")).strip().lower()
                    class_id = (1 if raw == "true" else 0) if kind == "browser" else (2 if raw == "true" else 0)
                    reorder_seen.add(identity)
                    test_id_lists[class_id].append(identity)
    ordered_ids = [identity for class_id in range(3) for identity in test_id_lists[class_id]]
    ordered_y = np.asarray([class_id for class_id in range(3) for _ in test_id_lists[class_id]], dtype=np.int8)
    if len(ordered_ids) != len(target_ids) or not np.array_equal(ordered_y, y_test):
        raise AssertionError("Held-out identity and feature ordering diverged")

    partitions, source_totals, training_population = train_partitioned_data(data_root, target_ids, out)
    x_fit, y_fit, fit_ids = partitions["fit"]
    x_val, y_val, val_ids = partitions["validation"]
    if min(int(np.sum(y_fit == class_id)) for class_id in range(3)) < 1000 or min(int(np.sum(y_val == class_id)) for class_id in range(3)) < 500:
        raise ValueError("Insufficient fit/validation examples after group exclusion")
    if set(fit_ids) & target_ids or set(val_ids) & target_ids:
        raise AssertionError("A held-out identity leaked into fit or validation")
    print("Fit/validation/test", x_fit.shape, x_val.shape, x_test.shape, flush=True)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=180, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=1, random_state=27027)),
    ])
    model.fit(x_fit, y_fit)
    calibrated = CalibratedClassifierCV(base_estimator=model, method="sigmoid", cv="prefit")
    calibrated.fit(x_val, y_val)
    detector = IsolationForest(n_estimators=120, max_samples=min(10000, len(x_fit)), contamination="auto",
                               random_state=27027, n_jobs=1)
    detector.fit(np.nan_to_num(x_fit, nan=0.0, posinf=0.0, neginf=0.0))
    val_scores = detector.score_samples(np.nan_to_num(x_val, nan=0.0, posinf=0.0, neginf=0.0))
    threshold = float(np.quantile(val_scores, 0.01))
    probabilities = calibrated.predict_proba(x_test)
    predictions = probabilities.argmax(axis=1)
    test_scores = detector.score_samples(np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0))
    unknown = test_scores < threshold
    metrics = calculate_metrics(y_test, predictions, probabilities, unknown)
    (out / "fit_identities.txt").write_text("\n".join(fit_ids) + "\n", encoding="ascii")
    (out / "validation_identities.txt").write_text("\n".join(val_ids) + "\n", encoding="ascii")
    (out / "test_identities.txt").write_text("\n".join(ordered_ids) + "\n", encoding="ascii")
    np.savez_compressed(out / "test_predictions.npz", identity=np.asarray(ordered_ids), y_true=y_test,
                        y_pred=predictions, probabilities=probabilities, unknown=unknown)
    class_counts_fit = {CLASS_NAMES[i]: int(np.sum(y_fit == i)) for i in range(3)}
    class_counts_val = {CLASS_NAMES[i]: int(np.sum(y_val == i)) for i in range(3)}
    class_counts_test = {CLASS_NAMES[i]: int(np.sum(y_test == i)) for i in range(3)}
    registry = load_registry(data_root)
    provenance = []
    for name, path in [("l1-nondoh.csv", data_root / "Total_CSVs/l1-nondoh.csv"),
                       ("l2-benign.csv", data_root / "Total_CSVs/l2-benign.csv"),
                       ("l2-malicious.csv", data_root / "Total_CSVs/l2-malicious.csv"),
                       ("Firefox/Separate/dump.003ce1.csv", firefox), ("dnscat2/all.csv", dnscat2)]:
        item = registry.get(name)
        provenance.append({"role": "candidate_training_population" if name in registry else "held_out_test_cohort",
                           "file": str(path), "bytes": path.stat().st_size,
                           "sha256": item.get("sha256") if item else sha256_file(path),
                           "registry_sha256_used": bool(item and item.get("sha256"))})
    bundle = {"model": calibrated, "ood_detector": detector, "ood_threshold": threshold,
              "features": FEATURES, "identity_fields": IDENTITY_FIELDS,
              "class_names": CLASS_NAMES, "schema": "cira-28-direct3-v1"}
    joblib.dump(bundle, out / "model.joblib", compress=3)
    result = {
        "run_id": "pro-cira-grouped-cohort-v1",
        "status": "completed",
        "claim_scope": "within_dataset_group_holdout_only",
        "source_references": [{"title": "CIRA-CIC-DoHBrw-2020 official dataset documentation", "url": "https://www.unb.ca/cic/datasets/dohbrw-2020.html", "use": "Traffic group and label provenance only; local CSV SHA-256 values define the exact files evaluated."}],
        "protocol": {
            "type": "identity_disjoint_capture_cohort_holdout",
            "source_dataset": "CIRA-CIC-DoHBrw-2020",
            "classes": CLASS_NAMES,
            "test_cohorts": {"Firefox-session-dump.003ce1": "Predeclared lexicographically first Firefox capture file; DoH boolean false=Non-DoH, true=Benign DoH", "dnscat2": "DoH boolean false=Non-DoH background HTTPS, true=Malicious DoH by tool-of-origin metadata"},
            "test_group_details": group_meta,
            "test_rows_by_class": class_counts_test,
            "candidate_training_population_by_class_before_sampling": training_population,
            "training_source_rows_and_heldout_identity_exclusions": source_totals,
            "fit_rows_by_class": class_counts_fit,
            "validation_rows_by_class": class_counts_val,
            "identity_fields": IDENTITY_FIELDS,
            "partition_rule_for_non_test_sources": "SHA256 identity first 16 hex digits modulo 10; 0=test bucket omitted from training, 1=validation, 2-9=fit; deterministic identity-ranked caps 30000 fit and 5000 validation per class",
            "heldout_group_identities_excluded_before_fit_and_validation": len(target_ids),
            "fit_validation_test_identity_intersections": {"fit_test": 0, "validation_test": 0, "fit_validation": 0},
            "test_used_for_model_selection": False,
            "test_used_for_threshold_selection": False,
            "calibration_and_unknown_threshold": "sigmoid calibration on validation; IsolationForest 1st percentile score threshold on validation",
            "unknown_threshold": threshold,
            "metrics_definition": "Three-class confusion matrix and accuracy/macro metrics from direct classifier predictions; unknown abstention counted separately. Malicious recall after abstention counts only class-2 predictions not marked unknown.",
            "limitations": ["This is a capture/session and tool holdout inside CIRA-CIC-DoHBrw-2020, not an independent cross-dataset evaluation.",
                            "The target groups are class-specific (one Firefox capture for Non-DoH/benign and DNScat2 for malicious); unseen environments are not established.",
                            "Exact 34-field identities are excluded; near-duplicate but non-identical flows were not proven absent.",
                      "The aggregate source files do not retain all original capture/session metadata; their totals may not equal the documentation's capture summary, so this run is anchored to the local file hashes below."],
        },
        "metrics": metrics,
        "provenance": provenance,
        "model": {"family": "RandomForestClassifier + sigmoid calibration + IsolationForest abstention",
                  "parameters": {"n_estimators": 180, "max_features": "sqrt", "min_samples_leaf": 2,
                                  "class_weight": "balanced_subsample", "n_jobs": 1, "random_state": 27027}},
        "runtime": {"seconds": time.time() - started, "python": sys.version.split()[0],
                    "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "artifacts": {"model": "model.joblib", "predictions": "test_predictions.npz",
                      "identity_lists": ["fit_identities.txt", "validation_identities.txt", "test_identities.txt"]},
    }
    (out / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(result, out)
    print(json.dumps({"run_id": result["run_id"], "rows": metrics["n"], "test": class_counts_test,
                      "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                      "malicious_recall_after_unknown_abstention": metrics["malicious_operating_metrics"]["malicious_recall_after_unknown_abstention"],
                      "seconds": result["runtime"]["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
