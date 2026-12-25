"""Evaluate the frozen direct3 model on a provenance-labelled PCAP cohort.

Labels are assigned at capture scope by a supplied manifest. This tool never
fits or calibrates a model, never selects thresholds, and never treats Unknown
abstentions as correct predictions. Results are only as valid as the capture
labeling basis documented by the dataset owner.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import pathlib
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import f1_score, recall_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
RUN = ROOT / "research" / "pro" / "direct3_rf_v1"
DEFAULT_OUTPUT = ROOT / "research" / "pro" / "pcap_evaluations"
CLASS_NAMES = ["Non-DoH", "Benign DoH", "Malicious DoH"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
MAX_CAPTURE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_FLOWS = 250000


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def confusion_with_unknown(y_true, y_pred, unknown):
    """3 actual classes by 4 predicted outcomes; Unknown is prediction column 4."""
    matrix = [[0, 0, 0, 0] for _ in CLASS_NAMES]
    for actual, predicted, abstained in zip(y_true, y_pred, unknown):
        matrix[int(actual)][3 if bool(abstained) else int(predicted)] += 1
    return matrix


def select_flows(flows, spec):
    """Apply an explicit manifest flow filter; never infer DoH from port alone."""
    if not isinstance(spec, dict):
        raise ValueError("Each capture requires an explicit flow_filter object")
    kind = spec.get("kind")
    if kind == "all":
        return list(flows)
    if kind != "endpoint_port":
        raise ValueError("flow_filter.kind must be 'all' or 'endpoint_port'")
    ports = spec.get("ports")
    protocols = spec.get("protocols")
    if not isinstance(ports, list) or not ports or any(not isinstance(x, int) or x < 1 or x > 65535 for x in ports):
        raise ValueError("endpoint_port filter requires integer ports in [1, 65535]")
    if not isinstance(protocols, list) or not protocols or any(str(x).upper() not in ("TCP", "UDP") for x in protocols):
        raise ValueError("endpoint_port filter requires TCP and/or UDP protocols")
    ports = set(ports)
    protocols = set(str(x).upper() for x in protocols)
    return [flow for flow in flows if flow["protocol"] in protocols and
            (int(flow["source_port"]) in ports or int(flow["destination_port"]) in ports)]


def summarize_metrics(y_true, y_pred, unknown):
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)
    unknown = np.asarray(unknown, dtype=bool)
    if not (len(y_true) == len(y_pred) == len(unknown)):
        raise ValueError("Truth, predictions and abstentions must have equal lengths")
    if len(y_true) == 0:
        raise ValueError("No labeled flows remain after parsing and overlap filtering")
    if np.any((y_true < 0) | (y_true > 2)) or np.any((y_pred < 0) | (y_pred > 2)):
        raise ValueError("Class indices must be 0, 1 or 2")

    present = sorted(set(int(value) for value in y_true))
    accepted = ~unknown
    correct = accepted & (y_pred == y_true)
    result = {
        "rows": int(len(y_true)),
        "class_order": CLASS_NAMES,
        "predicted_outcome_order": CLASS_NAMES + ["Unknown / Needs Review"],
        "true_class_counts": {name: int(np.sum(y_true == i)) for i, name in enumerate(CLASS_NAMES)},
        "predicted_outcome_counts": {
            **{name: int(np.sum(accepted & (y_pred == i))) for i, name in enumerate(CLASS_NAMES)},
            "Unknown / Needs Review": int(unknown.sum()),
        },
        "confusion_matrix_3x4": confusion_with_unknown(y_true, y_pred, unknown),
        "coverage": float(accepted.mean()),
        "unknown_rate": float(unknown.mean()),
        "accuracy_three_class_unknown_is_error": float(correct.mean()) if len(present) == 3 else None,
        "correct_label_rate_on_observed_cohort_unknown_is_error": float(correct.mean()),
        "observed_true_classes": [CLASS_NAMES[i] for i in present],
        "three_class_metrics_available": len(present) == 3,
        "metric_scope_note": "Metrics are computed from capture-level ground truth. Unknown/Needs Review counts as an incorrect prediction. Three-class macro metrics are reported only when all three true classes are represented.",
    }
    # Class-conditioned metrics are meaningful on a positive-only or partial
    # cohort, but must not be presented as full three-class performance.
    for index, name in enumerate(CLASS_NAMES):
        class_rows = y_true == index
        if class_rows.any():
            result[name.lower().replace("-", "_").replace(" ", "_") + "_recall_including_unknown_as_miss"] = float(
                np.sum(class_rows & accepted & (y_pred == index)) / np.sum(class_rows)
            )
    if len(present) == 3:
        # Unknown is mapped to an out-of-scope class. It therefore contributes
        # a false negative to the actual class but cannot become a class TP.
        metric_pred = np.where(unknown, -1, y_pred)
        result["macro_f1_three_class_unknown_is_error"] = float(
            f1_score(y_true, metric_pred, labels=[0, 1, 2], average="macro", zero_division=0)
        )
        result["macro_recall_three_class_unknown_is_error"] = float(
            recall_score(y_true, metric_pred, labels=[0, 1, 2], average="macro", zero_division=0)
        )
    else:
        result["macro_f1_three_class_unknown_is_error"] = None
        result["macro_recall_three_class_unknown_is_error"] = None
        result["partial_cohort_warning"] = "Accuracy and three-class macro metrics are withheld because the cohort lacks one or more true classes. The observed-cohort correct-label rate and present-class recalls are cohort-specific diagnostics and must not be compared with a complete three-class test."
    return result


def load_manifest(manifest_path):
    manifest_path = pathlib.Path(manifest_path).resolve()
    raw = manifest_path.read_bytes()
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Manifest exceeds 2 MB")
    manifest = json.loads(raw.decode("utf-8-sig"))
    if manifest.get("version") != 1:
        raise ValueError("Manifest version must be 1")
    if manifest.get("label_unit") != "capture_all_flows":
        raise ValueError("Manifest must explicitly set label_unit to capture_all_flows")
    if not str(manifest.get("dataset_id", "")).strip() or not str(manifest.get("source_url", "")).strip():
        raise ValueError("Manifest must include dataset_id and source_url")
    if not str(manifest.get("citation", "")).strip():
        raise ValueError("Manifest must include the dataset citation")
    if not str(manifest.get("independence_basis", "")).strip():
        raise ValueError("Manifest must state the source-cohort independence basis")
    if not str(manifest.get("labeling_basis", "")).strip():
        raise ValueError("Manifest must document how capture labels were assigned")
    entries = manifest.get("captures")
    if not isinstance(entries, list) or not entries or len(entries) > 10000:
        raise ValueError("Manifest captures must be a non-empty list (maximum 10,000)")
    return manifest, raw, manifest_path.parent


def resolve_capture(data_root, relative_path):
    relative = pathlib.Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Capture path must be relative and cannot contain '..'")
    root = pathlib.Path(data_root).resolve(strict=True)
    candidate = (root / relative).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("Capture path escapes the supplied data root: " + str(relative_path))
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError("Capture entry must resolve to a regular file under data root")
    return candidate


def prepare_output_directory(output_root):
    output_root = pathlib.Path(output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory to preserve prior artifacts")
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root


def run_evaluation(manifest_path, data_root, output_root=None):
    # Delayed import keeps pure metric tests independent of parser import state.
    from pro.dohmeter_pcap import analyze_bytes, FEATURES as PCAP_FEATURES

    started = time.perf_counter()
    manifest, manifest_bytes, _ = load_manifest(manifest_path)
    source_name = str(manifest["dataset_id"])
    source_key = source_name.strip().lower()
    if "cira" in source_key or "dohbrw" in source_key:
        raise ValueError("CIRA PCAPs cannot be treated as an external cohort without a verified row-level identity overlap audit")

    bundle = joblib.load(str(RUN / "model.joblib"))
    model_result = json.loads((RUN / "RESULT.json").read_text(encoding="utf-8"))
    feature_names = list(bundle["features"])
    if feature_names != list(PCAP_FEATURES):
        raise ValueError("PCAP extractor feature order does not match the frozen model")
    class_names = list(bundle["class_names"])
    if class_names != CLASS_NAMES:
        raise ValueError("Model class order differs from the evaluator's documented class order")
    if output_root is None:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        output_root = DEFAULT_OUTPUT / (source_name + "-" + stamp)
    output_root = prepare_output_directory(output_root)

    rows = []
    capture_flow_counts = {}
    capture_indices = {}
    seen_capture_names = set()
    seen_capture_hashes = set()
    for entry in manifest["captures"]:
        if not isinstance(entry, dict):
            raise ValueError("Each capture manifest entry must be an object")
        rel = pathlib.PurePosixPath(str(entry.get("path", "")))
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError("Capture paths must be relative and cannot contain '..'")
        rel_name = rel.as_posix()
        if rel_name in seen_capture_names:
            raise ValueError("Duplicate capture path in manifest: " + rel_name)
        seen_capture_names.add(rel_name)
        label = str(entry.get("label", ""))
        if label not in CLASS_TO_INDEX:
            raise ValueError("Unknown capture label for %s: %s" % (rel_name, label))
        if not str(entry.get("label_evidence", "")).strip():
            raise ValueError("Each capture requires a label_evidence reference: " + rel_name)
        if not str(entry.get("flow_filter_basis", "")).strip():
            raise ValueError("Each capture requires a flow_filter_basis reference: " + rel_name)
        if not isinstance(entry.get("flow_filter"), dict):
            raise ValueError("Each capture requires an explicit flow_filter: " + rel_name)

        path = resolve_capture(data_root, rel_name)
        size = path.stat().st_size
        if size <= 0 or size > MAX_CAPTURE_BYTES:
            raise ValueError("Capture is empty or exceeds 100 MB: " + rel_name)
        capture_bytes = path.read_bytes()
        source_hash = sha256_bytes(capture_bytes)
        if source_hash in seen_capture_hashes:
            raise ValueError("Duplicate capture content is listed more than once; deduplicate the cohort: " + rel_name)
        seen_capture_hashes.add(source_hash)
        declared_hash = entry.get("sha256")
        if declared_hash and str(declared_hash).lower() != source_hash:
            raise ValueError("Capture SHA-256 differs from manifest: " + rel_name)
        parsed = analyze_bytes(capture_bytes)
        selected_flows = select_flows(parsed["flows"], entry["flow_filter"])
        if not selected_flows:
            raise ValueError("No flows remain after applying the explicit filter: " + rel_name)
        capture_flow_counts[rel_name] = {
            "flows_seen": int(parsed["flow_count"]),
            "flows_used": int(len(selected_flows)),
            "flows_filtered_out": int(parsed["flow_count"] - len(selected_flows)),
            "packets_seen": int(parsed["packets_seen"]),
            "unsupported_packets": int(parsed["unsupported_packets"]),
        }
        if len(rows) + len(selected_flows) > MAX_TOTAL_FLOWS:
            raise ValueError("Cohort exceeds the 250,000-flow limit")
        capture_indices[rel_name] = []
        for flow_index, flow in enumerate(selected_flows):
            vector = [flow["features"].get(name) for name in feature_names]
            capture_indices[rel_name].append(len(rows))
            rows.append({
                "capture_path": rel_name, "capture_sha256": source_hash,
                "capture_label": label, "label_evidence": str(entry["label_evidence"]),
                "flow_index": flow_index, "features": vector,
                "packets_seen": parsed["packets_seen"],
                "flow_filter": entry["flow_filter"],
            })

    if not rows:
        raise ValueError("No flows were extracted from the listed captures")
    matrix = np.asarray([row["features"] for row in rows], dtype=float)
    probabilities = bundle["model"].predict_proba(matrix)
    scores = bundle["ood_detector"].score_samples(
        np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    )
    predictions = probabilities.argmax(axis=1).astype(np.int8)
    unknown = scores < float(bundle["ood_threshold"])
    truth = np.asarray([CLASS_TO_INDEX[row["capture_label"]] for row in rows], dtype=np.int8)
    metrics = summarize_metrics(truth, predictions, unknown)
    for i, row in enumerate(rows):
        row.update({
            "prediction": "Unknown / Needs Review" if unknown[i] else class_names[int(predictions[i])],
            "raw_prediction": class_names[int(predictions[i])],
            "confidence": float(probabilities[i].max()),
            "ood_score": float(scores[i]),
            "probabilities": {class_names[j]: float(probabilities[i, j]) for j in range(3)},
        })

    capture_metadata = []
    for entry in manifest["captures"]:
        capture_path = resolve_capture(data_root, entry["path"])
        capture_metadata.append({
            "path": pathlib.PurePosixPath(str(entry["path"])).as_posix(),
            "label": entry["label"], "label_evidence": entry["label_evidence"],
            "flow_filter_basis": entry["flow_filter_basis"],
            "flow_filter": entry["flow_filter"],
            "bytes": capture_path.stat().st_size, "sha256": sha256_file(capture_path),
            **capture_flow_counts[pathlib.PurePosixPath(str(entry["path"])).as_posix()],
        })
    per_capture_metrics = {}
    for capture in capture_metadata:
        relative_path = capture["path"]
        indices = np.asarray(capture_indices.get(relative_path, []), dtype=int)
        if not len(indices):
            continue
        capture_truth = truth[indices]
        capture_prediction = predictions[indices]
        capture_unknown = unknown[indices]
        capture_correct = (~capture_unknown) & (capture_prediction == capture_truth)
        per_capture_metrics[relative_path] = {
            "rows": int(len(indices)),
            "true_label": capture["label"],
            "correct_label_rate_unknown_is_error": float(capture_correct.mean()),
            "unknown_rate": float(capture_unknown.mean()),
            "predicted_outcome_counts": {
                **{name: int(np.sum((~capture_unknown) & (capture_prediction == i))) for i, name in enumerate(CLASS_NAMES)},
                "Unknown / Needs Review": int(capture_unknown.sum()),
            },
        }
    result = {
        "status": "completed_frozen_model_pcap_cohort",
        "evaluation_id": source_name + "-pcap-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "dataset": {
            "dataset_id": source_name, "source_url": manifest["source_url"],
            "citation": manifest["citation"], "labeling_basis": manifest["labeling_basis"],
            "independence_basis": manifest["independence_basis"],
            "label_unit": "capture_all_flows", "manifest_sha256": sha256_bytes(manifest_bytes),
            "captures": capture_metadata,
        },
        "protocol": {
            "type": "frozen_model_labeled_capture_cohort_evaluation",
            "model_run_id": model_result["run_id"],
            "model_sha256": sha256_file(RUN / "model.joblib"),
            "feature_schema": "dohmeter-cira-28-v1", "feature_count": len(feature_names),
            "threshold_source": "unchanged validation-derived Unknown threshold in the frozen candidate model",
            "fit_or_threshold_selection_on_external_data": False,
            "split_unit": "capture_file; all flows inherit the capture-level label",
            "source_independence_status": "Declared in the manifest and not automatically verified by this evaluator.",
            "identity_overlap_audit": "Exact 34-field CIRA row identity is not reconstructed from PCAP metadata; CIRA source cohorts are refused and the declared independent capture provenance must be reviewed.",
        },
        "metrics": metrics,
        "per_capture_metrics": per_capture_metrics,
        "runtime": {"elapsed_seconds": float(time.perf_counter() - started), "flows_per_second": float(len(rows) / max(time.perf_counter() - started, 1e-12))},
        "limitations": [
            "Capture-level labels are inherited by every extracted flow; mixed-content captures require finer labels or must be excluded.",
            "Three-class macro metrics are withheld unless the capture cohort contains all three true classes.",
            "Unknown/Needs Review is treated as an incorrect prediction for class recall and accuracy.",
            "External test data do not tune the model, calibration or abstention threshold.",
            "DoHMeter-compatible extraction is an offline implementation; feature equivalence to upstream extraction must be validated for the source capture environment.",
        ],
    }
    prediction_path = output_root / "predictions.csv"
    import csv
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["capture_path", "capture_sha256", "flow_index", "true_label", "prediction", "raw_prediction", "unknown", "confidence", "ood_score", "p_non_doh", "p_benign_doh", "p_malicious_doh"])
        for row in rows:
            probs = row["probabilities"]
            writer.writerow([row["capture_path"], row["capture_sha256"], row["flow_index"], row["capture_label"], row["prediction"], row["raw_prediction"], int(row["prediction"] == "Unknown / Needs Review"), row["confidence"], row["ood_score"], probs[CLASS_NAMES[0]], probs[CLASS_NAMES[1]], probs[CLASS_NAMES[2]]])
    result["artifacts"] = {"predictions_csv": str(prediction_path), "result_json": str(output_root / "RESULT.json")}
    (output_root / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Version-1 capture label/provenance JSON")
    parser.add_argument("--data-root", required=True, help="Directory containing manifest-relative PCAP/PCAPNG files")
    parser.add_argument("--output", default=None, help="Empty/new output directory; defaults to a unique directory under research/pro/pcap_evaluations")
    args = parser.parse_args()
    try:
        result = run_evaluation(args.manifest, args.data_root, args.output)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit("PCAP cohort evaluation stopped without a result: " + str(error))
    print(json.dumps({"status": result["status"], "dataset_id": result["dataset"]["dataset_id"], "metrics": result["metrics"], "artifacts": result["artifacts"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
