#!/usr/bin/env python3
"""Evaluate the CIRA candidate on the source-labeled Korving DNS2TCP capture.

Labels are capture-specific and derived only from the published topology and
the capture's DoH file-transfer scenario. This is a two-supported-class test:
the trace contains no benign DoH cohort and cannot validate full three-class
or deployment performance.
"""
from __future__ import print_function

import argparse
import csv
import hashlib
import http.client
import io
import json
import math
import os
import pathlib
import secrets
import time


APP = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("DT027_DATA_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "data" / "Total_CSVs")))
DIRECT3 = APP / "research" / "pro" / "direct3_rf_v1"
DEFAULT_PCAP = (APP / "data" / "external_pcap" / "extracted" / "korving-dns2tcp-v1" /
                "601736c56a18195d7536f92f603f6e11" / "dnsoverhttps" / "dns.pcap")
DEFAULT_OUTPUT = APP / "research" / "pro" / "external_evaluations" / "korving_labeled_pcap_v1" / "RESULT.json"
EXPECTED_CAPTURE_SHA256 = "7459aef271c1811242b14c6cd7c0c1c436e890299fd15316633c0fb97af78ce7"
SOURCE_REPOSITORY = "https://github.com/Korving-F/doh-tunnel-dataset"
SOURCE_README = "https://github.com/Korving-F/doh-tunnel-dataset#consume-datasets"
MODEL_ID = "pro-direct3-rf-v1"
RUN_ID = "korving-dns2tcp-source-labeled-cohort-v1"
CLASSES = ["Non-DoH", "Benign DoH", "Malicious DoH"]
PREDICTIONS = CLASSES + ["Unknown / Needs Review"]
IDENTITY_NONFEATURES = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"]
SOURCES = [("l1-nondoh.csv", 0), ("l2-benign.csv", 1), ("l2-malicious.csv", 2)]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canon(value):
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
    except (TypeError, ValueError):
        return text


def cira_identity(row, fields):
    raw = "\x1f".join(canon(row.get(name)) for name in fields).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def source_label(protocol, source_port, destination_port):
    """Apply the Korving file-transfer capture's documented port contract."""
    try:
        sport, dport = int(source_port), int(destination_port)
    except (TypeError, ValueError):
        raise ValueError("Capture flow has a missing or invalid port")
    ports = {sport, dport}
    protocol = str(protocol).upper()
    if protocol == "TCP" and 443 in ports:
        return 2, "malicious_doh_tcp443"
    if protocol == "TCP" and 8053 in ports:
        return 0, "non_doh_http_tcp8053"
    if protocol == "UDP" and 53 in ports:
        return 0, "non_doh_dns_udp53"
    raise ValueError("Flow falls outside the three documented capture roles")


def confusion_matrix(y_true, y_pred):
    matrix = [[0 for _ in PREDICTIONS] for _ in CLASSES]
    if len(y_true) != len(y_pred):
        raise ValueError("Label and prediction counts differ")
    for actual, predicted in zip(y_true, y_pred):
        if actual not in range(len(CLASSES)) or predicted not in range(len(PREDICTIONS)):
            raise ValueError("Unknown class index")
        matrix[actual][predicted] += 1
    return matrix


def metrics_from_matrix(matrix):
    supports = [sum(row) for row in matrix]
    total = sum(supports)
    if not total:
        raise ValueError("No independent flows remain after overlap exclusion")
    per_class = {}
    for index, name in enumerate(CLASSES):
        tp = matrix[index][index]
        fn = supports[index] - tp
        fp = sum(matrix[row][index] for row in range(len(CLASSES)) if row != index)
        precision = float(tp) / (tp + fp) if tp + fp else (0.0 if supports[index] else None)
        recall = float(tp) / supports[index] if supports[index] else None
        f1 = (2.0 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall
              else 0.0 if supports[index] else None)
        per_class[name] = {"support": supports[index], "precision": precision,
                           "recall": recall, "f1": f1, "missed_rows": fn}
    supported_f1 = [per_class[name]["f1"] for i, name in enumerate(CLASSES) if supports[i] > 0]
    correct = sum(matrix[index][index] for index in range(len(CLASSES)))
    malicious = per_class["Malicious DoH"]
    negative_support = sum(supports[:-1])
    malicious_fp = sum(matrix[row][2] for row in range(2))
    return {
        "n": total,
        "accuracy_unknown_as_error": float(correct) / total,
        "macro_f1_supported_classes_only": sum(supported_f1) / len(supported_f1),
        "supported_classes": [CLASSES[i] for i, n in enumerate(supports) if n > 0],
        "absent_classes": [CLASSES[i] for i, n in enumerate(supports) if n == 0],
        "per_class": per_class,
        "malicious_recall": malicious["recall"],
        "malicious_f1": malicious["f1"],
        "malicious_missed_rows_including_unknown": malicious["missed_rows"],
        "malicious_false_negative_rate_including_unknown": (
            float(malicious["missed_rows"]) / malicious["support"] if malicious["support"] else None),
        "malicious_false_positive_rate_on_known_nonmalicious": (
            float(malicious_fp) / negative_support if negative_support else None),
        "unknown_rows": sum(row[3] for row in matrix),
        "confusion_matrix_true_rows_pred_columns": matrix,
        "confusion_matrix_true_labels": CLASSES,
        "confusion_matrix_prediction_labels": PREDICTIONS,
    }


def get_json(host, port, path, timeout=30):
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    connection.request("GET", path, headers={"Host": "%s:%d" % (host, port)})
    response = connection.getresponse()
    body = response.read()
    status = response.status
    connection.close()
    if status != 200:
        raise RuntimeError("API GET %s returned HTTP %d: %s" % (path, status, body[:500].decode("utf-8", "replace")))
    return json.loads(body.decode("utf-8"))


def run_api_pcap(blob, filename, host, port):
    boundary = "----DoHSentinelLabeled" + secrets.token_hex(16)
    body = (b"--" + boundary.encode("ascii") + b"\r\n" +
            ("Content-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n" % filename).encode("utf-8") +
            b"Content-Type: application/vnd.tcpdump.pcap\r\n\r\n" + blob +
            b"\r\n--" + boundary.encode("ascii") + b"--\r\n")
    started = time.perf_counter()
    connection = http.client.HTTPConnection(host, port, timeout=180)
    connection.request("POST", "/api/pcap/analyze", body=body,
                       headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                                "Content-Length": str(len(body)), "Host": "%s:%d" % (host, port)})
    response = connection.getresponse()
    payload = response.read()
    elapsed = time.perf_counter() - started
    status = response.status
    connection.close()
    if status != 200:
        raise RuntimeError("PCAP API returned HTTP %d: %s" % (status, payload[:800].decode("utf-8", "replace")))
    result = json.loads(payload.decode("utf-8"))
    export_path = result.get("dohmeter_download_url")
    if not export_path:
        raise RuntimeError("API did not return the model's DoHMeter prediction export")
    export_connection = http.client.HTTPConnection(host, port, timeout=180)
    export_connection.request("GET", export_path, headers={"Host": "%s:%d" % (host, port)})
    export_response = export_connection.getresponse()
    export_bytes = export_response.read()
    export_status = export_response.status
    export_connection.close()
    if export_status != 200:
        raise RuntimeError("Could not consume per-flow inference export (HTTP %d)" % export_status)
    return result, export_bytes, elapsed


def fit_input_vectors(app_root, cira_dir, features):
    """Build a conservative exact 28-input overlap set for all locked CIRA rows."""
    id_path_by_partition = {name: DIRECT3 / (name + "_identities.txt")
                            for name in ("fit", "validation", "test")}
    partition_ids = set()
    for path in id_path_by_partition.values():
        if not path.is_file():
            raise FileNotFoundError("Missing locked CIRA identity list: " + str(path))
        with path.open("r", encoding="ascii") as stream:
            partition_ids.update(line.strip() for line in stream if line.strip())
    identity_fields = IDENTITY_NONFEATURES + list(features)
    matched_ids = set()
    vectors = set()
    for name, _label in SOURCES:
        path = pathlib.Path(cira_dir) / name
        if not path.is_file():
            raise FileNotFoundError("CIRA CSV required for overlap audit not found: " + str(path))
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = set(identity_fields)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("CIRA source feature contract does not match the locked model")
            for row in reader:
                fp = cira_identity(row, identity_fields)
                if fp in partition_ids:
                    matched_ids.add(fp)
                    vectors.add(tuple(canon(row.get(feature)) for feature in features))
    if matched_ids != partition_ids:
        raise ValueError("Could not rejoin all locked CIRA fit/validation/test identities to their source CSVs")
    return vectors, len(partition_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap", default=str(DEFAULT_PCAP))
    parser.add_argument("--capture-sha256", default=EXPECTED_CAPTURE_SHA256)
    parser.add_argument("--cira-csv-dir", default=str(DATA))
    parser.add_argument("--api-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8766)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-bytes", type=int, default=100 * 1024 * 1024)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    pcap_path = pathlib.Path(args.pcap).resolve()
    output_path = pathlib.Path(args.output).resolve()
    if output_path.exists() and not args.replace:
        raise SystemExit("Refusing to overwrite existing result; pass --replace after review")
    if args.api_host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Evaluation only permits the loopback DoH Sentinel API")
    actual_capture_hash = sha256_file(pcap_path)
    if actual_capture_hash.lower() != EXPECTED_CAPTURE_SHA256 or actual_capture_hash.lower() != args.capture_sha256.lower():
        raise SystemExit("Capture hash differs from the pinned Korving DNS2TCP file-transfer trace")
    if pcap_path.stat().st_size <= 0 or pcap_path.stat().st_size > args.max_bytes:
        raise SystemExit("PCAP size is outside configured bounds")
    blob = pcap_path.read_bytes()

    status = get_json(args.api_host, args.api_port, "/api/status")
    if status.get("product") != "DoH Sentinel Pro":
        raise SystemExit("The loopback API is not the expected DoH Sentinel Pro service")
    registry = get_json(args.api_host, args.api_port, "/api/pro/registry")
    model_entry = next((item for item in registry.get("candidate_models", []) if item.get("model_id") == MODEL_ID), None)
    if not model_entry:
        raise SystemExit("The expected direct3 checkpoint is not registered")
    checkpoint_path = (APP / model_entry["checkpoint"]).resolve()
    model_hash = sha256_file(checkpoint_path)
    if model_hash != model_entry.get("checkpoint_sha256"):
        raise SystemExit("Local model checkpoint hash does not match the registry")
    api_model_entry = next((item for item in get_json(args.api_host, args.api_port, "/api/pro/registry").get("candidate_models", [])
                            if item.get("model_id") == MODEL_ID), None)
    if not api_model_entry or api_model_entry.get("checkpoint_sha256") != model_hash:
        raise SystemExit("Local checkpoint does not match the model registry served by the inference API")
    features = list(model_entry.get("compatibility", {}).get("input_features", []))
    if len(features) != 28:
        raise SystemExit("Expected the registered DoHMeter-compatible CIRA 28-feature contract")

    cira_vectors, cira_locked_identities = fit_input_vectors(APP, args.cira_csv_dir, features)
    started = time.perf_counter()
    response, export_bytes, api_seconds = run_api_pcap(blob, pcap_path.name, args.api_host, args.api_port)
    elapsed = time.perf_counter() - started
    if response.get("pcap_model", {}).get("run_id") != MODEL_ID:
        raise SystemExit("API used an unexpected model run")
    if response.get("flow_count") != response.get("pcap_model", {}).get("rows"):
        raise SystemExit("Parser and model export flow counts differ")

    y_true, y_pred, roles = [], [], {"malicious_doh_tcp443": 0, "non_doh_http_tcp8053": 0, "non_doh_dns_udp53": 0}
    overlap_rows = 0
    overlap_roles = {"malicious_doh_tcp443": 0, "non_doh_http_tcp8053": 0, "non_doh_dns_udp53": 0}
    exported_rows = 0
    prediction_digest = hashlib.sha256()
    with io.StringIO(export_bytes.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(features + ["source_port", "destination_port", "protocol", "prediction", "raw_prediction"]).issubset(reader.fieldnames or []):
            raise SystemExit("DoHMeter export is missing ports, predictions or required model features")
        for row_number, row in enumerate(reader):
            exported_rows += 1
            truth, role = source_label(row["protocol"], row["source_port"], row["destination_port"])
            roles[role] += 1
            vector = tuple(canon(row.get(feature)) for feature in features)
            if vector in cira_vectors:
                overlap_rows += 1
                overlap_roles[role] += 1
                continue
            try:
                prediction = PREDICTIONS.index(row.get("prediction", ""))
            except ValueError:
                raise SystemExit("API returned an unrecognized final prediction")
            y_true.append(truth)
            y_pred.append(prediction)
            prediction_digest.update(("%d\t%d\t%d\n" % (row_number, truth, prediction)).encode("ascii"))
    if exported_rows != response.get("flow_count"):
        raise SystemExit("Exported row count does not match the PCAP parser flow count")
    if sum(roles.values()) != exported_rows:
        raise SystemExit("Source label roles do not account for every flow")
    if roles["malicious_doh_tcp443"] == 0 or roles["non_doh_http_tcp8053"] == 0 or roles["non_doh_dns_udp53"] == 0:
        raise SystemExit("Capture does not contain all three documented network roles")
    matrix = confusion_matrix(y_true, y_pred)
    metrics = metrics_from_matrix(matrix)
    result = {
        "run_id": RUN_ID,
        "status": "completed_source_labeled_controlled_pcap_cohort",
        "scope": "One Korving-F DNS2TCP file-transfer capture; source-labeled DoH link plus non-DoH support flows; not full three-class or deployment validation.",
        "source": {
            "dataset_id": "Korving-F-DoH-Tunnel-Dataset-PCAP",
            "repository": SOURCE_REPOSITORY,
            "capture_path": "doh_tunnel_file_transfer/601736c56a18195d7536f92f603f6e11/.../dnsoverhttps/dns.pcap",
            "capture_sha256": actual_capture_hash,
            "capture_bytes": len(blob),
            "source_scenario": "DNS2TCP file transfer over a DoH tunnel",
            "source_label_contract": {
                "source_readme": SOURCE_README,
                "TCP/443": "DoH client-to-server HTTPS link; Malicious DoH for this dedicated file-transfer scenario",
                "TCP/8053": "HTTP after TLS termination; Non-DoH",
                "UDP/53": "DNS from DoH proxy to tunnel server; Non-DoH",
                "benign_doh_present": False,
                "scope_note": "The port map is source-specific to this controlled capture and is not a general DoH labeling rule."
            }
        },
        "model": {"model_id": MODEL_ID, "checkpoint_sha256": model_hash,
                  "source_training_run": response["pcap_model"]["run_id"],
                  "feature_schema": response["pcap_model"]["schema"],
                  "feature_count": len(features), "unknown_threshold": "frozen validation-derived artifact threshold"},
        "protocol": {
            "labeling": "Source-documented port roles and capture scenario; labels generated independently of predictions.",
            "prediction": "Actual per-flow final API prediction; Unknown counts as an error/miss.",
            "cira_exact_model_input_overlap": "Exact canonical 28-feature vector match against all locked CIRA fit/validation/test identities; matching external flows are excluded conservatively.",
            "cira_locked_identities_audited": cira_locked_identities,
            "cira_exact_vector_overlap_rows_excluded": overlap_rows,
            "cira_exact_vector_overlap_excluded_by_source_role": overlap_roles,
            "flow_count_from_parser": response["flow_count"],
            "flow_count_from_export": exported_rows,
            "source_role_counts_all_flows": roles,
            "evaluated_flow_count_after_overlap_exclusion": len(y_true),
            "prediction_vector_sha256": prediction_digest.hexdigest(),
            "benign_doh_support": 0,
            "test_used_for_model_selection": False,
            "api_inference_seconds": api_seconds,
            "evaluation_elapsed_seconds": elapsed
        },
        "metrics": metrics,
        "privacy": {"per_flow_rows_persisted": False, "ip_addresses_persisted": False,
                    "raw_capture_persisted_by_api": False,
                    "note": "Flow predictions were consumed in memory; only aggregate metrics, hashes and source-role counts are persisted."},
        "limitations": [
            "This is one controlled scenario capture, not a heterogeneous or operational PCAP benchmark.",
            "No Benign DoH flows are present; report per-class support and do not interpret this as complete three-class performance.",
            "Labels are valid only for this source-documented file-transfer scenario and port contract.",
            "The capture bytes are withheld from FINAL pending confirmation of dataset-specific redistribution terms; reacquire the pinned source file to rerun."
        ]
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and args.replace:
        output_path.unlink()
    temporary = str(output_path) + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, str(output_path))
    print(json.dumps({"result": str(output_path), "metrics": metrics, "source_role_counts": roles,
                      "excluded_exact_cira_input_overlap_rows": overlap_rows,
                      "prediction_vector_sha256": prediction_digest.hexdigest()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
