import os
from __future__ import print_function
import csv
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("DT027_DATA_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "data" / "Total_CSVs")))
SOURCES = {
    "l1-doh.csv": ("CIRA-CIC-DoHBrw-2020", "DoH", "CIRA-CIC-DoHBrw-2020; official dataset page and paper required for citation"),
    "l1-nondoh.csv": ("CIRA-CIC-DoHBrw-2020", "Non-DoH", "CIRA-CIC-DoHBrw-2020; official dataset page and paper required for citation"),
    "l2-benign.csv": ("CIRA-CIC-DoHBrw-2020", "Benign DoH", "CIRA-CIC-DoHBrw-2020; official dataset page and paper required for citation"),
    "l2-malicious.csv": ("CIRA-CIC-DoHBrw-2020", "Malicious DoH", "CIRA-CIC-DoHBrw-2020; official dataset page and paper required for citation"),
}
NUMERIC = ["Duration", "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate",
 "PacketLengthVariance", "PacketLengthStandardDeviation", "PacketLengthMean", "PacketLengthMedian",
 "PacketLengthMode", "PacketLengthSkewFromMedian", "PacketLengthSkewFromMode", "PacketLengthCoefficientofVariation",
 "PacketTimeVariance", "PacketTimeStandardDeviation", "PacketTimeMean", "PacketTimeMedian", "PacketTimeMode",
 "PacketTimeSkewFromMedian", "PacketTimeSkewFromMode", "PacketTimeCoefficientofVariation",
 "ResponseTimeTimeVariance", "ResponseTimeTimeStandardDeviation", "ResponseTimeTimeMean", "ResponseTimeTimeMedian",
 "ResponseTimeTimeMode", "ResponseTimeTimeSkewFromMedian", "ResponseTimeTimeSkewFromMode", "ResponseTimeTimeCoefficientofVariation"]


def audit(path):
    h = hashlib.sha256(); rows = 0; labels = {}; missing = dict((k, 0) for k in NUMERIC)
    invalid = dict((k, 0) for k in NUMERIC); fingerprint_set = set(); duplicate = 0
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b: break
            h.update(b)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f); columns = reader.fieldnames or []
        if not columns or "Label" not in columns:
            raise ValueError("Missing header/Label: " + path.name)
        missing_features = sorted(set(NUMERIC) - set(columns))
        if missing_features:
            raise ValueError("Missing expected predictors in %s: %s" % (path.name, missing_features))
        for row in reader:
            rows += 1; lab = (row.get("Label") or "").strip(); labels[lab] = labels.get(lab, 0) + 1
            for k in NUMERIC:
                v = row.get(k)
                if v is None or not v.strip(): missing[k] += 1
                else:
                    try:
                        x = float(v)
                        if x != x or x in (float("inf"), float("-inf")): invalid[k] += 1
                    except (TypeError, ValueError): invalid[k] += 1
            identity = json.dumps([row.get(k, "") for k in columns if k != "Label"], ensure_ascii=False, separators=(",", ":"))
            fp = hashlib.sha256(identity.encode("utf-8")).digest()
            if fp in fingerprint_set: duplicate += 1
            else: fingerprint_set.add(fp)
    source, label, citation = SOURCES[path.name]
    return {"dataset_id": path.stem, "source": source, "file_name": path.name,
            "absolute_path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest(),
            "rows": rows, "columns": columns, "feature_schema_sha256": hashlib.sha256("\n".join(columns).encode("utf-8")).hexdigest(),
            "label_counts": labels, "declared_label": label, "missing_by_numeric_feature": missing,
            "invalid_numeric_by_feature": invalid, "exact_duplicate_rows_within_file": duplicate,
            "feature_columns": [x for x in columns if x not in ("Label", "SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp")],
            "provenance": {"citation": citation, "license_note": "Source is the CIRA-CIC-DoHBrw-2020 dataset. Preserve citation and source terms; this project does not redistribute the source CSVs."},
            "evaluation_status": "existing_training_research_data_not_external_test"}


def main():
    started = time.time(); records = []
    for name in SOURCES:
        p = DATA / name
        if not p.is_file():
            records.append({"dataset_id": pathlib.Path(name).stem, "source": "CIRA-CIC-DoHBrw-2020", "status": "unavailable_local_file"})
            continue
        print("Auditing", name, flush=True)
        records.append(audit(p))
    registry = {"registry_version": 1, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
      "project": "DOH_SENTINEL_PRO", "local_datasets": records,
      "additional_sources": [
       {"dataset_id":"DoH-Tunnel-Traffic-HKD", "source":"https://github.com/doh-traffic-dataset/DoH-Tunnel-Traffic-HKD", "status":"not_downloaded", "reason":"No local archive found; technical schema/license must be inspected before integration", "role":"candidate_external_tunneling_evaluation", "citation":"DoH-Tunnel-Traffic-HKD dataset paper and repository"},
       {"dataset_id":"DoH-DGA-Malware-Traffic-HKD", "source":"https://github.com/rikima-mitsuhashi/DoH-DGA-Malware-Traffic-HKD", "status":"not_downloaded", "reason":"No local archive found; technical schema/license must be inspected before integration", "role":"candidate_external_attack_tool_evaluation", "citation":"DoH-DGA-Malware-Traffic-HKD dataset paper and repository"}
      ], "evaluation_levels": {"level1_in_dataset":"supported by original datasets; not an external-generalization claim", "level2_group":"only if trustworthy capture/session/host identifiers exist", "level3_temporal":"only after timestamp parsing and non-overlapping temporal split", "level4_cross_dataset":"blocked until compatible labels/features and an independent source are locally available", "level5_leave_environment_out":"blocked until environment metadata is verified", "level6_leave_attack_tool_out":"blocked until attack-tool metadata and independent data are available", "level7_new_benign":"requires lawful newly captured and labeled data"},
      "notes": ["Rows are not blindly merged; the original phase protocols and model artifacts remain separate.", "Duplicate counts are exact within each local file. Cross-file duplicate checks are not represented by this field.", "The three downloaded external-source claims are registry metadata only and are not evidence of local evaluation."]}
    out = ROOT / "research" / "pro" / "DATASET_REGISTRY.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", out, "in %.1fs" % (time.time() - started))

if __name__ == "__main__": main()
