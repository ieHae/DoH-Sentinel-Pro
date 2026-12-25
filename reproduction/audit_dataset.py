"""Reproducible, read-only inventory of the four CIC DoH CSVs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ["l1-doh.csv", "l1-nondoh.csv", "l2-benign.csv", "l2-malicious.csv"]
DROP6 = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp", "Duration"]
STAT28 = [
    "FlowBytesSent", "FlowSentRate", "FlowBytesReceived", "FlowReceivedRate",
    "PacketLengthVariance", "PacketLengthStandardDeviation", "PacketLengthMean",
    "PacketLengthMedian", "PacketLengthMode", "PacketLengthSkewFromMedian",
    "PacketLengthSkewFromMode", "PacketLengthCoefficientofVariation",
    "PacketTimeVariance", "PacketTimeStandardDeviation", "PacketTimeMean",
    "PacketTimeMedian", "PacketTimeMode", "PacketTimeSkewFromMedian",
    "PacketTimeSkewFromMode", "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeVariance", "ResponseTimeTimeStandardDeviation",
    "ResponseTimeTimeMean", "ResponseTimeTimeMedian", "ResponseTimeTimeMode",
    "ResponseTimeTimeSkewFromMedian", "ResponseTimeTimeSkewFromMode",
    "ResponseTimeTimeCoefficientofVariation",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("output/audit"))
    ap.add_argument("--chunksize", type=int, default=100_000)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    feature_hashes: dict[str, Counter[int]] = {}
    l2_vector_labels: dict[int, Counter[str]] = {}
    for filename in FILES:
        path = args.data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        header = pd.read_csv(path, nrows=0).columns.tolist()
        usecols = [c for c in header if c in DROP6 + STAT28 + ["Label"]]
        counts: Counter[str] = Counter()
        feature_nan: Counter[str] = Counter()
        feature_inf: Counter[str] = Counter()
        row_hashes: Counter[int] = Counter()
        exact_hashes: Counter[int] = Counter()
        dtypes: dict[str, str] = {}
        total = 0
        for chunk in pd.read_csv(path, usecols=usecols, low_memory=False, chunksize=args.chunksize):
            total += len(chunk)
            if not dtypes:
                dtypes = {k: str(v) for k, v in chunk.dtypes.items()}
            counts.update(chunk["Label"].astype(str).value_counts(dropna=False).to_dict())
            feature_nan.update({k: int(v) for k, v in chunk.isna().sum().items() if v})
            numeric_columns = [c for c in chunk.columns if c not in {"SourceIP", "DestinationIP", "TimeStamp", "Label"}]
            all_numeric = chunk[numeric_columns].apply(pd.to_numeric, errors="coerce")
            numeric_values = all_numeric.to_numpy(dtype=np.float64, na_value=np.nan)
            all_inf_counts = (~np.isfinite(numeric_values) & ~np.isnan(numeric_values)).sum(axis=0)
            for col, count in zip(numeric_columns, all_inf_counts):
                if count:
                    feature_inf[col] += int(count)
            numeric = chunk[STAT28].apply(pd.to_numeric, errors="coerce")
            # Row hashes are used for exact duplicate audits and for feature-only cross-file matching.
            full_hash = pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64)
            exact_hashes.update(map(int, full_hash))
            fh = pd.util.hash_pandas_object(numeric, index=False).to_numpy(dtype=np.uint64)
            row_hashes.update(map(int, fh))
            if filename in ("l2-benign.csv", "l2-malicious.csv"):
                for hv, label in zip(fh, chunk["Label"].astype(str)):
                    l2_vector_labels.setdefault(int(hv), Counter())[label] += 1
        feature_hashes[filename] = row_hashes
        records.append({
            "file": filename, "bytes": path.stat().st_size, "sha256": sha256(path),
            "rows": total, "column_count": len(header), "columns_in_file_order": "|".join(header),
            "dtypes": json.dumps(dtypes, ensure_ascii=False, sort_keys=True),
            "label_counts": json.dumps(dict(sorted(counts.items())), ensure_ascii=False),
            "missing_cells_by_feature": json.dumps(dict(sorted(feature_nan.items())), ensure_ascii=False),
            "infinite_cells_by_feature": json.dumps(dict(sorted(feature_inf.items())), ensure_ascii=False),
            "exact_duplicate_rows_after_first": sum(n - 1 for n in exact_hashes.values() if n > 1),
            "duplicate_statistical_vectors_after_first": sum(n - 1 for n in row_hashes.values() if n > 1),
        })
        print(f"{filename}: {total:,} rows, {len(header)} columns; SHA256 {records[-1]['sha256']}")
    pd.DataFrame(records).to_csv(args.output_dir / "csv_inventory.csv", index=False)

    # Multiset intersection on the 28 numeric statistical features. If equal
    # counts, this demonstrates a row correspondence; it does not claim source IDs.
    a, b = feature_hashes["l1-doh.csv"], feature_hashes["l2-benign.csv"] + feature_hashes["l2-malicious.csv"]
    shared = sum((a & b).values())
    relation = {
        "l1_doh_rows": sum(a.values()),
        "l2_benign_plus_malicious_rows": sum(b.values()),
        "matched_statistical_vectors_multiset": shared,
        "l1_doh_unmatched_vectors": sum(a.values()) - shared,
        "l2_rows_unmatched_to_l1_doh": sum(b.values()) - shared,
        "layer2_statistical_vectors_with_mixed_benign_malicious_labels": sum(len(v) > 1 for v in l2_vector_labels.values()),
        "layer2_statistical_vectors_repeated_across_source_rows": sum(n-1 for n in b.values() if n>1),
        "note": "Feature-vector hash matches are candidate row links, not a guaranteed unique flow ID; duplicates can be ambiguous.",
    }
    (args.output_dir / "layer_relation.json").write_text(json.dumps(relation, indent=2), encoding="utf-8")
    print(json.dumps(relation, indent=2))


if __name__ == "__main__":
    main()
