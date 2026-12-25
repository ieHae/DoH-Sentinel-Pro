"""Article-inspired split-first tabular preprocessing with auditable choices."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from audit_dataset import DROP6, STAT28

FILES = {
    1: (("l1-doh.csv", 0), ("l1-nondoh.csv", 1)),
    2: (("l2-benign.csv", 0), ("l2-malicious.csv", 1)),
}


def read_layer(data_dir: Path, layer: int, feature_set: str = "table28"):
    frames = []
    for filename, label in FILES[layer]:
        df = pd.read_csv(data_dir / filename, low_memory=False)
        df["_source_file"] = filename
        df["_source_row"] = np.arange(len(df), dtype=np.int64)
        df["_row_id"] = [f"{filename}:{i}" for i in range(len(df))]
        df["_y"] = label
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    features = list(STAT28)
    if feature_set == "prose26":
        # The article names PacketTimeTimeStandardDeviation, absent from the
        # source CSV. This explicit branch treats it as a typo for PacketTimeStandardDeviation.
        features = [x for x in features if x not in {"PacketTimeMode", "PacketTimeStandardDeviation"}]
    elif feature_set == "prose26_response_std":
        # Alternate interpretation of the malformed `PacketTimeTime...` name:
        # the author may have intended the ResponseTime... standard deviation.
        features = [x for x in features if x not in {"PacketTimeMode", "ResponseTimeTimeStandardDeviation"}]
    elif feature_set != "table28":
        raise ValueError(f"Unknown feature set {feature_set}")
    numeric = data[features].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    return data[["_row_id", "_y", "_source_file", "_source_row"]].copy(), numeric, features


@dataclass
class Prepared:
    ids: pd.Series
    x: np.ndarray
    y: np.ndarray
    audit: dict


def prepare_split(meta: pd.DataFrame, numeric: pd.DataFrame, features: list[str], seed: int,
                  balance: str = "undersample", test_size: float = 0.20,
                  test_balance: str = "none",
                  train_target_per_class: int | None = None) -> tuple[Prepared, Prepared, dict]:
    all_ix = np.arange(len(meta))
    tr_ix, te_ix = train_test_split(all_ix, test_size=test_size, random_state=seed,
                                    stratify=meta["_y"].to_numpy())
    split_train_rows = int(len(tr_ix))
    split_test_rows = int(len(te_ix))
    row_hashes = pd.util.hash_pandas_object(numeric, index=False).to_numpy(dtype=np.uint64)
    train_hashes = set(map(int, row_hashes[tr_ix]))
    test_hashes = set(map(int, row_hashes[te_ix]))
    split_vector_overlap = len(train_hashes & test_hashes)
    xtr, xte = numeric.iloc[tr_ix].copy(), numeric.iloc[te_ix].copy()
    ytr, yte = meta["_y"].to_numpy()[tr_ix], meta["_y"].to_numpy()[te_ix]
    if test_balance == "undersample":
        test_rng = np.random.default_rng(seed + 500_000)
        count = min(np.sum(yte == 0), np.sum(yte == 1))
        test_pick = np.concatenate([test_rng.choice(np.flatnonzero(yte == c), count, replace=False) for c in (0, 1)])
        test_rng.shuffle(test_pick)
        xte, yte, te_ix = xte.iloc[test_pick], yte[test_pick], te_ix[test_pick]
    elif test_balance != "none":
        raise ValueError(test_balance)
    # Mode imputation, clipping and min-max scaling are fit on training data only.
    # This prevents leakage; the publication does not say whether it did this.
    modes = xtr.mode(dropna=True).iloc[0].fillna(0.0)
    xtr = xtr.fillna(modes)
    xte = xte.fillna(modes)
    q1, q3 = xtr.quantile(.25), xtr.quantile(.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    xtr = xtr.clip(lower=lo, upper=hi, axis="columns")
    xte = xte.clip(lower=lo, upper=hi, axis="columns")
    pre_balance_counts = {str(k): int(v) for k, v in pd.Series(ytr).value_counts().sort_index().items()}
    rng = np.random.default_rng(seed)
    if balance == "undersample":
        target = min(pre_balance_counts.values())
        if train_target_per_class is not None:
            target = min(target, int(train_target_per_class))
        pick = np.concatenate([rng.choice(np.flatnonzero(ytr == c), target, replace=False) for c in (0, 1)])
        rng.shuffle(pick)
        xtr, ytr, tr_ix = xtr.iloc[pick], ytr[pick], tr_ix[pick]
    elif balance != "none":
        raise ValueError(balance)
    scaler = MinMaxScaler(feature_range=(0, 1), clip=True)
    xtr_arr = scaler.fit_transform(xtr).astype(np.float32)
    xte_arr = scaler.transform(xte).astype(np.float32)
    audit = {
        "seed": seed, "test_size": test_size, "balance": balance, "test_balance": test_balance,
        "feature_count": len(features), "features": features,
        "all_rows": len(meta), "train_rows_original_split": split_train_rows,
        "test_rows_original_split": split_test_rows,
        "train_rows_before_balance": split_train_rows,
        "test_rows": len(te_ix), "test_rows_after_test_protocol": len(te_ix),
        "train_rows_after_balance": len(ytr),
        "train_target_per_class_requested": train_target_per_class,
        "train_class_counts_before_balance": pre_balance_counts,
        "train_class_counts_after_balance": {str(k): int(v) for k, v in pd.Series(ytr).value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in pd.Series(yte).value_counts().sort_index().items()},
        "unique_statistical_vectors_present_in_both_train_test": split_vector_overlap,
        "imputed_cells_train": int(numeric.iloc[tr_ix].isna().sum().sum()),
        "imputation_method": "column mode; fit using training split",
        "outlier_method": "IQR 1.5 cap; quartiles fit using training split",
        "scaler": "MinMaxScaler [0,1], fit using training split",
    }
    tr_meta = Prepared(meta.iloc[tr_ix]["_row_id"].reset_index(drop=True), xtr_arr,
                       ytr.astype(np.int8), audit)
    te_meta = Prepared(meta.iloc[te_ix]["_row_id"].reset_index(drop=True), xte_arr,
                       yte.astype(np.int8), audit)
    return tr_meta, te_meta, audit


def save_preprocess_audit(path: Path, audit: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
