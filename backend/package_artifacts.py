"""Package validated Phase 5 Layer-1 and Phase 6 selected Layer-2 inference artifacts."""
from __future__ import annotations
import os
import json, shutil, sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DT027_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data" / "Total_CSVs")))
MODELS = ["fcn", "lstm", "bilstm", "gru", "deeprnn"]
_L1_STATE = None

sys.path.insert(0, str(ROOT))
from audit_dataset import STAT28
from preprocess import read_layer


def package_l1(name: str) -> dict:
    global _L1_STATE
    seed = 1
    if _L1_STATE is None:
        meta, numeric, features = read_layer(DATA, 1, "table28")
        idx = np.arange(len(meta))
        y = meta["_y"].to_numpy()
        tr, _ = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
        x = numeric.iloc[tr].copy()
        modes = x.mode(dropna=True).iloc[0].fillna(0.)
        x = x.fillna(modes)
        q1, q3 = x.quantile(.25), x.quantile(.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        x = x.clip(lower=lo, upper=hi, axis="columns")
        yt = y[tr]
        rng = np.random.default_rng(seed)
        audit_path = ROOT / "output" / "phase5" / "layer1_tf241" / name / "seed_1" / "preprocessing.json"
        target = json.loads(audit_path.read_text(encoding="utf-8")).get("train_target_per_class_requested")
        n = min(np.sum(yt == 0), np.sum(yt == 1))
        if target is not None:
            n = min(n, int(target))
        pick = np.concatenate([rng.choice(np.flatnonzero(yt == c), n, replace=False) for c in (0, 1)])
        rng.shuffle(pick)
        scaler = MinMaxScaler(feature_range=(0, 1), clip=True).fit(x.iloc[pick])
        _L1_STATE = (features, modes, lo, hi, scaler)
    features, modes, lo, hi, scaler = _L1_STATE
    folder = OUT / "models" / "layer1" / name
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "output" / "phase5" / "layer1_tf241" / name / "seed_1" / "final.keras"
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy2(source, folder / "model.keras")
    state = {
        "layer": 1, "model": name, "seed": seed, "protocol": "phase5_tf241_layer1_natural_holdout",
        "features": features, "fill_values": {k: float(v) for k, v in modes.items()},
        "clip_lower": {k: float(v) for k, v in lo.items()}, "clip_upper": {k: float(v) for k, v in hi.items()},
        "scaler_min": scaler.data_min_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "scaler_data_range": scaler.data_range_.astype(float).tolist(), "scaler_clip": True,
        "training_manifest": str(ROOT / "output" / "phase5" / "layer1_tf241" / name / "seed_1" / "preprocessing.json"),
        "checkpoint_source": str(source), "class_order": ["DoH", "Non-DoH"],
        "decision_rule": "argmax; class 0 opens the DoH gate"
    }
    (folder / "preprocessing.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    metrics = json.loads((source.parent / "metrics.json").read_text(encoding="utf-8"))
    return {"model": name, "layer1_checkpoint": "models/layer1/%s/model.keras" % name,
            "layer1_feature_count": len(features),
            "layer1_parameters": metrics.get("published_2023_architecture_parameter_count"),
            "layer1_protocol": metrics.get("protocol"), "layer1_seed": 1,
            "layer1_metrics": {k: metrics.get(k) for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "test_rows")}}


def package_l2(name: str) -> dict:
    src = ROOT / "output" / "active_reconstruction" / "selected" / name
    folder = OUT / "models" / "layer2" / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "best_validation_model.h5", folder / "model.h5")
    shutil.copy2(src / "scaler.joblib", folder / "scaler.joblib")
    state = json.loads((src / "preprocessing.json").read_text(encoding="utf-8"))
    state.update({"layer": 2, "model": name, "class_order": ["Benign", "Malicious"],
                  "clip_behavior": "IQR clipping was applied before scaler fit; MinMaxScaler clip=True bounds inference values",
                  "checkpoint_source": str(src / "best_validation_model.h5")})
    (folder / "preprocessing.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    try:
        import tensorflow as tf
        layer2_params = int(tf.keras.models.load_model(str(folder / "model.h5"), compile=False).count_params())
    except Exception:
        layer2_params = None
    try:
        import csv
        rows = list(csv.DictReader((ROOT / "output" / "active_reconstruction" / "tables" / "locked_test_results.csv").open(encoding="utf-8-sig")))
        result = next(r for r in rows if r.get("model") == name)
        l2 = {"protocol": result.get("protocol"), "selected_trial_id": result.get("selected_trial_id"),
              "test_rows": int(result.get("test_rows") or 0), "accuracy": float(result.get("test_accuracy") or 0),
              "precision_macro": float(result.get("test_precision_macro") or 0),
              "recall_macro": float(result.get("test_recall_macro") or 0),
              "f1_macro": float(result.get("test_f1_macro") or 0),
              "f1_weighted": None}
    except Exception:
        l2 = {"protocol": "active_reconstruction_selected"}
    return {"layer2_checkpoint": "models/layer2/%s/model.h5" % name,
            "layer2_feature_count": len(state["features"]), "layer2_parameters": layer2_params, "layer2_protocol": "active_reconstruction_selected_layer2",
            "layer2_class_order": ["Benign", "Malicious"], "layer2_reference_metrics": l2}


def build_demo() -> None:
    demo = OUT / "data" / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    sources = [
        ("Non-DoH", DATA / "l1-nondoh.csv", 180),
        ("DoH Benign", DATA / "l2-benign.csv", 180),
        ("DoH Malicious", DATA / "l2-malicious.csv", 180),
    ]
    parts = []
    manifest = {"source": "CIC DoHBrw 2020 four released CSV files", "sampling": "fixed-seed random row sampling, independent of predictions", "samples": {}}
    for label, path, count in sources:
        frame = pd.read_csv(path, low_memory=False).sample(n=count, random_state=27027).copy()
        frame["GroundTruth"] = label
        manifest["samples"][label] = {"source_file": path.name, "rows": count, "random_state": 27027}
        parts.append(frame)
        frame.to_csv(demo / (label.lower().replace(" ", "_") + ".csv"), index=False)
    mixed = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=27028).reset_index(drop=True)
    mixed.to_csv(demo / "demo_mixed.csv", index=False)
    (demo / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    bad = mixed.drop(columns=["PacketLengthMean"])
    bad.to_csv(demo / "demo_invalid_missing_feature.csv", index=False)
    unlabeled = mixed.drop(columns=["GroundTruth", "Label"], errors="ignore")
    unlabeled.to_csv(demo / "demo_unlabeled.csv", index=False)


def main() -> None:
    registry = {"product": "DoH Sentinel", "version": "1.0", "pairing": "Phase 5 TF 2.4.1 Layer 1 seed 1 + Phase 6 validation-selected Layer 2 checkpoint", "models": {}}
    for name in MODELS:
        item = package_l1(name)
        item.update(package_l2(name))
        registry["models"][name] = item
        print("Packaged", name, flush=True)
    (OUT / "models" / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    build_demo()
    subprocess.check_call([sys.executable, str(Path(__file__).with_name("export_architecture.py"))])
    print("Model registry and demo CSVs ready", flush=True)


if __name__ == "__main__":
    main()
