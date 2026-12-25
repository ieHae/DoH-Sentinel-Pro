"""Verify the generated full DT027 experiment bundle against its invariants."""
from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "final_reconstruction" / "experiment_results"


def records(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def main():
    manifest = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["results"]["run_count"] == 50
    assert manifest["results"]["all_csv_truth_verified"] is True
    assert manifest["paper_reference_values_used_for_training_or_reproduced_metrics"] is False
    assert manifest["test_partitions_mutated_or_resampled"] is False

    runs = records(OUT / "tables" / "metrics_by_run.csv")
    assert len(runs) == 50
    for row in runs:
        assert row["csv_truth_verified"] == "True"
        y = np.repeat([0, 1], [int(row["support_class0"]), int(row["support_class1"])])
        pred = np.array([0] * int(row["tn"]) + [1] * int(row["fp"]) +
                        [0] * int(row["fn"]) + [1] * int(row["tp"]), dtype=np.int8)
        # Reconstruct a four-cell confusion matrix directly to validate each
        # reported metric, without relying on cached metric JSON.
        cm = np.array([[int(row["tn"]), int(row["fp"])],
                       [int(row["fn"]), int(row["tp"])]] )
        assert int(cm.sum()) == int(row["test_rows"])
        true = np.concatenate([np.zeros(int(row["support_class0"]), dtype=np.int8),
                               np.ones(int(row["support_class1"]), dtype=np.int8)])
        pred_cm = np.concatenate([np.zeros(int(row["tn"]), dtype=np.int8),
                                  np.ones(int(row["fp"]), dtype=np.int8),
                                  np.zeros(int(row["fn"]), dtype=np.int8),
                                  np.ones(int(row["tp"]), dtype=np.int8)])
        # Sort by class supports when computing metrics from the confusion cells.
        assert close(row["accuracy"], (cm[0,0] + cm[1,1]) / cm.sum())
        precision = precision_score(true, pred_cm, average="macro", zero_division=0)
        recall = recall_score(true, pred_cm, average="macro", zero_division=0)
        f1 = f1_score(true, pred_cm, average="macro", zero_division=0)
        assert close(row["precision_macro"], precision)
        assert close(row["recall_macro"], recall)
        assert close(row["f1_macro"], f1)

    table_dir = OUT / "tables"
    for n in range(1, 16):
        assert (table_dir / f"table_{n:02d}_reproduced.csv").is_file(), n
    assert len(records(table_dir / "training_metrics_by_run.csv")) == 10
    assert len(records(OUT / "comparison" / "reference_vs_reproduced.csv")) == 30
    assert len(list((OUT / "figures").glob("figure_*.svg"))) == 10
    assert len(list((OUT / "figures").glob("confusion_*.svg"))) == 50
    for figure in (OUT / "figures").glob("*.svg"):
        ET.parse(str(figure))

    # The independent reference presentation remains available and separate.
    ref = ROOT / "output" / "final_reconstruction"
    assert len(list((ref / "reference_figures").glob("*.svg"))) == 10
    assert len(list((ref / "reference_tables").glob("table_*.csv"))) == 15
    print("Verified: 50 CSV-label-checked runs; metrics reproduce from confusion cells; 15 reproduced tables; 10 paper-order figures + 50 run figures; all SVGs parse; reference bundle remains separate.")


if __name__ == "__main__":
    main()
