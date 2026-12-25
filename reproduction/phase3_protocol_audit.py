"""Audit alignment/index hypotheses for the DT027 Layer-2 reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("output/runs_full"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/phase3/audits"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = args.data_dir
    files = {n: pd.read_csv(root / n, low_memory=False) for n in
             ("l1-doh.csv", "l1-nondoh.csv", "l2-benign.csv", "l2-malicious.csv")}
    raw_cols = [c for c in files["l1-doh.csv"].columns if c != "Label"]
    l1d = files["l1-doh.csv"][raw_cols]
    l1n = files["l1-nondoh.csv"][raw_cols]
    l2 = pd.concat([files["l2-benign.csv"], files["l2-malicious.csv"]], ignore_index=True)
    l2x = l2[raw_cols]
    h_l1d = pd.util.hash_pandas_object(l1d, index=False).to_numpy(np.uint64)
    h_l1n = pd.util.hash_pandas_object(l1n, index=False).to_numpy(np.uint64)
    h_l2 = pd.util.hash_pandas_object(l2x, index=False).to_numpy(np.uint64)
    if len(set(map(int, h_l1d))) != len(h_l1d) or len(set(map(int, h_l2))) != len(h_l2):
        raise ValueError("A unique exact-row key is required for this audit")
    exact_map = {int(h): i for i, h in enumerate(h_l2)}
    overlap_pos = int(np.sum(h_l1d == h_l2))
    if overlap_pos != len(h_l1d) or len(h_l1d) != len(h_l2):
        raise ValueError("The published DoH/L2 source order is no longer an exact positional match")
    l2_labels = np.where(l2["Label"].eq("Benign"), 0,
                         np.where(l2["Label"].eq("Malicious"), 1, -1)).astype(np.int8)
    if np.any(l2_labels < 0):
        raise ValueError("Unexpected Layer-2 label value")

    summary = {
        "raw_rows": {k: len(v) for k, v in files.items()},
        "predictor_count": len(raw_cols),
        "l1_doh_vs_l2_exact_hash_match_rows": overlap_pos,
        "l1_doh_vs_l2_same_position_rows": int(np.sum(h_l1d == h_l2)),
        "all_l1_doh_rows_unique": len(set(map(int, h_l1d))) == len(h_l1d),
        "all_l2_rows_unique": len(set(map(int, h_l2))) == len(h_l2),
        "class_counts_l2": {"benign": int(np.sum(l2_labels == 0)),
                             "malicious": int(np.sum(l2_labels == 1))},
        "index_interpretations": {
            "preserve_l1_global_concat_index": "L1 DoH precedes Non-DoH; L1 DoH row i maps to L2 concatenated row i. Preserving original index makes exact DoH alignment possible; non-DoH false positives have no match.",
            "reset_filtered_prediction_index_then_join": "Compacting selected predictions to 0..n-1 and joining on index assigns L2 labels from the start of the L2 concatenation. This is not record alignment; it reassigns labels to different feature rows.",
            "concat_two_l2_frames_without_ignore_index": "Default concat retains duplicate indices 0..min(n_benign,n_malicious)-1. Index merge can become many-to-many and may duplicate records or attach conflicting labels.",
        },
        "paper_figure1_count_arithmetic": {
            "reported_predicted_doh": 52597 + 320,
            "valid_exact_l2_matches_if_320_are_non_doh_false_positives": 52597,
            "ceil_20pct_all_predictions": int(np.ceil(.2 * (52597 + 320))),
            "ceil_20pct_valid_matches_only": int(np.ceil(.2 * 52597)),
            "figure2_reported_test_rows": 10584,
            "interpretation": "10,584 is the 20% ceiling of all predicted DoH, but exact valid L2 matches exclude the 320 non-DoH false positives. This arithmetic alone cannot prove the paper assigned invalid labels; exact sample IDs/code are unavailable.",
        },
        "models_run": [],
    }
    rows = []
    model_names = ("fcn", "lstm", "bilstm", "gru", "deeprnn")
    for model in model_names:
        pred_path = args.runs_dir / "layer1" / model / "seed_1" / "predictions.csv"
        if not pred_path.exists():
            continue
        p = pd.read_csv(pred_path)
        selected = p[p["y_pred"] == 0].copy()
        doh = selected[selected.row_id.str.startswith("l1-doh.csv:")].copy()
        non = selected[selected.row_id.str.startswith("l1-nondoh.csv:")].copy()
        doh_ix = doh.row_id.str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy()
        non_ix = non.row_id.str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy()
        doh_hash = h_l1d[doh_ix]
        non_hash = h_l1n[non_ix]
        exact_l2 = np.array([exact_map.get(int(h), -1) for h in doh_hash], dtype=np.int64)
        valid = exact_l2 >= 0
        # Demonstrate the failure mode from compacting selected prediction rows,
        # then attaching labels positionally to the first n L2 rows.
        compact_n = min(len(selected), len(l2))
        selected_global = np.where(selected.row_id.str.startswith("l1-doh.csv:"),
                                   selected.row_id.str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy(),
                                   len(l1d) + selected.row_id.str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy())
        compact_hashes = np.concatenate([h_l1d, h_l1n])[selected_global[:compact_n]]
        positional_hash_matches = int(np.sum(compact_hashes == h_l2[:compact_n]))
        # What an index merge does if the original index is preserved: only
        # true DoH source rows overlap Layer-2's 0..N-1 index range.
        source_global_doh = doh_ix
        index_join_rows = int(np.sum((source_global_doh >= 0) & (source_global_doh < len(l2))) +
                              np.sum((len(l1d) + non_ix >= 0) & (len(l1d) + non_ix < len(l2))))
        # If L2 benign/malicious dataframes are concatenated without ignore_index,
        # each index in the overlap has two candidate labels.
        l2_duplicate_index_candidates = int(np.sum((source_global_doh < min(len(files['l2-benign.csv']), len(files['l2-malicious.csv'])))))
        row = {
            "model": model, "seed": 1,
            "selected_layer1_test_predictions_doh": len(selected),
            "selected_actual_doh_rows_with_l2_match": len(doh),
            "selected_non_doh_false_positives_without_l2_label": len(non),
            "exact_hash_join_matches": int(valid.sum()),
            "exact_hash_join_unmatched": int((~valid).sum() + len(non)),
            "preserved_global_index_join_rows": index_join_rows,
            "compact_reset_index_positional_hash_matches": positional_hash_matches,
            "compact_reset_index_positional_hash_mismatches": compact_n - positional_hash_matches,
            "compact_reset_index_assigned_rows_without_valid_exact_identity": compact_n - positional_hash_matches,
            "rows_exposed_to_duplicate_index_candidates_if_l2_concat_keeps_indexes": l2_duplicate_index_candidates,
            "correct_l2_test_ceiling_if_holdout_only_exact_matches": int(np.ceil(.2 * int(valid.sum()))),
        }
        rows.append(row)
    summary["models_run"] = [r["model"] for r in rows]
    (args.output_dir / "layer2_alignment_index_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.output_dir / "index_join_scenarios_seed1.csv", index=False)
    reported_n = {"LSTM": 3986, "biLSTM": 3899, "GRU": 3923, "deepRNN": 3996}
    rnn_rows = []
    for model, ntest in reported_n.items():
        implied_before = ntest / .2
        implied_per_class = implied_before / 2
        rnn_rows.append({
            "model": model, "paper_test_rows": ntest,
            "paper_test_class0_rows_if_stated": 1950 if model == "biLSTM" else None,
            "paper_test_class1_rows_if_stated": 1949 if model == "biLSTM" else None,
            "implied_total_before_20pct_holdout": implied_before,
            "implied_rows_per_class_before_holdout_if_balanced": implied_per_class,
            "implied_balanced_per_class_div_3269": implied_per_class / 3269,
            "three_times_paper_3269_per_class": 3 * 3269,
            "test_total_if_3269_per_class_is_resampled_before_80_20": int(np.ceil(.2 * 2 * 3269)),
            "test_total_if_raw_L2_fully_balanced_to_19807_per_class_before_80_20": int(np.ceil(.2 * 2 * 19807)),
            "assessment": "Near-4k balanced RNN test counts imply about 9.7k-10.0k rows/class before 20% holdout; 3269/class alone would yield only 1308 test rows if applied before split. Three times 3269 (9807/class) is numerically close, but the article does not disclose the intervening sampling/split step; no test rows are trimmed to force a match.",
        })
    pd.DataFrame(rnn_rows).to_csv(args.output_dir / "rnn_test_protocol_scenarios.csv", index=False)
    print(f"Saved order/index audit for {len(rows)} baseline L1 models to {args.output_dir}")


if __name__ == "__main__":
    main()
