"""Evidence-led audit of candidate Layer-1 to Layer-2 DataFrame alignments.

The script is intentionally count- and identity-focused. It does not train,
select by test score, or mutate labels. Every candidate link is checked against
the raw 34-predictor fingerprints and source row IDs before it can be called
identity-valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = {
    "l1_doh": 269643,
    "l1_nondoh": 897493,
    "l2_benign": 19807,
    "l2_malicious": 249836,
    "paper_fcn_l1_test": 233428,
    "paper_rnn_l1_test": 107858,
    "paper_fcn_l2_test": 10584,
    "paper_lstm_l2_test": 3986,
    "paper_bilstm_l2_test": 3899,
    "paper_gru_l2_test": 3923,
    "paper_deeprnn_l2_test": 3996,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_raw(data_dir: Path):
    names = ["l1-doh.csv", "l1-nondoh.csv", "l2-benign.csv", "l2-malicious.csv"]
    headers = {n: pd.read_csv(data_dir / n, nrows=0).columns.tolist() for n in names}
    cols = [c for c in headers[names[0]] if c != "Label"]
    raw = {}
    for name in names:
        df = pd.read_csv(data_dir / name, usecols=cols, low_memory=False)
        df["_source_file"] = name
        df["_source_row"] = np.arange(len(df), dtype=np.int64)
        df["_row_id"] = name + ":" + df["_source_row"].astype(str)
        raw[name] = df
    return cols, raw


def row_hashes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy(dtype=np.uint64)


def supports(labels: np.ndarray) -> dict[str, int]:
    return {str(int(k)): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--predictions-dir", type=Path, default=Path("output/runs_full/layer1"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/exact_reproduction"))
    ap.add_argument("--models", default="fcn,lstm,bilstm,gru,deeprnn")
    ap.add_argument("--seeds", default="1,2,3,4,5", help="Predeclared existing prediction runs to audit; not used for selecting scores.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.out_dir / "EXECUTION_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "project": "DT027-2023-Reproduction",
        "objective": "Evidence-led exact reproduction; preserve existing Phase 1-6 and FINAL artifacts.",
        "status": "in_progress", "completed_tasks": [], "active_task": None,
        "hypotheses": [], "blocked_by": [], "resume_supported": True,
    }
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    state["runtime"] = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__}
    state["active_task"] = "layer2_dataframe_alignment_identity_audit"
    write_json(state_path, state)

    columns, raw = read_raw(args.data_dir)
    names = ["l1-doh.csv", "l1-nondoh.csv", "l2-benign.csv", "l2-malicious.csv"]
    hashes = {n: row_hashes(raw[n], columns) for n in names}
    # Exact fingerprint mapping is the identity oracle, not an assumption about
    # the authors' implementation. Duplicate fingerprints are reported.
    l2 = pd.concat([raw["l2-benign.csv"], raw["l2-malicious.csv"]], ignore_index=True)
    l2_labels = np.r_[np.zeros(len(raw["l2-benign.csv"]), dtype=np.int8),
                      np.ones(len(raw["l2-malicious.csv"]), dtype=np.int8)]
    h2 = np.r_[hashes["l2-benign.csv"], hashes["l2-malicious.csv"]]
    hash_to_l2 = {}
    duplicate_h2 = set()
    for i, h in enumerate(h2):
        k = int(h)
        if k in hash_to_l2:
            duplicate_h2.add(k)
        else:
            hash_to_l2[k] = i
    doh = raw["l1-doh.csv"]
    h_doh = hashes["l1-doh.csv"]
    duplicate_l1 = len(h_doh) - len(set(map(int, h_doh)))
    exact_l2_pos = np.array([hash_to_l2.get(int(h), -1) for h in h_doh], dtype=np.int64)
    exact_valid = exact_l2_pos >= 0
    exact_identity = int(exact_valid.sum())
    exact_label_counts = supports(l2_labels[exact_l2_pos[exact_valid]]) if exact_identity else {}
    exact_position_equal = int(np.sum(exact_l2_pos[exact_valid] == np.flatnonzero(exact_valid)))

    # Index/position hypotheses. A row position is only a candidate mapping;
    # validity is determined by equality of all 34 raw predictor values.
    positional_n = min(len(doh), len(l2))
    positional_equal = int(np.sum(hashes["l1-doh.csv"][:positional_n] == h2[:positional_n]))
    dup_concat_index_rows = int(len(raw["l2-benign.csv"]) + len(raw["l2-malicious.csv"]))
    index_hypotheses = [
        {"id": "IDX_L1_DOH_SOURCE_ROW_TO_L2_CONCAT_POSITION", "operation": "L1 DoH source row i -> L2 benign-then-malicious concat row i", "candidate_pairs": positional_n, "identity_matches": positional_equal, "identity_mismatches": positional_n-positional_equal, "label_mismatches": None, "status": "invalid_as_exact_alignment" if positional_equal != positional_n else "identity_valid"},
        {"id": "IDX_EXACT_FINGERPRINT_LOOKUP", "operation": "lookup L1 DoH record in L2 by all 34 raw predictors", "candidate_pairs": len(doh), "identity_matches": exact_identity, "identity_mismatches": len(doh)-exact_identity, "ambiguous_duplicate_fingerprints_in_l2": len(duplicate_h2), "duplicate_l1_doh_fingerprints": duplicate_l1, "label_support_of_matched_l2_rows": exact_label_counts, "identity_valid": exact_identity == len(doh) and not duplicate_h2 and duplicate_l1 == 0, "status": "identity_valid_for_matched_rows" if exact_identity else "no_matches"},
    ]

    prediction_audit = []
    detail_frames = []
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for model, seed in [(m, s) for s in seeds for m in models]:
        p = args.predictions_dir / model / ("seed_%d" % seed) / "predictions.csv"
        if not p.exists():
            prediction_audit.append({"model": model, "prediction_file": str(p), "status": "missing"})
            continue
        pred = pd.read_csv(p)
        if not {"row_id", "y_true", "y_pred"}.issubset(pred.columns):
            prediction_audit.append({"model": model, "prediction_file": str(p), "status": "invalid_schema"})
            continue
        is_doh = pred["row_id"].astype(str).str.startswith("l1-doh.csv:").to_numpy()
        src = pred.loc[is_doh, "row_id"].astype(str).str.rsplit(":", n=1).str[-1].astype(np.int64).to_numpy()
        doh_prediction_positions = np.flatnonzero(is_doh).astype(np.int64)
        if (src < 0).any() or (src >= len(doh)).any():
            raise ValueError("prediction source row outside L1 DoH source")
        doh_pred = pred.loc[is_doh, "y_pred"].to_numpy(dtype=np.int8)
        predicted_doh = doh_pred == 0
        linked_pos = exact_l2_pos[src]
        matched = linked_pos >= 0
        # Identity correctness per record comes from exact raw fingerprint; an
        # unmatched test prediction remains explicitly unmatched.
        eligible = predicted_doh & matched
        ids = np.array(["l1-doh.csv:%d" % i for i in src], dtype=object)
        l2ids = np.array([str(l2.iloc[i]["_row_id"]) if i >= 0 else "" for i in linked_pos], dtype=object)
        rowdf = pd.DataFrame({
            "model": model, "seed": seed, "l1_row_id": ids,
            "l1_test_prediction": doh_pred, "predicted_doh": predicted_doh,
            "l2_row_id_exact_fingerprint": l2ids,
            "l2_y_true_exact_fingerprint": np.where(matched, np.where(linked_pos >= 0, l2_labels[np.maximum(linked_pos, 0)], -1), -1),
            "exact_identity_match": matched, "admitted_by_exact_gate": eligible,
        })
        detail_frames.append(rowdf)

        # Compare preservation of the original L1 test index against a new
        # RangeIndex accidentally assigned after prediction/filtering. The
        # prediction rows remain in the actual saved test order.
        pos_ok = src < len(l2)
        pos_fingerprint_ok = np.zeros(len(src), dtype=bool)
        pos_fingerprint_ok[pos_ok] = hashes["l1-doh.csv"][src[pos_ok]] == h2[src[pos_ok]]
        pred_doh_n = int(predicted_doh.sum())
        exact_cohort = int(eligible.sum())
        inherited_index_candidate = int((predicted_doh & pos_ok).sum())
        inherited_index_identity = int((predicted_doh & pos_ok & pos_fingerprint_ok).sum())
        inherited_index_support = supports(l2_labels[src[predicted_doh & pos_ok]]) if inherited_index_candidate else {}
        # Hypothesis: `DataFrame(y_pred)` silently creates RangeIndex and is
        # later joined/concatenated to L2 by that index. `k` is the row's
        # prediction-order position, not the source index. This must not be
        # mistaken for identity-preserving alignment.
        test_order = np.arange(len(src), dtype=np.int64)
        default_ok = test_order < len(l2)
        default_identity = np.zeros(len(src), dtype=bool)
        default_identity[default_ok] = hashes["l1-doh.csv"][src[default_ok]] == h2[test_order[default_ok]]
        default_candidate = int((predicted_doh & default_ok).sum())
        default_identity_n = int((predicted_doh & default_ok & default_identity).sum())
        default_support = supports(l2_labels[test_order[predicted_doh & default_ok]]) if default_candidate else {}
        # Exact pandas-like cases: index-preserving Series/DataFrame versus
        # default RangeIndex after prediction, and filtering with/without
        # reset_index. All are checked against actual source row IDs.
        pred_doh_positions = np.flatnonzero(predicted_doh).astype(np.int64)
        range_before_filter = doh_prediction_positions[predicted_doh]
        range_before_ok = range_before_filter < len(l2)
        range_before_identity = int(np.sum(
            hashes["l1-doh.csv"][src[predicted_doh][range_before_ok]]
            == h2[range_before_filter[range_before_ok]]
        ))
        range_after_reset = np.arange(len(pred_doh_positions), dtype=np.int64)
        reset_ok = range_after_reset < len(l2)
        range_after_reset_identity = int(np.sum(
            hashes["l1-doh.csv"][src[predicted_doh][reset_ok]]
            == h2[range_after_reset[reset_ok]]
        ))
        preserved_index_identity = int(np.sum(
            hashes["l1-doh.csv"][src[predicted_doh]]
            == h2[src[predicted_doh]]
        ))
        # Full Layer-1 prediction vector simulations, including DoH predictions
        # on non-DoH records (which have no Layer-2 counterpart). Reconstruct
        # each prediction's original global input index from its row_id.
        pred_ids = pred["row_id"].astype(str).to_numpy()
        pred_source_files = np.where(np.char.startswith(pred_ids.astype(str), "l1-doh.csv:"), "l1-doh.csv", "l1-nondoh.csv")
        pred_source_rows = np.array([int(x.rsplit(":", 1)[1]) for x in pred_ids], dtype=np.int64)
        pred_global_index = pred_source_rows.copy()
        pred_global_index[pred_source_files == "l1-nondoh.csv"] += len(doh)
        pred_raw_hash = np.empty(len(pred), dtype=np.uint64)
        for file_name in ("l1-doh.csv", "l1-nondoh.csv"):
            mask = pred_source_files == file_name
            pred_raw_hash[mask] = hashes[file_name][pred_source_rows[mask]]
        all_predicted_doh = pred["y_pred"].to_numpy(dtype=np.int8) == 0
        inherited_join_rows = all_predicted_doh & (pred_global_index < len(l2))
        inherited_join_identity = int(np.sum(
            pred_raw_hash[inherited_join_rows] == h2[pred_global_index[inherited_join_rows]]
        ))
        range_join_rows = all_predicted_doh & (np.arange(len(pred)) < len(l2))
        range_join_identity = int(np.sum(
            pred_raw_hash[range_join_rows] == h2[np.arange(len(pred))[range_join_rows]]
        ))
        range_join_support = supports(l2_labels[np.arange(len(pred))[range_join_rows]])
        prediction_audit.append({
            "model": model, "seed": seed, "prediction_file": str(p),
            "prediction_file_sha256": sha256(p), "rows_total": int(len(pred)),
            "l1_doh_test_rows": int(len(src)), "l1_nondoh_test_rows": int((~is_doh).sum()),
            "l1_doh_test_predicted_doh": pred_doh_n,
            "l1_doh_test_exactly_linked_to_l2": int(matched.sum()),
            "predicted_doh_exactly_linked_cohort": exact_cohort,
            "predicted_doh_unmatched_records": pred_doh_n-exact_cohort,
            "exact_gate_layer2_support": supports(l2_labels[linked_pos[eligible]]) if exact_cohort else {},
            "exact_gate_test_size_ceil20pct": int(np.ceil(exact_cohort*.2)),
            "inherited_original_index_candidate_rows": inherited_index_candidate,
            "inherited_original_index_identity_valid_rows": inherited_index_identity,
            "inherited_original_index_identity_mismatches": inherited_index_candidate-inherited_index_identity,
            "inherited_original_index_l2_label_support": inherited_index_support,
            "inherited_original_index_status": "identity_valid" if inherited_index_identity == inherited_index_candidate else "rejected_identity_mismatch",
            "prediction_order_default_rangeindex_candidate_rows": default_candidate,
            "prediction_order_default_rangeindex_identity_valid_rows": default_identity_n,
            "prediction_order_default_rangeindex_identity_mismatches": default_candidate-default_identity_n,
            "prediction_order_default_rangeindex_l2_label_support": default_support,
            "prediction_order_default_rangeindex_status": "identity_valid" if default_identity_n == default_candidate else "rejected_identity_mismatch",
            "pandas_operation_simulations": {
                "full_prediction_vector_alignment": {
                    "reference_notes": "A class-0 prediction on non-DoH has no Layer-2 source identity. Such a row is counted as unmatched under inherited-index inner alignment, never assigned a fabricated Layer-2 label.",
                    "published_2023_fcn_reference_class0_predictions": 52917 if model == "fcn" and seed == 1 else None,
                    "published_2023_fcn_reference_true_doh_class0_rows": 52597 if model == "fcn" and seed == 1 else None,
                    "published_2023_fcn_reference_non_doh_false_positive_class0_rows": 320 if model == "fcn" and seed == 1 else None,
                    "published_reference_exact_identity_candidate_size": 52597 if model == "fcn" and seed == 1 else None,
                    "published_reference_exact_identity_ceil20pct": int(np.ceil(52597*.2)) if model == "fcn" and seed == 1 else None,
                    "published_reference_total_predicted_class0_ceil20pct": int(np.ceil(52917*.2)) if model == "fcn" and seed == 1 else None,
                    "published_fcn_layer2_reference_test_rows": 10584 if model == "fcn" and seed == 1 else None,
                    "published_fcn_test_size_matches_default_count_hypothesis": True if model == "fcn" and seed == 1 else None,
                    "published_fcn_test_size_matches_identity_valid_cohort": False if model == "fcn" and seed == 1 else None,
                    "observed_project_class0_predictions": int(all_predicted_doh.sum()),
                    "observed_inherited_index_layer2_join_rows": int(inherited_join_rows.sum()),
                    "observed_inherited_index_identity_matches": inherited_join_identity,
                    "observed_inherited_index_unmatched_class0_predictions": int(all_predicted_doh.sum()-inherited_join_rows.sum()),
                    "observed_default_rangeindex_layer2_join_rows": int(range_join_rows.sum()),
                    "observed_default_rangeindex_identity_matches": range_join_identity,
                    "observed_default_rangeindex_identity_mismatches": int(range_join_rows.sum()-range_join_identity),
                    "observed_default_rangeindex_assigned_label_support": range_join_support,
                },
                "prediction_dataframe_with_original_test_index_then_join_l2": {
                    "candidate_predicted_doh_rows": pred_doh_n,
                    "identity_valid_rows": preserved_index_identity,
                    "identity_mismatches": pred_doh_n-preserved_index_identity,
                    "decision": "valid for these linked source rows" if preserved_index_identity == pred_doh_n else "reject",
                },
                "default_rangeindex_prediction_dataframe_then_join_l2_before_filter": {
                    "candidate_predicted_doh_rows": int(range_before_ok.sum()),
                    "identity_valid_rows": range_before_identity,
                    "identity_mismatches": int(range_before_ok.sum())-range_before_identity,
                    "decision": "reject" if range_before_identity != int(range_before_ok.sum()) else "identity-valid in tested rows",
                },
                "filter_predicted_doh_then_reset_index_then_join_l2": {
                    "candidate_predicted_doh_rows": int(reset_ok.sum()),
                    "identity_valid_rows": range_after_reset_identity,
                    "identity_mismatches": int(reset_ok.sum())-range_after_reset_identity,
                    "decision": "reject" if range_after_reset_identity != int(reset_ok.sum()) else "identity-valid in tested rows",
                },
                "filter_predicted_doh_without_reset_then_join_l2": {
                    "candidate_predicted_doh_rows": pred_doh_n,
                    "identity_valid_rows": preserved_index_identity,
                    "identity_mismatches": pred_doh_n-preserved_index_identity,
                    "decision": "valid for these linked source rows" if preserved_index_identity == pred_doh_n else "reject",
                },
            },
            "status": "audited",
        })

    all_details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    if len(all_details):
        all_details.to_csv(args.out_dir / "layer2_alignment_row_identity.csv.gz", index=False, compression="gzip")
    counts = {
        "observed_source_rows": {n: len(raw[n]) for n in names},
        "paper_count_comparison": {k: {"paper": v, "observed": None} for k, v in EXPECTED.items()},
        "raw_fingerprint_columns": columns,
        "layer2_concat_order": ["l2-benign.csv", "l2-malicious.csv"],
        "layer2_concat_rows": len(l2),
        "l1_doh_duplicate_fingerprints": duplicate_l1,
        "l2_duplicate_fingerprint_values": len(duplicate_h2),
        "exact_fingerprint_l1_doh_to_l2_matches": exact_identity,
        "exact_fingerprint_matched_l2_label_support": exact_label_counts,
        "exact_fingerprint_identity_mapping_position_equals_source_position": exact_position_equal,
        "same_position_l1_doh_to_l2_fingerprint_matches": positional_equal,
        "same_position_l1_doh_to_l2_fingerprint_mismatches": positional_n-positional_equal,
        "pandas_duplicate_source_index_concat_rows": dup_concat_index_rows,
        "note": "Fingerprint equality establishes raw record identity for these 34 predictors; it does not prove this was the authors' alignment implementation.",
    }
    for key, file_name in zip(["l1_doh", "l1_nondoh", "l2_benign", "l2_malicious"], names):
        counts["paper_count_comparison"][key]["observed"] = len(raw[file_name])

    # Update a bounded, resumable registry. No model fit is scheduled unless a
    # protocol becomes identity-valid and sourced by author evidence.
    reports = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": state["runtime"], "counts": counts,
        "index_hypotheses": index_hypotheses,
        "prediction_hypotheses": prediction_audit,
        "author_protocol_decision": "unresolved; exact identity mapping is auditable, but project predictions are not evidence of the authors' split/index operation",
        "training_triggered": False,
    }
    write_json(args.out_dir / "layer2_alignment_audit.json", reports)
    pd.DataFrame(prediction_audit).to_csv(args.out_dir / "layer2_alignment_hypotheses.csv", index=False)
    state["completed_tasks"] = list(dict.fromkeys(state.get("completed_tasks", []) + ["layer2_dataframe_alignment_identity_audit"]))
    state["active_task"] = None
    state["hypotheses"] = [
        {"id": x["id"], "status": x["status"], "evidence": x} for x in index_hypotheses
    ] + [
        {"id": "PREDICTION_GATE_PER_MODEL", "status": "audited_count_and_identity", "evidence": x}
        for x in prediction_audit if x.get("status") == "audited"
    ]
    state["artifacts"] = [
        "layer2_alignment_audit.json", "layer2_alignment_hypotheses.csv", "layer2_alignment_row_identity.csv.gz"
    ]
    state["exact_reproduction_status"] = "not_verified"
    state["status"] = "in_progress"
    state["next_task"] = "complete source-artifact search and reconcile DataFrame operation candidates with article/thesis/repository evidence"
    write_json(state_path, state)
    print(json.dumps({"counts": counts, "predictions": prediction_audit, "out_dir": str(args.out_dir)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
