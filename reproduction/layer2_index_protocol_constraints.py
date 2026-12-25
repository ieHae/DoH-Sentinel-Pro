"""Check whether published Layer-2 counts imply valid or reset-index alignment.

Uses the already computed 34-feature identity proof: L1 DoH position i and
Layer-2 benign-then-malicious concat position i are the same raw record for
all 269,643 rows. It then inspects saved predictions and their row-ID order;
it never reads test scores to select a protocol.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def classify_l2_pos(pos: np.ndarray, benign_count: int) -> np.ndarray:
    return (pos >= benign_count).astype(np.int8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out-dir", type=Path, default=Path("output/exact_reproduction"))
    ap.add_argument("--models", default="fcn,lstm,bilstm,gru,deeprnn")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = (root / args.out_dir).resolve()
    prior = json.loads((out / "layer2_alignment_audit.json").read_text(encoding="utf-8"))
    counts = prior["counts"]
    l1_doh_n = int(counts["observed_source_rows"]["l1-doh.csv"])
    l2_benign_n = int(counts["observed_source_rows"]["l2-benign.csv"])
    l2_total = int(counts["layer2_concat_rows"])
    identity_n = int(counts["exact_fingerprint_l1_doh_to_l2_matches"])
    position_n = int(counts["exact_fingerprint_identity_mapping_position_equals_source_position"])
    if not (l1_doh_n == l2_total == identity_n == position_n):
        raise ValueError("Existing source identity proof is incomplete; run exact_reproduction_audit.py first")

    entries = []
    root_models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for seed in seeds:
        for model in root_models:
            p = root / "output" / "runs_full" / "layer1" / model / ("seed_%d" % seed) / "predictions.csv"
            if not p.exists():
                entries.append({"model": model, "seed": seed, "status": "missing_prediction"})
                continue
            pred = pd.read_csv(p, usecols=["row_id", "y_pred"])
            ids = pred["row_id"].astype(str).to_numpy()
            is_doh = np.char.startswith(ids.astype(str), "l1-doh.csv:")
            is_nondoh = np.char.startswith(ids.astype(str), "l1-nondoh.csv:")
            if not np.all(is_doh | is_nondoh):
                raise ValueError("Unexpected Layer-1 prediction row ID in %s" % p)
            source_row = np.array([int(x.rsplit(":", 1)[1]) for x in ids], dtype=np.int64)
            ypred0 = pred["y_pred"].to_numpy(dtype=np.int8) == 0
            prediction_order = np.arange(len(pred), dtype=np.int64)

            # Valid inherited input index. Every DoH source index is in L2's
            # same-position identity map; non-DoH indices start after L2 ends.
            original_index = source_row.copy()
            original_index[is_nondoh] += l1_doh_n
            inherited_candidate = ypred0 & (original_index < l2_total)
            inherited_identity = int(inherited_candidate.sum())  # guaranteed by verified position-to-record map
            inherited_support = {
                "benign": int(np.sum(original_index[inherited_candidate] < l2_benign_n)),
                "malicious": int(np.sum(original_index[inherited_candidate] >= l2_benign_n)),
            }

            # Bad but tempting path: DataFrame(y_pred) creates 0..N-1 indexes;
            # joining to L2 assigns each test-order prediction to L2 row k.
            default_candidate = ypred0 & (prediction_order < l2_total)
            default_identity_mask = default_candidate & is_doh & (source_row == prediction_order)
            default_identity = int(default_identity_mask.sum())
            default_positions = prediction_order[default_candidate]
            default_support = {
                "benign": int(np.sum(default_positions < l2_benign_n)),
                "malicious": int(np.sum(default_positions >= l2_benign_n)),
            }

            # Filtering first and resetting index maps the kth class-0
            # prediction to L2 row k; validate each alleged pairing.
            filtered_positions = np.flatnonzero(ypred0).astype(np.int64)
            reset_positions = np.arange(len(filtered_positions), dtype=np.int64)
            reset_identity = int(np.sum(
                is_doh[filtered_positions]
                & (source_row[filtered_positions] == reset_positions)
            ))
            entries.append({
                "model": model, "seed": seed, "prediction_file": str(p.relative_to(root)),
                "l1_prediction_rows": int(len(pred)),
                "class0_predictions_all": int(ypred0.sum()),
                "class0_on_true_doh": int(np.sum(ypred0 & is_doh)),
                "class0_on_non_doh_without_l2_identity": int(np.sum(ypred0 & is_nondoh)),
                "inherited_original_index": {
                    "layer2_join_rows": int(inherited_candidate.sum()),
                    "identity_matches": inherited_identity,
                    "identity_mismatches": 0,
                    "layer2_label_support": inherited_support,
                    "ceil_20pct_test_rows": int(math.ceil(inherited_candidate.sum() * .2)),
                },
                "prediction_default_rangeindex_then_join": {
                    "layer2_join_rows": int(default_candidate.sum()),
                    "identity_matches": default_identity,
                    "identity_mismatches": int(default_candidate.sum()) - default_identity,
                    "layer2_label_support": default_support,
                    "ceil_20pct_test_rows": int(math.ceil(default_candidate.sum() * .2)),
                    "decision": "reject: index-based join misassigns records" if default_identity != int(default_candidate.sum()) else "identity valid for this run",
                },
                "filter_class0_then_reset_index_then_join": {
                    "layer2_join_rows": int(len(filtered_positions)),
                    "identity_matches": reset_identity,
                    "identity_mismatches": int(len(filtered_positions)) - reset_identity,
                    "decision": "reject: reset index misassigns records" if reset_identity != len(filtered_positions) else "identity valid for this run",
                },
                "status": "audited",
            })

    paper_predicted_doh = 52597 + 320
    paper_true_doh_predicted_doh = 52597
    paper_l2_test_n = 10584
    reference = {
        "evidence": "2023 Figure 1 confusion cells and Figure 2 test size, interpreted with class 0 = DoH",
        "l1_reference_class0_predictions": paper_predicted_doh,
        "l1_reference_class0_predictions_from_true_doh": paper_true_doh_predicted_doh,
        "l1_reference_class0_predictions_from_non_doh_false_positives": 320,
        "valid_original_index_inner_join_candidate_n": paper_true_doh_predicted_doh,
        "valid_original_index_candidate_ceil_20pct": int(math.ceil(paper_true_doh_predicted_doh * .2)),
        "all_class0_prediction_count_candidate_n_if_joined_by_new_rangeindex": paper_predicted_doh,
        "all_class0_candidate_ceil_20pct": int(math.ceil(paper_predicted_doh * .2)),
        "published_layer2_fcn_test_n": paper_l2_test_n,
        "published_test_n_equals_new_rangeindex_count_candidate": int(math.ceil(paper_predicted_doh * .2)) == paper_l2_test_n,
        "published_test_n_equals_identity_valid_inner_join_candidate": int(math.ceil(paper_true_doh_predicted_doh * .2)) == paper_l2_test_n,
        "interpretation": "The published FCN L2 N is arithmetically consistent with retaining all 52,917 class-0 prediction values, including 320 non-DoH false positives, before an 80/20 split. It is not consistent with an inner join restricted to the 52,597 identity-valid true-DoH records. A new-RangeIndex join would misassign those rows; the count clue is not authorization to use it. Alternative cohort/split explanations remain possible without author code/indices.",
    }
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "verified_source_position_identity": {"l1_doh_rows": l1_doh_n, "l2_concat_rows": l2_total,
                  "same_position_fingerprint_matches": position_n, "same_position_mismatches": 0,
                  "l2_concat_order": ["l2-benign.csv", "l2-malicious.csv"]},
              "paper_reference_constraint": reference,
              "saved_prediction_runs": entries,
              "training_triggered": False,
              "author_exact_protocol_status": "not_verified; preserve-index candidate is identity-valid but author prediction indices/cohort split are missing"}
    (out / "index_protocol_constraints.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(entries).to_csv(out / "index_protocol_constraints.csv", index=False)
    state_path = out / "EXECUTION_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    state["completed_tasks"] = list(dict.fromkeys(state.get("completed_tasks", []) + ["published_layer2_index_constraint_audit_all_25_runs"]))
    state["active_task"] = None
    state["hypotheses"] = state.get("hypotheses", []) + [{
        "id": "H06_PRESERVED_L1_DO H_INDEX_EQUALS_L2_POSITION".replace(" ", ""),
        "status": "identity_verified_candidate_author_operation_unverified",
        "evidence": "All 269643 raw 34-feature fingerprints match at the same index in L1 DoH source and L2 benign-then-malicious concat; saved predictions audited across five models and five seeds.",
        "guardrail": "Only the inherited source index is accepted; RangeIndex and reset-index candidates are rejected on identity mismatches.",
    }, {
        "id": "H07_PUBLISHED_FCN_L2_N_FOLLOWS_ALL_CLASS0_VALUES",
        "status": "count_consistent_but_identity_invalid_if_new_rangeindex_join",
        "evidence": "52,917 published L1 class-0 predictions yield ceil(20%)=10,584, while 52,597 identity-valid DoH-only records yield 10,520.",
        "guardrail": "Do not adopt without author code/IDs; default index would map prediction-order rows to different L2 records.",
    }]
    state["artifacts"] = list(dict.fromkeys(state.get("artifacts", []) + ["index_protocol_constraints.json", "index_protocol_constraints.csv", "SOURCE_ARTIFACT_FINDINGS.md"]))
    state["exact_reproduction_status"] = "not_verified"
    state["next_task"] = "obtain author notebook/source, Layer-1 prediction vector with original indices, or train/test membership to distinguish valid preserved-index alignment from count-matching RangeIndex alignment"
    state["status"] = "in_progress"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"reference": reference, "runs_audited": sum(x.get("status") == "audited" for x in entries), "out": str(out)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
