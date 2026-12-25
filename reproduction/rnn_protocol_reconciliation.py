"""Integrate prior exact RNN cohort tests with published method statements.

This is a read/interpretation step over the existing protocol feasibility
ledger; it does not repeat ID simulations or retrain models.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    out=root/"output"/"exact_reproduction"
    prior_path=root/"output"/"final_audit_branch"/"audit_output"/"protocol_feasibility"/"PROTOCOL_FEASIBILITY_AUDIT.json"
    prior=json.loads(prior_path.read_text(encoding="utf-8"))
    rnn_protocols=[x for x in prior["protocols"] if x["name"].startswith("L1 ") or x["name"].startswith("L2 ") or "natural holdout first" in x["name"]]
    oof=prior.get("partial_oof",{})
    # Exact structure varies slightly across earlier audit file revisions.
    if not oof:
        oof={k:v for k,v in prior.items() if "oof" in k.lower()}
    paper_layer2={
        "lstm":{"published_test_n":3986,"cells_total":3748,"cell_total_delta":-238},
        "bilstm":{"published_test_n":3899,"cells_total":3899,"cell_total_delta":0},
        "gru":{"published_test_n":3923,"cells_total":None,"cell_total_delta":None},
        "deeprnn":{"published_test_n":3996,"cells_total":None,"cell_total_delta":None},
    }
    article_evidence={
        "section_5":"Holdout validation is used; predicted DoH values align with Benign/Malicious records; model runs repeated five times.",
        "conclusion":"The text describes split 80/20 then under-sampling; it says future work could apply k-fold and Time-Series validation.",
        "implication":"Full-coverage OOF/K-fold is not supported as the current published protocol; the paper presents it as future work.",
    }
    decisions=[]
    for p in rnn_protocols:
        name=p["name"]
        if "natural holdout first" in name:
            decision="best_count-feasible L1 RNN view so far; natural 80/20 holdout then balanced RNN evaluation view matches 107858 and is independent of balanced training IDs, but RNN test undersampling is inferred, not published."
            status="plausible_unverified"
        elif name.startswith("L1 whole-population"):
            decision="count-feasible, but balance-before-holdout conflicts with the article's split-before-resampling wording; do not adopt as exact."
            status="not_adopted_method_order_conflict"
        elif name.startswith("L2 balance whole"):
            decision="3962 test is near the four RNN totals, but the protocol balance-before-holdout is not stated and model-specific N differ; count clue alone is insufficient."
            status="not_adopted_count_only_candidate"
        else:
            decision=p.get("evidence_class","requires review")
            status="existing_candidate"
        decisions.append({"name":name,"status":status,"evidence":p,"decision":decision})

    result={"created_utc":datetime.now(timezone.utc).isoformat(),"source_ledger":str(prior_path.relative_to(root)),
        "protocols_reused_without_rerunning":decisions,"published_layer2_rnn_counts":paper_layer2,
        "partial_oof_existing_results":oof,"article_method_constraints":article_evidence,
        "decision":"Do not start full-coverage OOF or new RNN training. Existing partial OOF pools (BiLSTM 23784 balanced / 2379 at 10%; GRU 19088 / 1909) are too small, and the 2023 conclusion frames CV/Time-Series validation as future work. No source currently justifies extrapolating those partial runs or changing the frozen Phase-6 protocol.",
        "author_indices_available":False,"training_triggered":False}
    (out/"rnn_protocol_reconciliation.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    state_path=out/"EXECUTION_STATE.json"
    state=json.loads(state_path.read_text(encoding="utf-8"))
    state["updated_utc"]=datetime.now(timezone.utc).isoformat()
    state["artifacts"]=list(dict.fromkeys(state.get("artifacts",[])+["rnn_protocol_reconciliation.json"]))
    state["completed_tasks"]=list(dict.fromkeys(state.get("completed_tasks",[])+["existing_rnn_protocol_hypotheses_reconciled_with_paper_method_text"]))
    state["active_task"]=None
    for t in state.get("task_registry",[]):
        if t["id"]=="CONSTRAINT_ANALYSIS": t["status"]="complete"
        elif t["id"]=="SOURCE_DISCOVERY": t["status"]="reviewed_with_access_limits"
        elif t["id"]=="ARCHITECTURE_RECOVERY": t["status"]="mostly_reconciled_deeprnn_plus4_unresolved"
        elif t["id"]=="PROTOCOL_RECOVERY": t["status"]="partial_author_indices_missing"
        elif t["id"]=="ARTIFACT_RECOVERY": t["status"]="no_author_artifact_found_request_prepared"
        elif t["id"]=="HYPOTHESIS_VALIDATION": t["status"]="valid_index_gate_and_invalid_rangeindex_tested"
        elif t["id"]=="METRIC_VERIFICATION": t["status"]="published_cells_and_metric_candidates_reconciled"
    state["exact_reproduction_status"]="not_verified"
    state["status"]="in_progress"
    state["next_task"]="finish runner/state acceptance checks; remain ready to incorporate author reply/artifact without repeating completed CSV or protocol audits"
    state_path.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"rnn_protocols_reused":len(decisions),"oof_not_run":True,"out":str(out/"rnn_protocol_reconciliation.json")},indent=2))


if __name__=="__main__": main()
