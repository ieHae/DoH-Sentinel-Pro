"""Build the generalization, cross-source and model-selection handoff from artifacts."""
from __future__ import print_function
import json
import pathlib

APP = pathlib.Path(__file__).resolve().parents[2]
PRO = APP / "research" / "pro"
OUT = PRO


def read(path):
    return json.loads((APP / path).read_text(encoding="utf-8"))


def pct(x):
    return "%.4f%%" % (100 * float(x))


def main():
    base = read("research/pro/direct3_rf_v1/RESULT.json")
    cand = read("research/pro/direct3_benign_priorweighted_v1/RESULT.json")
    paired = read("research/pro/direct3_priorweighted_paired_comparison_v1/RESULT.json")
    stability = read("research/pro/direct3_priorweighted_seed_stability_v1/RESULT.json")
    stability_verify = read("research/pro/direct3_priorweighted_seed_stability_v1/VERIFICATION.json")
    cira = read("research/pro/cira_grouped_cohort_v1/RESULT.json")
    korving = read("research/pro/external_evaluations/korving_labeled_pcap_v1/RESULT.json")
    korving_pcap = read("research/pro/external_evaluations/korving_real_pcap_v1/PCAP_ANALYSIS_WITH_PORT443_BREAKDOWN.json")
    korving_diag = read("research/pro/external_evaluations/korving_real_pcap_v1/EXTRACTOR_STRUCTURE_DIAGNOSTIC.json")
    ufu = read("research/pro/external_evaluations/ufu_doh_exf_rf_v1/RESULT.json")
    ufu_resources = read("research/pro/external_evaluations/ufu_pcap_feasibility/RESOURCE_AUDIT.json")
    hkd = read("research/pro/EXTERNAL_ACQUISITION.json")
    registry = read("research/pro/model_registry.json")
    extractor = read("research/pro/feature_extraction_validation/RESULT.json")
    live = read("research/pro/live_capture_smoke_v1/RESULT.json")
    async_live_path = APP / "research" / "pro" / "live_capture_async_smoke_v1" / "RESULT.json"
    async_live = json.loads(async_live_path.read_text(encoding="utf-8")) if async_live_path.is_file() else None
    package_verification = read("research/pro/FINAL_PACKAGE_VERIFICATION.json")
    candidate_entry = next(x for x in registry["candidate_models"] if x["model_id"] == cand["run_id"])
    seeds = stability["summary_mean_and_sample_std"]
    baseline_test = base["metrics"]
    candidate_test = cand["metrics"]
    ext_korving = korving["metrics"]
    ufu_m = ufu["metrics"]
    grouped_m = cira["metrics"]

    reports = {}
    reports["GENERALIZATION_REPORT.md"] = """# Generalization report

## What the current evidence supports

The CIRA direct-three-class runs use an identity-grouped holdout from CIRA. The baseline `{baseid}` and prior-weighted candidate `{candid}` use the same locked test identities (`n={n}`). The candidate changes calibration to restore the source validation class prior and applies a validation-selected Benign DoH threshold; its predeclared validation constraint is prevalence-weighted precision ≥ 0.80. The test is reported after selection and was not used to choose the threshold or model.

On that same-source CIRA holdout, baseline → candidate: Accuracy {ba} → {ca}; Macro-F1 {bm} → {cm}; Balanced Accuracy {bb} → {cb}; Benign DoH precision {bp} → {cp}; Benign DoH recall {br} → {cr}; Malicious recall {bmr} → {cmr}. False Non-DoH→Benign decisions changed {bfp} → {cfp}. This is a same-source operating-point improvement, with a small reduction in balanced accuracy, benign recall and malicious recall. It is not evidence of cross-domain generalization.

Five paired seeds `{seed_ids}` reused the fixed CIRA identity test and validation-only selection policy. The generated seed artifact reports mean Accuracy {sa} (sample SD {sas}), Macro-F1 {sm} (SD {sms}), Benign precision {sp} (SD {sps}), Benign recall {sr} (SD {srs}), and Malicious recall {smr} (SD {smrs}). The independent seed verifier status is **{sv}**. Seed variability only measures training/calibration stability on this source and test; it does not substitute for a new environment.

## Domain-shift evidence

- CIRA capture/tool holdout: {cira_n} identity-disjoint flows, Accuracy {cira_acc}, Macro-F1 {cira_macro}, Malicious recall after Unknown {cira_mal}. This remains within the CIRA dataset.
- Korving DNS2TCP PCAP: {k_n} extracted flows, but scenario labels do not establish per-flow truth. The existing scenario-role diagnostic is Accuracy {kacc} and Malicious recall {kmrec}; it is explicitly not a model-quality estimate. The 122/198 observation is not reused as an independent locked test, tuning signal, or candidate comparison here.
- UFU-DoH-EXF: {ufu_n} test rows and Accuracy {ufu_acc}, Macro-F1 {ufu_macro} from a model trained on UFU's own incompatible 28-feature schema. This is not transfer of the CIRA checkpoint and cannot establish CIRA-to-UFU generalization.
- An independent, flow-labeled, cross-dataset DoH test was not available in this run. HKD acquisition failed; the UFU PCAP volume set exceeds free disk before extraction.

## Selection conclusion

The prior-weighted RF remains a manually selectable candidate. The original CIRA RF remains a separate baseline, and `active_model` remains `{active}`. No model is designated as the best generalizing model because no comparable external labeled test has been completed. See `MODEL_SELECTION_REPORT.md`, `CROSS_DATASET_RESULTS.md` and the per-run manifests.
""".format(
        baseid=base["run_id"], candid=cand["run_id"], n=baseline_test["n"],
        ba=pct(baseline_test["accuracy"]), ca=pct(candidate_test["accuracy"]),
        bm=pct(baseline_test["macro_f1"]), cm=pct(candidate_test["macro_f1"]),
        bb=pct(baseline_test["balanced_accuracy"]), cb=pct(candidate_test["balanced_accuracy"]),
        bp=pct(baseline_test["per_class"]["Benign DoH"]["precision"]), cp=pct(candidate_test["per_class"]["Benign DoH"]["precision"]),
        br=pct(baseline_test["per_class"]["Benign DoH"]["recall"]), cr=pct(candidate_test["per_class"]["Benign DoH"]["recall"]),
        bmr=pct(baseline_test["per_class"]["Malicious DoH"]["recall"]), cmr=pct(candidate_test["per_class"]["Malicious DoH"]["recall"]),
        bfp=baseline_test["confusion_matrix_rows_true_cols_pred"][0][1], cfp=candidate_test["confusion_matrix_rows_true_cols_pred"][0][1],
        seed_ids=", ".join(str(x) for x in stability["seeds"]),
        sa=pct(seeds["accuracy"]["mean"]), sas=pct(seeds["accuracy"]["std_seed"]),
        sm=pct(seeds["macro_f1"]["mean"]), sms=pct(seeds["macro_f1"]["std_seed"]),
        sp=pct(seeds["benign_precision"]["mean"]), sps=pct(seeds["benign_precision"]["std_seed"]),
        sr=pct(seeds["benign_recall"]["mean"]), srs=pct(seeds["benign_recall"]["std_seed"]),
        smr=pct(seeds["malicious_recall"]["mean"]), smrs=pct(seeds["malicious_recall"]["std_seed"]),
        sv=stability_verify["status"], cira_n=grouped_m["n"], cira_acc=pct(grouped_m["accuracy"]), cira_macro=pct(grouped_m["macro_f1"]), cira_mal=pct(grouped_m["malicious_operating_metrics"]["malicious_recall_after_unknown_abstention"]),
        k_n=ext_korving["n"], kacc=pct(ext_korving["accuracy_unknown_as_error"]), kmrec=pct(ext_korving["malicious_recall"]), ufu_n=ufu_m["confusion_matrix"][0][0]+ufu_m["confusion_matrix"][0][1]+ufu_m["confusion_matrix"][1][0]+ufu_m["confusion_matrix"][1][1],
        ufu_acc=pct(ufu_m["accuracy"]), ufu_macro=pct(ufu_m["macro_f1"]), active=registry.get("active_model", "not declared"))

    reports["CROSS_DATASET_RESULTS.md"] = """# Cross-dataset and external-source results

| Source / protocol | Data and model relation | Result | What it can support |
|---|---|---|---|
| CIRA identity-grouped direct3 baseline | {bn} test rows; fit and test are same source, identity-disjoint | Accuracy {ba}; Macro-F1 {bm}; Malicious recall {bmr} | In-source baseline only |
| CIRA identity-grouped prior-weighted RF | Exact same {cn} test identities; validation-only calibration/threshold policy | Accuracy {ca}; Macro-F1 {cm}; Malicious recall {cmr}; test is not a tuning input | Fair same-source candidate comparison, not domain generalization |
| CIRA capture/tool holdout | {gn} flows; held capture/tool cohorts | Accuracy {ga}; Macro-F1 {gm} | Within-dataset capture/tool generalization |
| Korving DNS2TCP PCAP | {kn} parsed flows; labels inferred from scenario/port role, not independently verified per flow | Role-derived diagnostic Accuracy {ka}; Malicious recall {kr}; {km} malicious-role candidates, {miss} predicted Non-DoH | Exploratory only, two supported classes, no Benign DoH; not an independent model-quality test |
| UFU-DoH-EXF CSV | {un} rows after source-specific deduplication; UFU schema and UFU-trained RF | Accuracy {ua}; Macro-F1 {um} | UFU source-specific result only; no CIRA model transfer |
| HKD CSV | Source download blocked; zero bytes acquired | No score | No evaluation |
| UFU-DoH-EXF PCAP | {ufupcb} compressed bytes; {free} free bytes at audit; complete 569-volume set not acquired | No score | Resource feasibility only; feature schema and capture-level verification remain required |

External-source metrics are kept separate. A dataset result is not called cross-dataset transfer unless the same frozen model, compatible feature contract, independent labels and locked split are used on that dataset. Korving's role-derived labels and UFU's schema-specific model do not meet that bar for a CIRA transfer claim.
""".format(bn=baseline_test["n"], ba=pct(baseline_test["accuracy"]), bm=pct(baseline_test["macro_f1"]), bmr=pct(baseline_test["per_class"]["Malicious DoH"]["recall"]),
        cn=candidate_test["n"], ca=pct(candidate_test["accuracy"]), cm=pct(candidate_test["macro_f1"]), cmr=pct(candidate_test["per_class"]["Malicious DoH"]["recall"]),
        gn=grouped_m["n"], ga=pct(grouped_m["accuracy"]), gm=pct(grouped_m["macro_f1"]), kn=ext_korving["n"], ka=pct(ext_korving["accuracy_unknown_as_error"]), kr=pct(ext_korving["malicious_recall"]), km=ext_korving["per_class"]["Malicious DoH"]["support"], miss=ext_korving["malicious_missed_rows_including_unknown"],
        un=ufu_m["confusion_matrix"][0][0]+ufu_m["confusion_matrix"][0][1]+ufu_m["confusion_matrix"][1][0]+ufu_m["confusion_matrix"][1][1], ua=pct(ufu_m["accuracy"]), um=pct(ufu_m["macro_f1"]),
        ufupcb=ufu_resources["total_compressed_bytes"], free=ufu_resources["workspace"]["free_bytes_at_check"])

    reports["KORVING_DIAGNOSTIC_REPORT.md"] = """# Korving PCAP diagnostic (exploratory only)

The previously reviewed capture was read through the local extractor for packet/flow structure only. This is not a new independent test and no model was selected or tuned with it.

| Measure | Computed value |
|---|---:|
| Capture SHA-256 | `{sha}` |
| Packets parsed / unsupported | {packets} / {unsupported} |
| Local DoHMeter-style flows | {flows} |
| Port-443 candidates | {candidates} |
| Median / maximum flow duration | {median:.6f} s / {maximum:.6f} s |
| Flows over 90 s / 120 s | {gt90} / {gt120} |
| Malicious-role candidates / baseline predicted Malicious | {role_n} / {pred_mal} |
| Malicious-role candidates predicted Non-DoH | {miss} |
| Verified ground-truth metrics | None; source-role diagnostic accuracy/recall {kacc} / {kmrec} are not quality estimates |

The local output has no flows over 90 seconds, so the discovered long-flow collection timing difference cannot explain this capture's missed candidates. The local parser did not mark any packet unsupported. That still does not prove parity with upstream DoHLyzer on the same bytes, nor rule out other parser/field differences, capture label ambiguity, or domain shift. The upstream flow-key logic attempts both forward and reverse tuple directions and the local implementation uses first-packet initiator direction; these appear compatible for a bidirectional tuple, but an upstream runtime comparison is not present. The prior 122/198 observation remains a scenario-derived diagnostic, not a generalization estimate.

The detailed structural values are in `external_evaluations/korving_real_pcap_v1/EXTRACTOR_STRUCTURE_DIAGNOSTIC.json`. Raw capture bytes remain withheld from FINAL pending data reuse terms.
""".format(sha=korving_diag["source_capture_sha256"], packets=korving_diag["packets_seen"], unsupported=korving_diag["unsupported_packets"], flows=korving_diag["flow_count"], candidates=korving_diag["port_443_candidate_flows"], median=korving_diag["duration_seconds"]["median"], maximum=korving_diag["duration_seconds"]["maximum"], gt90=korving_diag["duration_seconds"]["over_90_seconds"], gt120=korving_diag["duration_seconds"]["over_120_seconds"], role_n=ext_korving["per_class"]["Malicious DoH"]["support"], pred_mal=korving_pcap["analysis"]["port_443_candidate_prediction_counts"]["Malicious DoH"], miss=ext_korving["malicious_missed_rows_including_unknown"], kacc=pct(ext_korving["accuracy_unknown_as_error"]), kmrec=pct(ext_korving["malicious_recall"]))

    reports["MODEL_SELECTION_REPORT.md"] = """# Model selection report

## Registered models

| Candidate | Decision | Validation evidence | Test evidence | Scope |
|---|---|---|---|---|
| `{baseline}` | Baseline; argmax policy | Frozen direct3 validation pipeline | Accuracy {ba}; Macro-F1 {bm}; Malicious recall {bmr} | CIRA identity-grouped test |
| `{candidate}` | Manual trial only; not active | Disjoint calibration/policy-validation identities; prevalence-weighted Benign precision {vp} against predeclared floor {floor}; selected threshold {threshold:.6f} | Accuracy {ca}; Macro-F1 {cm}; Benign precision/recall {bp}/{br}; Malicious recall {mr} | Same locked CIRA test, exact identities |

## Paired seed stability

Across {nseed} paired seeds on the same fixed CIRA test, Accuracy mean ± sample SD is {acc} ± {accsd}; Macro-F1 is {macro} ± {macrosd}; Benign precision is {prec} ± {precsd}; Benign recall is {rec} ± {recsd}; Malicious recall is {mal} ± {malsd}. Verification: **{verify}**.

The candidate improves Benign DoH precision on this source but reduces Benign recall modestly; it also has a small reduction in malicious recall and balanced accuracy versus the baseline. Candidate eligibility therefore remains manual. The registry's active model remains `{active}`. There is no validated cross-domain winner, no live-capture winner, and no automatic promotion rule.

## Operational comparison limitations

No reliable paired latency comparison has been recorded for baseline and candidate through the API on the same device and batch sizes. The candidate is the same broad estimator family with a different calibrated decision policy, so this report does not declare it smaller or faster. The fixed evaluation metrics and checkpoint hashes are stored in the registered per-run artifacts.
""".format(baseline=base["run_id"], candidate=cand["run_id"], ba=pct(baseline_test["accuracy"]), bm=pct(baseline_test["macro_f1"]), bmr=pct(baseline_test["per_class"]["Malicious DoH"]["recall"]),
        vp=pct(cand["policy_validation"]["weighted_precision"]), floor=pct(cand["protocol"]["predeclared_benign_precision_floor"]), threshold=cand["policy_validation"]["selected_threshold"], ca=pct(candidate_test["accuracy"]), cm=pct(candidate_test["macro_f1"]), bp=pct(candidate_test["per_class"]["Benign DoH"]["precision"]), br=pct(candidate_test["per_class"]["Benign DoH"]["recall"]), mr=pct(candidate_test["per_class"]["Malicious DoH"]["recall"]),
        nseed=len(stability["seeds"]), acc=pct(seeds["accuracy"]["mean"]), accsd=pct(seeds["accuracy"]["std_seed"]), macro=pct(seeds["macro_f1"]["mean"]), macrosd=pct(seeds["macro_f1"]["std_seed"]), prec=pct(seeds["benign_precision"]["mean"]), precsd=pct(seeds["benign_precision"]["std_seed"]), rec=pct(seeds["benign_recall"]["mean"]), recsd=pct(seeds["benign_recall"]["std_seed"]), mal=pct(seeds["malicious_recall"]["mean"]), malsd=pct(seeds["malicious_recall"]["std_seed"]), verify=stability_verify["status"], active=registry["active_model"])

    reports["REAL_WORLD_LIMITATIONS.md"] = """# Real-world limitations and acceptance boundaries

## Feature extraction

The formula oracle currently passes {nchecks}/{nchecks} computed feature values with maximum finite absolute error {error:.3g}. The oracle is a transcription of public DoHLyzer definitions, not a byte-for-byte upstream runtime comparison. Local `len(raw)` uses capture frame bytes; link type, VLAN, snaplen, truncation and hardware FCS can affect parity. The 40-second idle rule matches, while the local immediate 90-second split differs from upstream periodic collection: upstream can retain a flow beyond 90 seconds until collection, including its >120-second trigger. A structural scan of the Korving capture found {flows} flows, maximum duration {maxdur:.6f} seconds, and {gt90} over 90 seconds. That boundary difference does not explain the existing 122/198 observation in this capture. This does not rule out other extraction or domain-shift causes.

## Real captures and labels

Korving supplied scenario provenance, but not verified labels for every extracted flow. Port 443 is not a DoH label. The reviewed cohort is not re-used as a new independent test or a score-driven tuning set. No CIRA-to-Korving accuracy/F1 claim is made.

## Data and environment diversity

UFU CSV uses semantically different feature names/definitions. Its high source-specific holdout score comes from a UFU-trained model and must not be interpreted as CIRA transfer. UFU PCAP requires a multi-volume archive larger than the available free disk. HKD downloads were blocked by the current outbound network. No separate, independently labeled cross-source DoH dataset is currently evaluated.

## Runtime and security

Offline PCAP replay is available. Npcap live capture is user-started, non-promiscuous, filtered to TCP/UDP port 443, capped at 300 seconds / 20,000 packets / 16 MiB, and raw capture data is not persisted. The UI polls packet throughput during capture; complete flows and model decisions are calculated after capture completes (not streaming alerts). The existing controlled loopback plumbing run captured {live_packets} packets and parsed {live_flows} flow; its non-Ethernet link type was correctly abstained as Unknown. This used locally generated HTTP traffic, not DoH. Physical-interface behavior and detection quality on live DoH remain unverified. Nonstandard DoH ports are not captured. No TLS payload decryption is attempted. Model alerts are classifier decisions, not confirmed incidents. Unknown is abstention; it is counted as an error when labels exist.

## Product status

The improved RF candidate is registry-verified and manually selectable after API integration, but remains a same-source candidate and is not the active default. Async loopback lifecycle status: {async_status}; loopback is HTTP plumbing only. Browser screenshots and physical-interface live capture are not available as verified evidence in this acceptance package. Production readiness is not claimed.
""".format(nchecks=extractor["compared_feature_values"], error=extractor["max_finite_absolute_error"], flows=korving_diag["flow_count"], maxdur=korving_diag["duration_seconds"]["maximum"], gt90=korving_diag["duration_seconds"]["over_90_seconds"], live_packets=live["packets_captured"], live_flows=live["transport_flows"], async_status=async_live["status"] if async_live else "not-run")

    real_world_validation_path = OUT / "REAL_WORLD_VALIDATION_REPORT.md"
    if real_world_validation_path.is_file():
        reports["REAL_WORLD_VALIDATION_REPORT.md"] = real_world_validation_path.read_text(encoding="utf-8")

    for name, content in reports.items():
        (OUT / name).write_text(content, encoding="utf-8")

    api_smoke = read("research/pro/direct3_api_smoke_v1/API_SMOKE.json")
    bundle_candidates = [
        {"model_id": base["run_id"], "path": "research/pro/direct3_rf_v1/model.joblib"},
        {"model_id": cand["run_id"], "path": candidate_entry["checkpoint"]}
    ]
    for item in bundle_candidates:
        item["checkpoint_bytes"] = (APP / item["path"]).stat().st_size
    smallest = min(bundle_candidates, key=lambda x: x["checkpoint_bytes"])
    smoke_timings = [{"model_id": x["model_id"], "rows": x["rows"],
        "elapsed_seconds": x["elapsed_seconds"],
        "rows_per_second": x["rows"] / x["elapsed_seconds"] if x["elapsed_seconds"] else None}
        for x in api_smoke["checks"]]
    selection = {
        "active_model": registry["active_model"],
        "validation_policy_candidate": {
            "model_id": cand["run_id"],
            "selection_scope": "same-source CIRA validation only",
            "selected_threshold": cand["policy_validation"]["selected_threshold"],
            "weighted_validation_benign_precision": cand["policy_validation"]["weighted_precision"],
            "validation_benign_recall": cand["policy_validation"]["unweighted_benign_recall"],
            "predeclared_precision_floor": cand["protocol"]["predeclared_benign_precision_floor"],
            "objective": "maximize validation Benign DoH recall subject to prevalence-weighted validation precision floor",
            "not_a_cross_model_validation_rank": True
        },
        "best_verified_cross_domain_model": None,
        "cross_domain_selection_reason": "No comparable independent cross-dataset labeled test using a compatible frozen model is available.",
        "smallest_checkpoint_file": smallest,
        "checkpoint_size_scope": "Compressed joblib file size only; not RAM footprint or latency.",
        "api_smoke_timings": smoke_timings,
        "fastest_model": None,
        "fastest_model_reason": "One 540-row demo smoke per direct3 model is not a controlled repeated latency benchmark.",
        "lowest_false_alarm_model": None,
        "lowest_false_alarm_reason": "No common validation FPR comparison artifact is registered for baseline and candidate; test scores are not used to select it.",
        "candidate_activation": candidate_entry["activation_state"]
    }
    (OUT / "MODEL_SELECTION_SUMMARY.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    acceptance = {
        "acceptance_id": "doh-sentinel-generalization-upgrade-v1",
        "status": "partial_with_verified_artifacts",
        "generated_from_artifacts": True,
        "checks": {
            "extractor_formula_oracle": {"status": extractor["status"], "compared_values": extractor["compared_feature_values"], "max_absolute_error": extractor["max_finite_absolute_error"]},
            "candidate_checkpoint_and_validation_policy": {"status": read("research/pro/direct3_benign_priorweighted_v1/VERIFICATION.json")["status"], "model_id": candidate_entry["model_id"], "manual_only": candidate_entry.get("activation_state") == "manual_trial_only_not_active"},
            "five_seed_fixed_test_verification": {"status": stability_verify["status"], "seed_count": len(stability["seeds"]), "test_rows": stability["test_protocol"]["rows"]},
            "api_baseline_improved_parity": {"status": read("research/pro/direct3_api_smoke_v1/API_SMOKE.json")["status"], "models": [x["model_id"] for x in read("research/pro/direct3_api_smoke_v1/API_SMOKE.json")["checks"]]},
            "external_labeled_cross_dataset_test": {"status": "unavailable", "reason": "Local outbound download refused; UFU archive exceeds free disk; CIRA and UFU feature schemas differ; real-world ISP archive cannot be safely staged here. See REAL_WORLD_VALIDATION_REPORT.md."},
            "live_capture_end_to_end": {"status": "pass_async_loopback_plumbing_only" if live["status"] == "pass" and async_live and async_live["status"] == "pass" else "pass_loopback_plumbing_only" if live["status"] == "pass" else "fail", "checks": async_live["checks"] if async_live else live["checks"], "reason": "Loopback HTTP plumbing only; physical interface, benign DoH traffic and live detection quality are not validated."},
            "browser_screenshots": {"status": "unavailable", "reason": "Computer Use host was unavailable; headless Edge exited with Windows access-denied Crashpad/Mojo errors; no screenshot was captured"},
            "branch_final_parity": {"status": package_verification["status"], "file_count_each": package_verification["final_file_count"], "different_sha256_count": len(package_verification["different_sha256"])}
        },
        "model_registry_active_model": registry["active_model"],
        "reports": ["FEATURE_EXTRACTION_VALIDATION.md"] + list(reports.keys()) + ["MODEL_SELECTION_SUMMARY.json"],
        "exact_reproduction": False,
        "production_ready": False
    }
    (OUT / "FINAL_ACCEPTANCE.json").write_text(json.dumps(acceptance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"reports_written": list(reports), "acceptance_status": acceptance["status"], "active_model": registry["active_model"]}, indent=2))


if __name__ == "__main__":
    main()
