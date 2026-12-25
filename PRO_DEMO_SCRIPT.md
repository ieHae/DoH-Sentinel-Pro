# Pro demo script

1. Run `START_PRO.ps1`; confirm the local URL is `http://127.0.0.1:8766`.
2. Overview: show actual session totals from local SQLite; if empty, explain that product traffic is not fabricated.
3. Pro AI & Unknown: upload a labeled CIRA-schema CSV; show the 3x3 confusion matrix when labels cover all three classes, Unknown abstentions, feature drift, confidence, explainability caveat and downloadable results.
4. Dataset registry: show SHA-256/provenance and explicitly point out the two HKD datasets are registered but not integrated.
5. PCAP replay: upload a lawful capture. Show transport statistics and the separate DoHMeter-compatible 28-feature output used for experimental model inference, Unknown abstention, confidence, OOD score, and downloadable CSV. State that the one scenario-inferred Korving cohort is not independently ground-truthed and is not broad PCAP validation; port 443 alone does not prove DoH.
6. Threat investigations: select a saved session. Show host/time clusters, related predictions, evidence, confidence, status and notes. Explain that these triage aids do not confirm compromise; notes are local and deleted with the session.
7. Model health: show candidate status, drift warnings and that no accuracy trend is inferred without labels.
8. Compare/models/research: keep the original five checkpoints and earlier shared-cascade results separate from the Pro direct model.
9. Stop with `STOP_PRO.ps1`; start again and confirm the aggregate drift history persists; no raw row or IP data is stored.

Do not claim external generalization, exact reproduction, production readiness, or live capture.
