"""Local end-to-end API smoke test; uses a few rows from the registered CIRA CSVs."""
import os
import csv, http.client, io, json, pathlib, sqlite3, struct, urllib.error, urllib.request, uuid
from sklearn.metrics import accuracy_score, f1_score, recall_score

BASE = os.environ.get("DOH_SENTINEL_TEST_URL", "http://127.0.0.1:8766").rstrip("/")
DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "demo"


def get(path, expected=200):
    with urllib.request.urlopen(BASE + path, timeout=30) as response:
        body=response.read(); assert response.status==expected
        return json.loads(body) if "json" in response.headers.get("Content-Type","") else body


def post_file(path, name, raw, extra_headers=None):
    boundary=("----DoHProTest"+uuid.uuid4().hex).encode("ascii")
    body=(b"--"+boundary+b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\""+name.encode("utf-8")+
          b"\"\r\nContent-Type: application/octet-stream\r\n\r\n"+raw+b"\r\n--"+boundary+b"--\r\n")
    headers={"Content-Type":"multipart/form-data; boundary="+boundary.decode("ascii"),"Origin":BASE}
    if extra_headers: headers.update(extra_headers)
    req=urllib.request.Request(BASE+path,data=body,headers=headers,method="POST")
    with urllib.request.urlopen(req,timeout=120) as response: return response.status,response.read()


def pcap_fixture():
    tcp=struct.pack("!HHIIHHHH",51000,443,1,0,(5<<12)|0x18,4096,0,0)+b"test"
    ip=struct.pack("!BBHHHBBH4s4s",0x45,0,20+len(tcp),1,0,64,6,0,b"\xc0\x00\x02\x01",b"\x08\x08\x08\x08")
    packet=b"\x00"*12+struct.pack("!H",0x0800)+ip+tcp
    return (b"\xd4\xc3\xb2\xa1"+struct.pack("<HHIIII",2,4,0,0,65535,1)+
            struct.pack("<IIII",1700000000,0,len(packet),len(packet))+packet)


def main():
    checks=[]
    status=get("/api/status"); assert status["product"]=="DoH Sentinel Pro"; checks.append("status")
    live_inventory=get("/api/live/interfaces")
    assert live_inventory["limits"]["safety_duration_seconds_max"]==3600
    assert live_inventory["limits"]["packets_max"]==1000000
    assert live_inventory["limits"]["observed_bytes_max"]==1024*1024*1024
    assert live_inventory["promiscuous"] is False
    try:
        body=json.dumps({"interface":"not-selected","duration_seconds":1,"consent":False}).encode("utf-8")
        req=urllib.request.Request(BASE+"/api/live/start",data=body,headers={"Content-Type":"application/json","Origin":BASE},method="POST")
        urllib.request.urlopen(req,timeout=5)
        raise AssertionError("Live capture unexpectedly started without per-run consent")
    except urllib.error.HTTPError as exc:
        assert exc.code==400 and "consent" in json.loads(exc.read().decode("utf-8"))["error"].lower()
        checks.append("live_capture_limits_and_per_run_consent")
    try:
        body=json.dumps({"interface":"not-an-authorized-interface","duration_seconds":1,"consent":True}).encode("utf-8")
        req=urllib.request.Request(BASE+"/api/live/start",data=body,headers={"Content-Type":"application/json","Origin":BASE},method="POST")
        urllib.request.urlopen(req,timeout=5)
        raise AssertionError("Unknown live-capture interface unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==400 and "interface" in json.loads(exc.read().decode("utf-8"))["error"].lower()
        checks.append("live_capture_unknown_interface_rejected_before_thread_start")
    external=status["pro_capabilities"]["external_datasets"]
    assert external["status"]=="source_specific_results_available_with_exploratory_pcap"
    assert any(x["dataset_id"]=="UFU-DoH-EXF-CSV" and x["run_id"]=="ufu-doh-exf-rf-v1" and x["verification_status"]=="pass" and x["result_hash_matches"] for x in external["source_specific_evaluations"])
    assert any(x["dataset_id"]=="Korving-F-DoH-Tunnel-Dataset-PCAP" and not x["flow_level_ground_truth_verified"] and x["verification_status"]=="pass" and x["analysis_hash_matches"] for x in external["exploratory_real_pcap_analyses"])
    assert external["unverified_artifacts"]==[]
    assert external["cira_checkpoint_cross_dataset_score_available"] is False
    assert external["cira_checkpoint_external_cohort_evaluation_available"] is True
    cohort=external["source_labeled_pcap_cohort_evaluations"]
    assert any(x["dataset_id"]=="Korving-F-DoH-Tunnel-Dataset-PCAP" and x["run_id"]=="korving-dns2tcp-source-labeled-cohort-v1" and x["verification_status"]=="pass" and x["result_hash_matches"] and "Benign DoH" in x["absent_classes"] for x in cohort)
    assert external["labeled_real_pcap_quality_score_available"] is False
    assert "DoH-DGA-Malware-Traffic-HKD" in external["not_acquired"]
    checks.append("source_aware_external_dataset_capabilities")
    try:
        post_file("/api/pro/direct3","blocked.csv",b"x",{"Origin":"https://attacker.invalid"})
        raise AssertionError("Cross-origin mutation unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==403; checks.append("cross_origin_mutation_rejected")
    try:
        post_file("/api/pro/direct3","blocked.csv",b"x",{"Host":"attacker.invalid:8766","Origin":"http://attacker.invalid:8766"})
        raise AssertionError("DNS-rebinding Host unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==403; checks.append("non_loopback_host_mutation_rejected")
    try:
        req=urllib.request.Request(BASE+"/api/session/not-a-real-session",data=b"{}",headers={"Content-Type":"application/json","Origin":"https://attacker.invalid"},method="DELETE")
        urllib.request.urlopen(req,timeout=5)
        raise AssertionError("Cross-origin DELETE unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==403; checks.append("cross_origin_delete_rejected")
    conn=http.client.HTTPConnection(BASE.split("://", 1)[1], timeout=5)
    conn.putrequest("POST","/api/pro/direct3")
    conn.putheader("Host",BASE.split("://", 1)[1])
    conn.putheader("Origin",BASE)
    conn.putheader("Content-Length",str(101*1024*1024+1))
    conn.endheaders()
    response=conn.getresponse(); oversized=response.read(); conn.close()
    assert response.status==413 and b"request_too_large" in oversized; checks.append("request_size_rejected_before_multipart_parse")
    assert status["pro_capabilities"]["pcap_model_inference"]=="experimental_feature_compatible_not_validated_on_labeled_pcap"; checks.append("pcap_model_scope")
    datasets=get("/api/pro/datasets"); assert len(datasets["local_datasets"])==4 and len(datasets["additional_sources"])>=2; checks.append("dataset_registry")
    model=get("/api/pro/model"); assert model["run_id"]=="pro-direct3-rf-v1"; checks.append("model_metrics")
    decision=model["operational_metrics"]["decision_metrics_unknown_as_error"]
    assert model["operational_metrics_status"]=="verified_source_hashes"
    assert decision["unknown_count"]==model["metrics"]["ood_abstention"]["unknown_rows"]
    assert len(decision["confusion_matrix_rows_true_cols_pred"])==3 and all(len(row)==4 for row in decision["confusion_matrix_rows_true_cols_pred"])
    assert decision["accuracy"]<model["metrics"]["accuracy"] and decision["unknown_as_error"]
    checks.append("locked_test_unknown_as_error_metrics")
    registry=get("/api/pro/registry"); candidate=next(x for x in registry["candidate_models"] if x["model_id"]=="pro-direct3-benign-priorweighted-v1"); assert candidate["status"].startswith("candidate_not_default") and candidate["activation_state"]=="manual_trial_only_not_active" and registry["active_model"]=="legacy-five-model-cascade"; checks.append("model_lifecycle")
    selection=get("/api/pro/selection"); assert selection["validation_policy_candidate"]["model_id"]==candidate["model_id"] and selection["best_verified_cross_domain_model"] is None; checks.append("model_selection_evidence")
    rows=[]
    for filename,label in (("non-doh.csv","NonDoH"),("doh_benign.csv","Benign"),("doh_malicious.csv","Malicious")):
        with (DATA/filename).open("r",encoding="utf-8-sig",newline="") as f:
            rows.extend((row,label) for row in list(csv.DictReader(f))[:2])
    buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=list(rows[0][0])); writer.writeheader()
    for row,label in rows: row["Label"]=label; writer.writerow(row)
    code,raw=post_file("/api/pro/direct3","api-smoke.csv",buf.getvalue().encode("utf-8")); result=json.loads(raw)
    assert code==200 and result["summary"]["rows"]==6 and result["summary"]["scored"]
    assert result["summary"]["drift_history_persisted"] is True
    assert isinstance(result["summary"]["drift_observation_id"],int)
    assert result["summary"]["unknown_label"]=="Unknown / Needs Review" and result["explanations"]
    assert result["summary"]["feature_drift"]["status"]!="reference_unavailable"; checks.append("direct3_inference_unknown_explain_drift")
    export=get(result["summary"]["download_url"]); records=list(csv.DictReader(io.StringIO(export.decode("utf-8-sig"))))
    header=records[0].keys(); assert len(header)==len(set(header)); checks.append("prediction_export")
    label_code={"Non-DoH":0,"Benign DoH":1,"Malicious DoH":2}
    y_true=[label_code[row["ground_truth"]] for row in records]
    y_pred=[label_code.get(row["predicted_class"],3) for row in records]
    cm=[[0,0,0,0] for _ in range(3)]
    for actual,predicted in zip(y_true,y_pred): cm[actual][predicted]+=1
    metrics=result["summary"]["metrics"]
    f1_by_class=[]
    for cls in range(3):
        tp=cm[cls][cls]; fp=sum(cm[other][cls] for other in range(3) if other!=cls); fn=sum(cm[cls])-tp
        f1_by_class.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
    assert result["summary"]["prediction_order"]==["Non-DoH","Benign DoH","Malicious DoH","Unknown / Needs Review"]
    assert result["summary"]["unknown_rows"]==sum(pred==3 for pred in y_pred)
    assert sum(result["summary"]["prediction_counts"].values())+result["summary"]["unknown_rows"]==len(records)
    assert metrics["unknown_as_error"] and metrics["unknown_count"]==sum(pred==3 for pred in y_pred)
    assert metrics["confusion_matrix_rows_true_cols_pred"]==cm
    assert metrics["accuracy"]==accuracy_score(y_true,y_pred)
    assert abs(metrics["macro_f1"]-sum(f1_by_class)/3)<1e-12
    assert metrics["malicious_recall"]==recall_score(y_true,y_pred,labels=[2],average="macro",zero_division=0)
    assert metrics["malicious_f1"]==f1_score(y_true,y_pred,labels=[2],average="macro",zero_division=0)
    checks.append("unknown_abstention_counted_as_error_and_matrix_recomputed")
    code,raw=post_file("/api/pcap/analyze","smoke.pcap",pcap_fixture()); pcap=json.loads(raw)
    assert code==200 and pcap["packets_seen"]==1 and pcap["flow_count"]==1
    assert pcap["classification_status"]=="experimental_feature_compatible_not_validated_on_labeled_pcap"
    assert pcap["pcap_model"]["rows"]==1 and sum(pcap["pcap_model"]["prediction_counts"].values())==1
    assert pcap["pcap_model"]["unknown_rows"] in (0,1); checks.append("pcap_replay_inference_unknown")
    exported=get(pcap["download_url"]); fields=next(csv.reader(io.StringIO(exported.decode("utf-8-sig"))))
    assert len(fields)==len(set(fields)); checks.append("pcap_feature_export")
    doh_export=get(pcap["dohmeter_download_url"]); doh_fields=next(csv.reader(io.StringIO(doh_export.decode("utf-8-sig"))))
    assert len(doh_fields)==len(set(doh_fields)) and "PacketTimeMean" in doh_fields and "prediction" in doh_fields; checks.append("pcap_dohmeter_model_export")
    try:
        post_file("/api/pcap/analyze","invalid.pcap",b"invalid")
        raise AssertionError("Invalid PCAP unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==400 and json.loads(exc.read()).get("error"); checks.append("invalid_capture_rejected")
    try:
        req=urllib.request.Request(BASE+"/api/shutdown",data=b"{}",headers={"Content-Type":"application/json"},method="POST")
        urllib.request.urlopen(req,timeout=5)
        raise AssertionError("Unauthenticated shutdown unexpectedly accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code==403; checks.append("shutdown_requires_local_token")
    monitor=get("/api/pro/drift")
    assert monitor["rows"]>=1 and monitor["monitor"]=="persistent aggregate-only history"
    assert monitor["persistence"].startswith("SQLite local history")
    assert "No source filename" in monitor["privacy"]
    assert "filename" not in monitor["events"][-1] and "source_ip" not in monitor["events"][-1]
    checks.append("persistent_aggregate_drift_monitor_privacy_scoped")
    # This smoke test uploads a six-row fixture, which is not user activity.
    # Remove only the exact aggregate observation returned for this request.
    observation_id=result["summary"]["drift_observation_id"]
    event=next((item for item in monitor["events"] if item["id"]==observation_id),None)
    assert event is not None and event["rows"]==6 and event["run_id"]=="pro-direct3-rf-v1"
    package=pathlib.Path(__file__).resolve().parents[2]
    candidate_databases = [pathlib.Path(os.environ.get("DOH_SENTINEL_DB", str(package / "data" / "history.sqlite3")))]
    deleted=0
    for database in candidate_databases:
        if not database.is_file():
            continue
        with sqlite3.connect(str(database),timeout=10) as cleanup:
            cursor=cleanup.execute(
                'DELETE FROM drift_observations WHERE id=? AND created_at=? AND run_id=? AND "schema"=? '
                'AND rows=? AND unknown_rate=? AND drift_status=? AND high_psi_features=? '
                'AND attention_psi_features=? AND scored=?',
                (event["id"],event["created_at"],event["run_id"],event["schema"],event["rows"],
                 event["unknown_rate"],event["drift_status"],event["high_psi_features"],
                 event["attention_psi_features"],int(event["scored"])))
            deleted+=cursor.rowcount
    assert deleted==1, "Smoke-test observation did not match exactly one local database row"
    checks.append("smoke_generated_drift_observation_cleaned")
    print("API smoke passed:",", ".join(checks))


if __name__=="__main__": main()
