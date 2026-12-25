from __future__ import annotations
import cgi, csv, hashlib, io, json, mimetypes, os, sqlite3, threading, time, uuid
import hmac
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

mimetypes.add_type("text/markdown", ".md")

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score)
import tensorflow as tf
import joblib
from pro.pcap import analyze_bytes as analyze_pcap_bytes, SCHEMA as PCAP_SCHEMA
from pro.dohmeter_pcap import analyze_bytes as analyze_dohmeter_pcap_bytes, SCHEMA as DOHMETER_PCAP_SCHEMA
from pro.security_policy import is_loopback_bind_host, mutation_origin_allowed, request_body_status
from pro.evaluation_metrics import multiclass_metrics_with_abstention
from pro.model_integrity import (resolve_verified_checkpoint,
                                 validate_bundle_compatibility)
from pro.drift_store import append_observation, initialize as initialize_drift_store, recent_observations
from pro.behavior import build_investigations
from pro.live_capture import (interfaces as live_interfaces, capture as capture_live,
                              capture_continuous as capture_live_continuous)

APP = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((APP / "models" / "registry.json").read_text(encoding="utf-8"))
SHARED_ROOT = APP / "research" / "shared_cascade_v1"
SHARED_RESULTS = json.loads((SHARED_ROOT / "RESULTS.json").read_text(encoding="utf-8"))
PRO_ROOT = APP / "research" / "pro"
DIRECT3_DIR = PRO_ROOT / "direct3_rf_v1"
PRO_SHUTDOWN_TOKEN = APP / "backend" / "pro_shutdown.token"
SHARED_FEATURES = SHARED_RESULTS["protocol"]["fingerprint_fields"][6:]
SHARED_PROFILES = {
    "bilstm_shared_baseline": {"variant": "baseline_undersample", "display_name": "BiLSTM Baseline"},
    "bilstm_shared_improved": {"variant": "full_unweighted", "display_name": "BiLSTM Improved - full fit"},
}
DB = Path(os.environ.get("DOH_SENTINEL_DB", str(APP / "data" / "history.sqlite3"))).resolve()
LABEL_ALIASES = {
    "doh": (0, "DoH"), "non-doh": (1, "Non-DoH"), "nondoh": (1, "Non-DoH"),
    "benign": (0, "Benign"), "malicious": (1, "Malicious"),
    "doh benign": (0, "DoH Benign"), "doh malicious": (1, "DoH Malicious")
}
MODELS, MODEL_LOCK = {}, threading.RLock()
PCAP_EXPORTS = {}
PCAP_EXPORT_LOCK = threading.RLock()
PRO_EXPORTS = {}
PRO_EXPORT_LOCK = threading.RLock()
DIRECT3_MODELS = {}
DIRECT3_LOCK = threading.RLock()
LIVE_CAPTURE_JOBS = {}
LIVE_CAPTURE_LOCK = threading.RLock()
LIVE_CAPTURE_ACTIVE = None
MAX_API_REQUEST_BYTES = 101 * 1024 * 1024


def _live_job_update(session_id, **values):
    with LIVE_CAPTURE_LOCK:
        job = LIVE_CAPTURE_JOBS.get(session_id)
        if job is not None:
            job.update(values)


def _create_live_session(session_id, device, model_id, interface_description):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    metrics = {"status": "capturing", "source_kind": "live", "interface": device,
               "interface_description": interface_description, "model_id": model_id,
               "prediction_counts": {"Non-DoH": 0, "Benign DoH": 0,
                                     "Malicious DoH": 0, "Unknown": 0}}
    with connect() as c:
        c.execute("INSERT INTO sessions(id,created_at,filename,model,rows,doh_rows,benign_rows,malicious_rows,alerts,duration_seconds,metrics_json,label_column,source_kind,source_provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (session_id, now, "Giám sát mạng · " + interface_description, model_id,
                   0, 0, 0, 0, 0, 0., json.dumps(metrics, ensure_ascii=False),
                   None, "live", "live_capture"))


def _persist_live_batch(session_id, predictions, elapsed_seconds, capture_stats=None):
    if not predictions:
        return
    with connect() as c:
        session = c.execute("SELECT rows,metrics_json FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not session:
            raise RuntimeError("Không tìm thấy phiên giám sát trong cơ sở dữ liệu.")
        base = int(session["rows"])
        metrics = json.loads(session["metrics_json"] or "{}")
        counts = metrics.setdefault("prediction_counts", {})
        for label in ("Non-DoH", "Benign DoH", "Malicious DoH", "Unknown"):
            counts.setdefault(label, 0)
        non_doh = benign = malicious = unknown = 0
        values = []
        for offset, p in enumerate(predictions):
            label = p["metadata"].get("prediction", "Unknown")
            if label not in counts:
                label = "Unknown"
                p["metadata"]["prediction"] = label
            counts[label] += 1
            non_doh += label == "Non-DoH"
            benign += label == "Benign DoH"
            malicious += label == "Malicious DoH"
            unknown += label == "Unknown"
            values.append((session_id, base + offset, p["l1_label"],
                           float(p["l1_probability"] or 0.), p.get("l2_label"),
                           p.get("l2_probability"), None,
                           json.dumps(_json_clean(p.get("features", {})), allow_nan=False, ensure_ascii=False),
                           json.dumps(_json_clean(p.get("metadata", {})), allow_nan=False, ensure_ascii=False)))
        c.executemany("INSERT INTO predictions(session_id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)", values)
        metrics["status"] = "capturing"
        metrics["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if capture_stats:
            metrics["capture"] = _json_clean(capture_stats)
        c.execute("UPDATE sessions SET rows=rows+?,doh_rows=doh_rows+?,benign_rows=benign_rows+?,malicious_rows=malicious_rows+?,alerts=alerts+?,duration_seconds=?,metrics_json=? WHERE id=?",
                  (len(values), benign + malicious, benign, malicious, malicious,
                   max(0., float(elapsed_seconds)),
                   json.dumps(_json_clean(metrics), allow_nan=False, ensure_ascii=False), session_id))


def _finish_live_session(session_id, state, summary, error=None):
    with connect() as c:
        row = c.execute("SELECT metrics_json FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row:
            metrics = json.loads(row["metrics_json"] or "{}")
            metrics.update({"status": state, "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                            "capture_summary": _json_clean(summary or {})})
            if error:
                metrics["error"] = str(error)
            c.execute("UPDATE sessions SET duration_seconds=?,metrics_json=? WHERE id=?",
                      (float((summary or {}).get("duration_seconds", 0.)),
                       json.dumps(_json_clean(metrics), allow_nan=False, ensure_ascii=False), session_id))


def _process_snapshot():
    try:
        import psutil
        result = {}
        for item in psutil.net_connections(kind="inet"):
            if not item.pid or not item.laddr or not item.raddr:
                continue
            local = (str(item.laddr.ip), int(item.laddr.port))
            remote = (str(item.raddr.ip), int(item.raddr.port))
            try:
                name = psutil.Process(item.pid).name()
            except (psutil.Error, OSError):
                continue
            result[frozenset((local, remote))] = {"name": name, "pid": int(item.pid)}
        return result, "unavailable_or_access_denied"
    except Exception:
        return {}, "unavailable_or_access_denied"


def _classify_live_batch(flows, bundle, device, process_map, process_state):
    labels = ["Non-DoH", "Benign DoH", "Malicious DoH"]
    candidates, matrices = [], []
    for index, flow in enumerate(flows):
        reason = None
        if not flow.get("model_eligible"):
            reason = flow.get("quality_reason") or "incomplete_flow"
        elif flow.get("protocol") != "TCP":
            reason = "udp_quic_model_unverified"
        elif not flow.get("encrypted_dns_candidate"):
            reason = "endpoint_outside_supported_candidate_port"
        elif bundle is None:
            reason = "compatible_live_model_unavailable"
        else:
            feature_names = list(bundle.get("features") or [])
            feature_map = flow.get("features") or {}
            if not feature_names or any(name not in feature_map for name in feature_names):
                reason = "feature_contract_mismatch"
            else:
                values = []
                for name in feature_names:
                    try:
                        value = float(feature_map[name])
                        values.append(value if np.isfinite(value) else np.nan)
                    except (TypeError, ValueError):
                        values.append(np.nan)
                if float(np.mean(~np.isfinite(np.asarray(values, dtype=float)))) > .5:
                    reason = "insufficient_finite_features"
                else:
                    candidates.append(index)
                    matrices.append(values)
        flow["_unknown_reason"] = reason
    if matrices:
        matrix = np.asarray(matrices, dtype=np.float32)
        probs = np.asarray(bundle["model"].predict_proba(matrix), dtype=float)
        raw = probs.argmax(axis=1)
        ood_scores = np.asarray(bundle["ood_detector"].score_samples(
            np.nan_to_num(matrix, nan=0., posinf=0., neginf=0.)), dtype=float)
        is_ood = ood_scores < float(bundle["ood_threshold"])
        explained = local_feature_sensitivities(
            bundle["model"], list(bundle["features"]), matrix, probs, raw,
            np.flatnonzero(raw == 2), max_rows=32, top=5)
        for pos, flow_index in enumerate(candidates):
            flow = flows[flow_index]
            if is_ood[pos]:
                flow["_unknown_reason"] = "feature_vector_outside_training_distribution"
            else:
                flow["_accepted_index"] = int(raw[pos])
                flow["_raw_index"] = int(raw[pos])
                flow["_confidence"] = float(probs[pos].max())
                flow["_malicious_probability"] = float(probs[pos, 2])
                flow["_ood_score"] = float(ood_scores[pos])
                if pos in explained:
                    flow["_explanation"] = explained[pos]
    reasons = {
        "timestamp_missing": "Thiếu thời điểm gói tin cần cho đặc trưng thời gian.",
        "insufficient_bidirectional_packets": "Chưa đủ gói hai chiều để tạo đặc trưng flow đáng tin cậy.",
        "tcp_handshake_not_observed": "Không quan sát được lúc bắt đầu TCP; flow có thể đã chạy trước khi giám sát.",
        "tcp_connection_not_closed": "Chưa quan sát được kết thúc TCP; flow chưa hoàn chỉnh nên không đưa vào mô hình.",
        "udp_quic_model_unverified": "UDP/QUIC chưa được kiểm chứng với mô hình live hiện có.",
        "endpoint_outside_supported_candidate_port": "Cổng ngoài nhóm DoH candidate được kiểm tra; không gán nhãn DoH.",
        "compatible_live_model_unavailable": "Mô hình live tương thích chưa khả dụng.",
        "feature_contract_mismatch": "Danh sách đặc trưng flow không khớp hợp đồng của model.",
        "insufficient_finite_features": "Thiếu quá nhiều đặc trưng số hợp lệ.",
        "feature_vector_outside_training_distribution": "Đặc trưng nằm ngoài phân bố train; model từ chối kết luận.",
        "flow_duration_limit": "Flow vượt thời lượng phân tích; phần chưa hoàn chỉnh được giữ Unknown.",
        "active_flow_limit": "Flow kết thúc sớm do giới hạn bộ nhớ flow đang hoạt động.",
        "session_duration_safety_limit": "Phiên dừng theo giới hạn an toàn; flow còn mở được giữ Unknown.",
        "packet_count_safety_limit": "Đạt giới hạn gói; flow còn mở được giữ Unknown.",
        "observed_bytes_safety_limit": "Đạt giới hạn dữ liệu quan sát; flow còn mở được giữ Unknown.",
        "packet_observation_memory_limit": "Đạt giới hạn bộ đệm đặc trưng; flow không được chấm điểm.",
        "stopped_by_user": "Phiên dừng theo yêu cầu; flow còn mở được giữ Unknown.",
        "capture_device_ended": "Thiết bị capture kết thúc; flow chưa đóng được giữ Unknown.",
        "idle_timeout": "Flow đã idle nhưng chưa đủ bằng chứng hoàn tất TCP để chấm điểm.",
    }
    output = []
    for flow in flows:
        index = flow.get("_accepted_index")
        reason = flow.get("_unknown_reason")
        if index is None:
            prediction = "Unknown"
            explanation = reasons.get(reason, "Chưa đủ căn cứ hoặc chưa tương thích để đưa flow vào mô hình.")
        else:
            prediction = labels[index]
            explanation = {
                0: "Mô hình dự đoán flow không phải DoH.",
                1: "Mô hình dự đoán DoH lành tính; đây chưa phải xác nhận dịch vụ DoH.",
                2: "Mô hình gắn cờ Nghi ngờ độc hại trên DoH candidate; cần chuyên viên xác minh.",
            }[index]
        pair = frozenset(((flow["source_ip"], int(flow["source_port"])),
                          (flow["destination_ip"], int(flow["destination_port"]))))
        process = process_map.get(pair)
        stamp = flow.get("first_timestamp")
        timestamp = datetime.fromtimestamp(float(stamp), timezone.utc).isoformat(timespec="milliseconds") if stamp is not None else None
        metadata = {
            "flow_sequence": flow.get("flow_sequence"),
            "source_kind": "live", "source_label": "Mạng trực tiếp",
            "source_ip": flow.get("source_ip"), "destination_ip": flow.get("destination_ip"),
            "source_port": flow.get("source_port"), "destination_port": flow.get("destination_port"),
            "protocol": flow.get("protocol"), "timestamp_utc": timestamp,
            "duration_seconds": flow.get("duration_seconds"),
            "packets_forward": flow.get("packets_forward"), "packets_reverse": flow.get("packets_reverse"),
            "bytes_sent": flow.get("features", {}).get("FlowBytesSent"),
            "bytes_received": flow.get("features", {}).get("FlowBytesReceived"),
            "connection_complete": bool(flow.get("complete")),
            "completion_reason": flow.get("completion_reason"), "data_quality_reason": reason,
            "encrypted_dns_candidate": bool(flow.get("encrypted_dns_candidate")),
            "capture_interface": device, "prediction": prediction,
            "raw_prediction": labels[flow["_raw_index"]] if "_raw_index" in flow else None,
            "confidence": flow.get("_confidence"),
            "malicious_probability": flow.get("_malicious_probability"),
            "ood_score": flow.get("_ood_score"), "ai_reason": explanation,
            "model_state": "experimental_live_unvalidated",
            "process_name": process.get("name") if process else None,
            "process_id": process.get("pid") if process else None,
            "process_status": "identified_from_local_socket" if process else process_state,
        }
        if "_explanation" in flow:
            metadata["local_explanation"] = flow["_explanation"]
            metadata["explanation_caveat"] = "Độ nhạy của mô hình, không phải quan hệ nhân quả hoặc bằng chứng xác nhận mã độc."
        class_index = labels.index(prediction) if prediction in labels else None
        output.append({
            "l1_label": "Non-DoH" if class_index == 0 else "DoH" if class_index in (1, 2) else "Unknown",
            "l1_probability": float(flow.get("_confidence") or 0.),
            "l2_label": "Malicious" if class_index == 2 else "Benign" if class_index == 1 else None,
            "l2_probability": flow.get("_malicious_probability"),
            "features": flow.get("features", {}), "metadata": metadata,
        })
    return output


def _run_live_capture_job(session_id, device, max_duration, model_id, stop_event):
    global LIVE_CAPTURE_ACTIVE
    started = time.monotonic()
    counts = {"Non-DoH": 0, "Benign DoH": 0, "Malicious DoH": 0, "Unknown": 0}
    recent = []
    interface = next((x for x in live_interfaces() if x["name"] == device), {})
    bundle = None
    model_error = None
    try:
        try:
            bundle = load_direct3(model_id)
        except Exception as exc:
            model_error = str(exc)
        _live_job_update(session_id, state="capturing",
                         started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                         model_id=model_id if bundle else None,
                         model_state="experimental_live_unvalidated" if bundle else "model_unavailable_unknown_only",
                         recent_flows=recent, prediction_counts=counts)

        def progress(metrics):
            payload = dict(metrics)
            payload["bytes_per_second"] = payload.get("capture_rate_bytes_per_second", 0.)
            _live_job_update(session_id, state="capturing", progress=payload,
                             elapsed_seconds=payload["elapsed_seconds"],
                             packets_captured=payload["packets_captured"],
                             captured_frame_bytes=payload["captured_frame_bytes"],
                             capture_rate_packets_per_second=payload["capture_rate_packets_per_second"],
                             capture_rate_bytes_per_second=payload["bytes_per_second"])

        def on_flows(flows):
            process_map, process_state = _process_snapshot()
            predictions = _classify_live_batch(flows, bundle, device, process_map, process_state)
            elapsed = time.monotonic() - started
            with LIVE_CAPTURE_LOCK:
                progress_data = dict(LIVE_CAPTURE_JOBS.get(session_id, {}).get("progress") or {})
            _persist_live_batch(session_id, predictions, elapsed, progress_data)
            for prediction in predictions:
                label = prediction["metadata"]["prediction"]
                counts[label] = counts.get(label, 0) + 1
                recent.append({"row_index": None, **prediction["metadata"],
                               "features": prediction["features"]})
            del recent[:-100]
            _live_job_update(session_id, state="capturing", prediction_counts=dict(counts),
                             completed_flows=sum(counts.values()), recent_flows=recent[:],
                             last_batch_at=datetime.now().astimezone().isoformat(timespec="seconds"))

        capture = capture_live_continuous(
            device, max_duration_seconds=max_duration, consent=True,
            stop_event=stop_event, progress_callback=progress, flow_callback=on_flows)
        capture.update({
            "session_id": session_id, "interface_description": interface.get("description", "Giao diện đã chọn"),
            "prediction_counts": dict(counts), "completed_flows": sum(counts.values()),
            "transport_flows": sum(counts.values()), "capture_bytes_in_memory": capture.get("captured_frame_bytes", 0),
            "malicious_candidate_alerts_for_review": counts["Malicious DoH"],
            "model_id": model_id if bundle else None,
            "model_state": "experimental_live_unvalidated" if bundle else "model_unavailable_unknown_only",
            "model_error": model_error,
            "alerts_url": "/api/alerts?session_id=" + session_id,
            "notice": "Flow được phân tích theo lô sau khi đủ điều kiện. Capture không lưu payload và không giải mã TLS. Mô hình chưa được xác thực trên live traffic có nhãn; nhãn nghi ngờ cần người vận hành xem xét.",
        })
        _finish_live_session(session_id, "completed", capture)
        try:
            total = sum(counts.values())
            append_observation(DB, {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "run_id": model_id if bundle else "live-observation-only",
                "schema": "dohmeter-cira-28-v1", "rows": total,
                "unknown_rate": counts["Unknown"] / float(max(1, total)),
                "drift_status": "not_computed_live_capture", "high_psi_features": 0,
                "attention_psi_features": 0, "scored": bool(bundle and total > counts["Unknown"]),
            }, retain=100)
        except (OSError, sqlite3.Error):
            pass
        _live_job_update(session_id, state="completed", result=capture,
                         completed_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                         prediction_counts=dict(counts), recent_flows=recent[:], error=None)
        with LIVE_CAPTURE_LOCK:
            if LIVE_CAPTURE_ACTIVE == session_id:
                LIVE_CAPTURE_ACTIVE = None
    except Exception as exc:
        summary = {"duration_seconds": time.monotonic() - started,
                   "prediction_counts": counts, "partial_flows_persisted": sum(counts.values()),
                   "stop_reason": "capture_or_persistence_error"}
        try:
            _finish_live_session(session_id, "failed", summary, error=str(exc))
        except Exception:
            pass
        _live_job_update(session_id, state="failed", error=str(exc),
                         completed_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                         prediction_counts=dict(counts), recent_flows=recent[:])
        with LIVE_CAPTURE_LOCK:
            if LIVE_CAPTURE_ACTIVE == session_id:
                LIVE_CAPTURE_ACTIVE = None


def load_direct3(model_id="pro-direct3-rf-v1"):
    with DIRECT3_LOCK:
        if model_id not in DIRECT3_MODELS:
            path, entry = resolve_verified_checkpoint(APP, model_id)
            if model_id != "pro-direct3-rf-v1" and entry.get("inference_enabled") is not True:
                raise ValueError("Registered candidate is not enabled for manual inference")
            # Verify the registered digest before deserializing this pickle-based artifact.
            candidate = joblib.load(str(path))
            validate_bundle_compatibility(candidate, entry)
            if not callable(getattr(candidate.get("model"), "predict_proba", None)):
                raise ValueError("Registered model bundle has no probability predictor")
            if "ood_detector" not in candidate or "ood_threshold" not in candidate:
                raise ValueError("Registered model bundle is missing its OOD abstention contract")
            DIRECT3_MODELS[model_id] = candidate
        return DIRECT3_MODELS[model_id]


def local_feature_sensitivities(model, features, matrix, probabilities, predicted, row_indices, max_rows=100, top=5):
    """Model sensitivity diagnostic using the fitted imputer median; not causal attribution."""
    if row_indices is None or len(row_indices) == 0 or not features:
        return {}
    try:
        calibrated = getattr(model, "calibrated_classifiers_", [None])[0]
        estimator = getattr(calibrated, "base_estimator", model)
        medians = np.asarray(estimator.named_steps["imputer"].statistics_, dtype=float)
        if len(medians) != len(features):
            return {}
        selected = list(row_indices[:max_rows])
        width = len(features)
        variants = np.repeat(np.asarray(matrix, dtype=float)[selected], width, axis=0)
        for row_pos in range(len(selected)):
            start = row_pos * width
            variants[start:start + width, np.arange(width)] = medians
        changed = np.asarray(model.predict_proba(variants), dtype=float)
        result = {}
        for row_pos, source_row in enumerate(selected):
            cls = int(predicted[source_row])
            start = row_pos * width
            effects = []
            for j, feature in enumerate(features):
                observed = float(matrix[source_row, j]) if np.isfinite(matrix[source_row, j]) else None
                effects.append({"feature": feature, "observed_value": observed,
                                "fit_median": float(medians[j]),
                                "probability_change_if_replaced": float(probabilities[source_row, cls] - changed[start + j, cls])})
            result[int(source_row)] = {"method": "single-feature replacement with fit-partition median; correlated features are not controlled",
                                       "top_sensitivities": sorted(effects, key=lambda item: abs(item["probability_change_if_replaced"]), reverse=True)[:top]}
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return {}


def filter_time_window(rows, window):
    days={"24h":1,"7d":7,"30d":30}.get(str(window or "all"))
    if days is None:
        return rows
    cutoff=datetime.now(timezone.utc)-timedelta(days=days)
    filtered=[]
    for row in rows:
        try:
            stamp=datetime.fromisoformat(str(row.get("created_at","")).replace("Z","+00:00"))
            if stamp.tzinfo is None: stamp=stamp.replace(tzinfo=timezone.utc)
            if stamp.astimezone(timezone.utc)>=cutoff: filtered.append(row)
        except (TypeError,ValueError):
            continue
    return filtered


def file_sha256(path):
    digest=hashlib.sha256()
    with open(str(path),"rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def connect():
    c = sqlite3.connect(DB, timeout=20)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
          id TEXT PRIMARY KEY, created_at TEXT NOT NULL, filename TEXT NOT NULL,
          model TEXT NOT NULL, rows INTEGER NOT NULL, doh_rows INTEGER NOT NULL,
          benign_rows INTEGER NOT NULL, malicious_rows INTEGER NOT NULL,
          alerts INTEGER NOT NULL, duration_seconds REAL NOT NULL,
          metrics_json TEXT, label_column TEXT, source_kind TEXT NOT NULL DEFAULT 'unknown_legacy',
          source_provenance TEXT NOT NULL DEFAULT 'legacy_unverified'
        );
        CREATE TABLE IF NOT EXISTS predictions (
          id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
          row_index INTEGER NOT NULL, l1_label TEXT NOT NULL, l1_probability REAL NOT NULL,
          l2_label TEXT, l2_probability REAL, ground_truth TEXT, features_json TEXT NOT NULL,
          metadata_json TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_predictions_session ON predictions(session_id);
        CREATE INDEX IF NOT EXISTS idx_predictions_alert ON predictions(l2_label);
        CREATE TABLE IF NOT EXISTS comparisons (
          id TEXT PRIMARY KEY, created_at TEXT NOT NULL, filename TEXT NOT NULL,
          rows INTEGER NOT NULL, summary_json TEXT NOT NULL, source_kind TEXT NOT NULL DEFAULT 'unknown_legacy'
        );
        CREATE TABLE IF NOT EXISTS comparison_differences (
          comparison_id TEXT NOT NULL, row_index INTEGER NOT NULL, ground_truth TEXT,
          predictions_json TEXT NOT NULL, record_json TEXT NOT NULL,
          PRIMARY KEY(comparison_id,row_index)
        );
        CREATE INDEX IF NOT EXISTS idx_comparison_rows ON comparison_differences(comparison_id,row_index);
        CREATE TABLE IF NOT EXISTS investigation_reviews (
          case_key TEXT PRIMARY KEY, session_id TEXT NOT NULL,
          review_status TEXT NOT NULL CHECK(review_status IN ('open','investigating','closed')),
          notes TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_investigation_reviews_session ON investigation_reviews(session_id);
        """)
        initialize_drift_store(c)
        columns={r[1] for r in c.execute("PRAGMA table_info(predictions)")}
        if "ground_truth" not in columns:
            c.execute("ALTER TABLE predictions ADD COLUMN ground_truth TEXT")
        session_columns={r[1] for r in c.execute("PRAGMA table_info(sessions)")}
        if "source_kind" not in session_columns:
            c.execute("ALTER TABLE sessions ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'unknown_legacy'")
        if "source_provenance" not in session_columns:
            c.execute("ALTER TABLE sessions ADD COLUMN source_provenance TEXT NOT NULL DEFAULT 'legacy_unverified'")
        c.execute("UPDATE sessions SET source_kind='unknown_legacy' WHERE source_kind IN ('demo','csv') AND source_provenance='legacy_unverified'")
        c.execute("UPDATE sessions SET source_provenance=CASE source_kind WHEN 'live' THEN 'legacy_capture_source_recorded' WHEN 'pcap' THEN 'legacy_uploaded_pcap_source_recorded' ELSE source_provenance END WHERE source_provenance='legacy_unverified' AND source_kind IN ('live','pcap')")
        comparison_columns={r[1] for r in c.execute("PRAGMA table_info(comparisons)")}
        if "source_kind" not in comparison_columns:
            c.execute("ALTER TABLE comparisons ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'unknown_legacy'")


def _json_clean(value):
    if isinstance(value, dict): return {str(k):_json_clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_json_clean(v) for v in value]
    if isinstance(value, np.generic): value=value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, (str,int,float,bool)) or value is None: return value
    return str(value)


def _persist_operational_session(session_id, filename, model, source_kind, rows, doh_rows,
                                 benign_rows, malicious_rows, duration_seconds, metrics, predictions):
    now=datetime.now().astimezone().isoformat(timespec="seconds")
    provenance={"live":"live_capture","csv":"user_uploaded_file","pcap":"user_uploaded_pcap","demo":"sha256_verified_bundled_sample"}.get(source_kind,"legacy_unverified")
    with connect() as c:
        c.execute("INSERT INTO sessions(id,created_at,filename,model,rows,doh_rows,benign_rows,malicious_rows,alerts,duration_seconds,metrics_json,label_column,source_kind,source_provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (session_id,now,filename,model,int(rows),int(doh_rows),int(benign_rows),int(malicious_rows),int(malicious_rows),float(duration_seconds),json.dumps(_json_clean(metrics),allow_nan=False,ensure_ascii=False),None,source_kind,provenance))
        c.executemany("INSERT INTO predictions(session_id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)",[
            (session_id,int(p["row_index"]),str(p["l1_label"]),float(p["l1_probability"] or 0.0),p.get("l2_label"),None if p.get("l2_probability") is None else float(p["l2_probability"]),None,json.dumps(_json_clean(p.get("features",{})),allow_nan=False,ensure_ascii=False),json.dumps(_json_clean(p.get("metadata",{})),allow_nan=False,ensure_ascii=False)) for p in predictions])


def load_model(name, layer):
    key = (name, layer)
    with MODEL_LOCK:
        if key not in MODELS:
            if name in SHARED_PROFILES:
                variant = SHARED_PROFILES[name]["variant"]
                path = SHARED_ROOT / variant / f"layer{layer}" / "best_validation.h5"
                model = tf.keras.models.load_model(str(path), compile=False)
            elif layer == 1:
                path = APP / "models" / "layer1" / name / "model.keras"
                model = tf.keras.models.load_model(str(path), compile=False)
            else:
                path = APP / "models" / "layer2" / name / "model.h5"
                model = tf.keras.models.load_model(str(path), compile=False)
                scaler = joblib.load(str(APP / "models" / "layer2" / name / "scaler.joblib"))
                MODELS[(name, 2, "scaler")] = scaler
            MODELS[key] = model
        return MODELS[key]


def transform_l1(frame, state):
    features = state["features"]
    x = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = x.fillna(pd.Series(state["fill_values"]))
    x = x.clip(lower=pd.Series(state["clip_lower"]), upper=pd.Series(state["clip_upper"]), axis="columns")
    a = x.to_numpy(dtype=np.float32)
    a = (a - np.asarray(state["scaler_min"], dtype=np.float32)) * np.asarray(state["scaler_scale"], dtype=np.float32)
    return np.clip(a, 0., 1.).astype(np.float32)


def transform_l2(frame, name, state):
    features = state["features"]
    x = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = x.fillna(pd.Series(state["fill_values"]))
    scaler = MODELS.get((name, 2, "scaler"))
    if scaler is None:
        load_model(name, 2)
        scaler = MODELS[(name, 2, "scaler")]
    # The selected pipeline fitted MinMaxScaler on IQR-clipped training data.
    # Its stored extrema and clip=True bound incoming values without fitting on upload data.
    return scaler.transform(x.to_numpy(dtype=np.float64)).astype(np.float32)


def transform_shared(frame, state):
    """Apply the saved shared-cascade imputer, IQR bounds and MinMax state."""
    x = frame[SHARED_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    fill = pd.Series(state["fill"]).reindex(SHARED_FEATURES).fillna(0.)
    q1 = pd.Series(state["q1"]).reindex(SHARED_FEATURES)
    q3 = pd.Series(state["q3"]).reindex(SHARED_FEATURES)
    iqr = q3 - q1
    x = x.fillna(fill).clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr, axis="columns")
    x = x.to_numpy(dtype=np.float32) * np.asarray(state["scaler_scale"], dtype=np.float32) + np.asarray(state["scaler_min"], dtype=np.float32)
    return np.clip(x, 0., 1.).astype(np.float32)


def infer(frame, name):
    if name not in REGISTRY["models"] and name not in SHARED_PROFILES:
        raise ValueError("Unknown model selection")
    if name in SHARED_PROFILES:
        variant = SHARED_PROFILES[name]["variant"]
        root = SHARED_ROOT / variant
        l1_state = json.loads((root / "layer1" / "preprocessing.json").read_text(encoding="utf-8"))
        l2_state = json.loads((root / "layer2" / "preprocessing.json").read_text(encoding="utf-8"))
        l1x = transform_shared(frame, l1_state)
    else:
        l1_state = json.loads((APP / "models" / "layer1" / name / "preprocessing.json").read_text(encoding="utf-8"))
        l2_state = json.loads((APP / "models" / "layer2" / name / "preprocessing.json").read_text(encoding="utf-8"))
        l1x = transform_l1(frame, l1_state)
    l1model = load_model(name, 1)
    l1input = l1x if name == "fcn" else l1x.reshape((-1, 1, l1x.shape[1]))
    started = time.perf_counter()
    p1 = l1model.predict(l1input, batch_size=512, verbose=0)
    stage_time = time.perf_counter() - started
    pred1 = p1.argmax(axis=1)
    doh = np.flatnonzero(pred1 == 0)
    pred2 = np.full(len(frame), -1, dtype=np.int8)
    p2m = np.full(len(frame), np.nan, dtype=np.float32)
    p2_malicious = np.full(len(frame), np.nan, dtype=np.float32)
    if len(doh):
        l2x = transform_shared(frame.iloc[doh], l2_state) if name in SHARED_PROFILES else transform_l2(frame.iloc[doh], name, l2_state)
        l2model = load_model(name, 2)
        l2input = l2x if name == "fcn" else l2x.reshape((-1, 1, l2x.shape[1]))
        started = time.perf_counter()
        p2 = l2model.predict(l2input, batch_size=512, verbose=0)
        stage_time += time.perf_counter() - started
        pred2[doh] = p2.argmax(axis=1)
        p2m[doh] = p2.max(axis=1)
        p2_malicious[doh] = p2[:, 1]
    return pred1, p1.max(axis=1), p1[:, 1], pred2, p2m, p2_malicious, stage_time, doh


def ground_truth(frame):
    for column in ("GroundTruth", "Label", "label", "Class", "class"):
        if column in frame.columns:
            values = frame[column].astype(str).str.strip().str.lower()
            mapped = values.map(lambda v: LABEL_ALIASES.get(v, (None, None)))
            if mapped.map(lambda v: v[0] is not None).all():
                return column, np.array([v[0] for v in mapped]), [v[1] for v in mapped]
    return None, None, None


def tri_class_ground_truth(frame):
    aliases = {"non-doh":0,"nondoh":0,"non doh":0,"benign":1,"doh benign":1,"benign doh":1,
               "malicious":2,"doh malicious":2,"malicious doh":2}
    for column in ("GroundTruth","Label","label","Class","class"):
        if column in frame.columns:
            values=frame[column].astype(str).str.strip().str.lower().str.replace("_"," ",regex=False)
            mapped=values.map(aliases)
            if mapped.notna().all() and set(mapped.unique().tolist())=={0,1,2}:
                return column,mapped.to_numpy(dtype=np.int8)
    return None,None


def feature_drift_report(frame, features):
    reference_path = DIRECT3_DIR / "reference_distribution.json"
    if not reference_path.is_file(): return {"status":"reference_unavailable","note":"Run build_drift_reference.py after model training."}
    reference=json.loads(reference_path.read_text(encoding="utf-8")); rows=[]
    for name in features:
        ref=reference["features"].get(name)
        if not ref: continue
        raw=pd.to_numeric(frame[name],errors="coerce").replace([np.inf,-np.inf],np.nan).to_numpy(dtype=np.float64)
        valid=raw[np.isfinite(raw)]; missing=float(1.-len(valid)/max(1,len(raw)))
        outside=float(((valid<ref["q01"])|(valid>ref["q99"])).mean()) if len(valid) and ref.get("q01") is not None else 0.0
        edges=ref.get("edges",[]); psi=None
        if len(edges)>1 and len(valid):
            edges=np.asarray(edges,dtype=np.float64); clipped=np.clip(valid,edges[0],edges[-1]); hist,_=np.histogram(clipped,bins=edges)
            actual=hist/max(1,hist.sum()); expected=np.asarray(ref["proportions"],dtype=np.float64)
            if len(actual)==len(expected):
                eps=1e-6; psi=float(np.sum((actual-expected)*np.log((actual+eps)/(expected+eps))))
        rows.append({"feature":name,"psi":psi,"missing_rate":missing,"outside_training_q01_q99_rate":outside})
    rows.sort(key=lambda x:(-1 if x["psi"] is None else x["psi"]),reverse=True)
    high=sum(1 for r in rows if r["psi"] is not None and r["psi"]>=.25)
    attention=sum(1 for r in rows if r["psi"] is not None and r["psi"]>=.10)
    return {"status":"high_drift" if high else "attention" if attention else "no_psi_alert",
      "reference_rows":reference["reference_rows"],"features_scored":len(rows),"high_psi_features":high,
      "attention_psi_features":attention,"features":rows[:20],
      "thresholds":reference["drift_thresholds"],"note":"Feature distribution warning only; no ground truth means accuracy degradation is not inferred."}


def metric_pack(y, p, score=None):
    if len(y) == 0:
        return None
    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    result = {"samples": int(len(y)), "accuracy": float(accuracy_score(y, p)),
            "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(y, p, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y, p, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y, p, average="weighted", zero_division=0)),
            "per_class": classification_report(y, p, labels=[0, 1], output_dict=True, zero_division=0),
            "confusion_matrix": cm.tolist(), "fpr": float(fp / (fp + tn)) if fp + tn else None,
            "fnr": float(fn / (fn + tp)) if fn + tp else None}
    result["roc_auc"] = float(roc_auc_score(y, score)) if score is not None and len(np.unique(y))==2 else None
    result["pr_auc"] = float(average_precision_score(y, score)) if score is not None and len(np.unique(y))==2 else None
    return result


def three_class_metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    mal_tp = int(cm[2, 2]); mal_fn = int(cm[2].sum() - mal_tp)
    mal_fp = int(cm[:, 2].sum() - mal_tp); mal_tn = int(cm.sum() - mal_tp - mal_fn - mal_fp)
    return {"samples": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(precision_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "malicious_precision": float(precision_score(y == 2, pred == 2, zero_division=0)),
            "malicious_recall": float(recall_score(y == 2, pred == 2, zero_division=0)),
            "malicious_f1": float(f1_score(y == 2, pred == 2, zero_division=0)),
            "malicious_fpr": float(mal_fp / (mal_fp + mal_tn)) if mal_fp + mal_tn else None,
            "malicious_fnr": float(mal_fn / (mal_fn + mal_tp)) if mal_fn + mal_tp else None,
            "malicious_missed_rows": mal_fn,
            "confusion_matrix_labels": ["Non-DoH", "Benign DoH", "Malicious DoH"],
            "confusion_matrix": cm.tolist()}


def shared_variant_catalog():
    catalog = []
    for name, profile in SHARED_PROFILES.items():
        result = next(x for x in SHARED_RESULTS["variants"] if x["variant"] == profile["variant"])
        root = SHARED_ROOT / profile["variant"]
        catalog.append({"id": name, "display_name": profile["display_name"], "variant": profile["variant"],
                        "run_id": result["run_id"], "test_rows": result["n"], "accuracy": result["accuracy"],
                        "macro_f1": result["macro_f1"], "malicious_f1": result["malicious_f1"],
                        "malicious_recall": result["malicious_recall"], "malicious_fnr": result["malicious_fnr"],
                        "malicious_missed_rows": int(result["confusion_matrix"][2][0] + result["confusion_matrix"][2][1]),
                        "confusion_matrix": result["confusion_matrix"], "confusion_matrix_labels": result["confusion_matrix_labels"],
                        "checkpoint_available": all((root / f"layer{stage}" / "best_validation.h5").is_file() for stage in (1, 2))})
    base = catalog[0]; improved = catalog[1]
    base_missed, improved_missed = base["malicious_missed_rows"], improved["malicious_missed_rows"]
    catalog[1]["missed_reduction_percent_vs_baseline"] = (100. * (base_missed - improved_missed) / base_missed) if base_missed else None
    catalog[1]["delta_accuracy_percentage_points"] = 100. * (improved["accuracy"] - base["accuracy"])
    catalog[1]["delta_macro_f1_percentage_points"] = 100. * (improved["macro_f1"] - base["macro_f1"])
    catalog[1]["delta_malicious_f1_percentage_points"] = 100. * (improved["malicious_f1"] - base["malicious_f1"])
    return catalog


def external_dataset_capabilities():
    """Report artifact-backed external evaluation state from the source registry."""
    registry_path = PRO_ROOT / "DATASET_REGISTRY.json"
    if not registry_path.is_file():
        return {"status": "registry_unavailable", "source_specific_evaluations": [],
                "exploratory_real_pcap_analyses": [], "source_labeled_pcap_cohort_evaluations": [], "not_acquired": [],
                "cira_checkpoint_cross_dataset_score_available": False,
                "cira_checkpoint_external_cohort_evaluation_available": False,
                "labeled_real_pcap_quality_score_available": False}
    try:
        sources = json.loads(registry_path.read_text(encoding="utf-8")).get("additional_sources", [])
    except (OSError, ValueError):
        return {"status": "registry_invalid", "source_specific_evaluations": [],
                "exploratory_real_pcap_analyses": [], "source_labeled_pcap_cohort_evaluations": [], "not_acquired": [],
                "cira_checkpoint_cross_dataset_score_available": False,
                "cira_checkpoint_external_cohort_evaluation_available": False,
                "labeled_real_pcap_quality_score_available": False}

    evaluations = []
    exploratory_pcaps = []
    source_labeled_pcaps = []
    not_acquired = []
    unverified_artifacts = []
    cira_cross_dataset_score = False
    cira_external_cohort_evaluation = False
    labeled_pcap_score = False
    for source in sources:
        evaluation = source.get("evaluation") or {}
        result_rel = evaluation.get("result")
        verification_rel = evaluation.get("verification")
        if result_rel and verification_rel:
            result_path = APP / result_rel
            verification_path = APP / verification_rel
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                verification = json.loads(verification_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result = {}; verification = {}
            result_hash_matches = (result_path.is_file()
                                   and verification.get("result_json_sha256") == file_sha256(result_path))
            if verification.get("status") == "pass" and result_hash_matches:
                evaluations.append({"dataset_id": source.get("dataset_id"),
                                    "run_id": evaluation.get("run_id", result.get("run_id")),
                                    "scope": "source_specific" if evaluation.get("cross_dataset_claim") is False else "registered_evaluation",
                                    "verification_status": "pass", "result_hash_matches": True})
                cira_cross_dataset_score = cira_cross_dataset_score or bool(evaluation.get("cira_checkpoint_cross_dataset_score"))
                labeled_pcap_score = labeled_pcap_score or bool(evaluation.get("labeled_real_pcap_quality_score"))
            elif result_rel or verification_rel:
                unverified_artifacts.append(source.get("dataset_id"))
        pcap = source.get("pcap_analysis") or {}
        pcap_artifact = pcap.get("artifact")
        pcap_path = APP / pcap_artifact if pcap_artifact else None
        pcap_verification_path = pcap_path.parent / "VERIFICATION.json" if pcap_path else None
        try:
            pcap_verification = (json.loads(pcap_verification_path.read_text(encoding="utf-8"))
                                 if pcap_verification_path and pcap_verification_path.is_file() else {})
        except (OSError, ValueError):
            pcap_verification = {}
        pcap_hash_matches = (pcap_path is not None and pcap_path.is_file()
                             and pcap_verification.get("analysis_json_sha256") == file_sha256(pcap_path))
        if pcap_path and pcap_path.is_file() and pcap_verification.get("status") == "pass" and pcap_hash_matches:
            exploratory_pcaps.append({"dataset_id": source.get("dataset_id"),
                                      "run_id": pcap.get("run_id"),
                                      "flow_level_ground_truth_verified": bool(pcap.get("flow_level_ground_truth_verified")),
                                      "accuracy_f1_claimed": bool(pcap.get("accuracy_f1_claimed")),
                                      "verification_status": "pass", "analysis_hash_matches": True})
            labeled_pcap_score = labeled_pcap_score or bool(pcap.get("flow_level_ground_truth_verified") and pcap.get("accuracy_f1_claimed"))
        elif pcap_artifact:
            unverified_artifacts.append(source.get("dataset_id"))
        labeled = source.get("source_labeled_pcap_evaluation") or {}
        labeled_result_rel = labeled.get("result")
        labeled_verification_rel = labeled.get("verification")
        if labeled_result_rel and labeled_verification_rel:
            labeled_result_path = APP / labeled_result_rel
            labeled_verification_path = APP / labeled_verification_rel
            try:
                labeled_result = json.loads(labeled_result_path.read_text(encoding="utf-8"))
                labeled_verification = json.loads(labeled_verification_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                labeled_result = {}; labeled_verification = {}
            labeled_hash_matches = (labeled_result_path.is_file()
                                    and labeled_verification.get("result_json_sha256") == file_sha256(labeled_result_path))
            verified = (labeled_verification.get("status") == "pass" and labeled_hash_matches
                        and labeled_result.get("run_id") == labeled.get("run_id"))
            if verified:
                scope = labeled_result.get("scope", "source_labeled_cohort")
                source_labeled_pcaps.append({"dataset_id": source.get("dataset_id"),
                                             "run_id": labeled.get("run_id"),
                                             "scope": scope,
                                             "verification_status": "pass",
                                             "result_hash_matches": True,
                                             "class_support": labeled_result.get("metrics", {}).get("supported_classes", []),
                                             "absent_classes": labeled_result.get("metrics", {}).get("absent_classes", []),
                                             "malicious_recall": labeled_result.get("metrics", {}).get("malicious_recall")})
                cira_external_cohort_evaluation = cira_external_cohort_evaluation or bool(labeled.get("cira_checkpoint_external_cohort_evaluation"))
            else:
                unverified_artifacts.append(source.get("dataset_id") + ":source_labeled_pcap_evaluation")
        if (not source.get("available_local") and not source.get("available_in_reconstruction_branch")
                and not pcap_artifact):
            not_acquired.append(source.get("dataset_id"))

    status = "source_specific_results_available" if evaluations else "registry_only"
    if exploratory_pcaps:
        status += "_with_exploratory_pcap"
    return {"status": status, "source_count": len(sources),
            "source_specific_evaluations": evaluations,
            "exploratory_real_pcap_analyses": exploratory_pcaps,
            "source_labeled_pcap_cohort_evaluations": source_labeled_pcaps,
            "not_acquired": not_acquired,
            "unverified_artifacts": unverified_artifacts,
            "cira_checkpoint_cross_dataset_score_available": cira_cross_dataset_score,
            "cira_checkpoint_external_cohort_evaluation_available": cira_external_cohort_evaluation,
            "labeled_real_pcap_quality_score_available": labeled_pcap_score,
            "note": "Registry and verified artifacts are reported per source. Source-specific CSV results, exploratory PCAP predictions, and CIRA cross-dataset quality scores are distinct evidence types."}


class Handler(BaseHTTPRequestHandler):
    server_version = "DoHSentinel/1.0"
    def log_message(self, fmt, *args):
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(raw)

    def body_form(self):
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD":"POST", "CONTENT_TYPE":self.headers.get("Content-Type", ""), "CONTENT_LENGTH":self.headers.get("Content-Length", "0")})
        return form

    def do_GET(self):
        u = urlparse(self.path); path = u.path
        try:
            if path == "/api/status":
                live_backend=(Path(r"C:\Windows\System32\Npcap\wpcap.dll").is_file() or Path(r"C:\Windows\System32\wpcap.dll").is_file()) if sys.platform=="win32" else False
                return self.send_json({"status":"ok", "product":"DoH Sentinel Pro", "models":REGISTRY["models"], "shared_variants":shared_variant_catalog(), "shared_test_run_id":SHARED_RESULTS["protocol"]["run_id"], "tensorflow":tf.__version__, "pro_capabilities":{"direct3_model":"ready" if (DIRECT3_DIR/"model.joblib").is_file() else "training_or_not_available", "pcap_replay":"available", "pcap_schema":PCAP_SCHEMA, "pcap_dohmeter_schema":DOHMETER_PCAP_SCHEMA, "pcap_model_inference":"experimental_feature_compatible_not_validated_on_labeled_pcap" if (DIRECT3_DIR/"model.joblib").is_file() else "model_artifact_unavailable", "live_capture":"npcap_manual_consent_capture_available" if live_backend else "unavailable_npcap_not_detected", "external_datasets":external_dataset_capabilities()}})
            if path == "/api/pro/model":
                result_path = DIRECT3_DIR / "RESULT.json"
                if not result_path.is_file(): return self.send_json({"status":"not_trained","run_id":None},503)
                result=json.loads(result_path.read_text(encoding="utf-8"))
                operational_path=DIRECT3_DIR/"OPERATIONAL_METRICS.json"
                if operational_path.is_file():
                    operational=json.loads(operational_path.read_text(encoding="utf-8"))
                    provenance=operational.get("provenance",{})
                    prediction_path=DIRECT3_DIR/"test_outputs.npz"
                    if (operational.get("run_id")==result.get("run_id")
                            and provenance.get("result_json_sha256")==file_sha256(result_path)
                            and prediction_path.is_file()
                            and provenance.get("test_outputs_npz_sha256")==file_sha256(prediction_path)):
                        result["operational_metrics"]=operational
                        result["operational_metrics_status"]="verified_source_hashes"
                    else:
                        result["operational_metrics_status"]="stale_source_hashes"
                else:
                    result["operational_metrics_status"]="not_generated"
                return self.send_json(result)
            if path == "/api/pro/datasets":
                p = PRO_ROOT / "DATASET_REGISTRY.json"
                if not p.is_file(): return self.send_json({"error":"Dataset registry not built"},503)
                return self.send_json(json.loads(p.read_text(encoding="utf-8")))
            if path == "/api/pro/registry":
                p = PRO_ROOT / "model_registry.json"
                if not p.is_file(): return self.send_json({"error":"Pro model registry not built"},503)
                return self.send_json(json.loads(p.read_text(encoding="utf-8")))
            if path == "/api/pro/selection":
                p = PRO_ROOT / "MODEL_SELECTION_SUMMARY.json"
                if not p.is_file(): return self.send_json({"error":"Model selection summary has not been generated"},503)
                return self.send_json(json.loads(p.read_text(encoding="utf-8")))
            if path == "/api/live/interfaces":
                try:
                    devices=live_interfaces()
                    return self.send_json({"status":"available_for_user_started_capture","interfaces":devices,
                        "capture_filter":"tcp or udp","promiscuous":False,
                        "limits":{"safety_duration_seconds_max":3600,"packets_max":1000000,
                                  "observed_bytes_max":1073741824,"active_flows_max":4096,
                                  "feature_observations_max":200000},
                        "notice":"Chỉ bắt đầu sau khi người dùng chọn interface và xác nhận. Payload không được lưu; chỉ giữ thống kê flow trong bộ đệm hữu hạn. TCP được chấm điểm khi quan sát đủ handshake và đóng kết nối; UDP/QUIC hiện trả Chưa xác định vì chưa được kiểm chứng với model live. Cổng 443 chỉ là tín hiệu candidate, không phải bằng chứng DoH."})
                except Exception as exc:
                    return self.send_json({"status":"unavailable","interfaces":[],"error":str(exc)},503)
            if path == "/api/live/session":
                qs=parse_qs(u.query); session_id=(qs.get("id",[""])[0] or "").strip()
                if not session_id or len(session_id)>64:return self.send_json({"error":"A valid live session id is required"},400)
                with LIVE_CAPTURE_LOCK: job=LIVE_CAPTURE_JOBS.get(session_id)
                if not job:return self.send_json({"error":"Live capture session expired or was not found"},404)
                snapshot=dict(job)
                snapshot.pop("stop_event",None)
                return self.send_json(snapshot)
            if path == "/api/live/active":
                with LIVE_CAPTURE_LOCK:
                    active_id = LIVE_CAPTURE_ACTIVE
                    job = dict(LIVE_CAPTURE_JOBS.get(active_id, {})) if active_id else {}
                job.pop("stop_event", None)
                return self.send_json({"active": bool(job and job.get("state") in ("starting", "capturing")),
                                       "session": job or None})
            if path == "/api/pro/drift":
                events=recent_observations(DB,100)
                return self.send_json({"monitor":"persistent aggregate-only history","events":events,"rows":len(events),"retention_limit":100,"persistence":"SQLite local history; survives process restart","privacy":"No source filename, IP address, row values, or raw capture data are stored in this monitor.","note":"No accuracy trend is inferred without ground truth. Drift alerts describe feature-distribution shift only."})
            if path == "/api/investigations":
                qs=parse_qs(u.query); sid=(qs.get("session_id",[""])[0] or "").strip()
                if not sid or len(sid)>80: return self.send_json({"error":"A valid session_id is required"},400)
                limit=min(max(int(qs.get("limit",["50"])[0]),1),100); offset=max(int(qs.get("offset",["0"])[0]),0)
                with connect() as c:
                    session=c.execute("SELECT id,created_at,filename,model,rows FROM sessions WHERE id=?",(sid,)).fetchone()
                    if not session:return self.send_json({"error":"Session not found"},404)
                    rows=[dict(row) for row in c.execute("SELECT id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json FROM predictions WHERE session_id=? ORDER BY row_index",(sid,))]
                    reviews={row["case_key"]:{"review_status":row["review_status"],"notes":row["notes"],"updated_at":row["updated_at"]} for row in c.execute("SELECT * FROM investigation_reviews WHERE session_id=?",(sid,))}
                cases=build_investigations(rows,sid,session["model"],reviews=reviews)
                return self.send_json({"session":dict(session),"cases":cases[offset:offset+limit],"total_cases":len(cases),"offset":offset,"limit":limit,"label":"Prediction correlation clusters; not confirmed incidents","privacy":"Cases are computed on request from this selected local session. Only opaque case keys, review status and analyst notes are stored; source/destination metadata is not copied into the review table."})
            if path.startswith("/api/pcap/export/"):
                token=path.rsplit("/",1)[-1]
                with PCAP_EXPORT_LOCK: item=PCAP_EXPORTS.pop(token,None)
                if not item:return self.send_json({"error":"Export expired or already downloaded"},404)
                raw=item.encode("utf-8-sig")
                self.send_response(200); self.send_header("Content-Type","text/csv; charset=utf-8"); self.send_header("Content-Length",str(len(raw))); self.send_header("Content-Disposition",'attachment; filename="pcap_flow_features_v1.csv"'); self.send_header("Cache-Control","no-store"); self.end_headers(); return self.wfile.write(raw)
            if path.startswith("/api/pro/export/"):
                token=path.rsplit("/",1)[-1]
                with PRO_EXPORT_LOCK: item=PRO_EXPORTS.pop(token,None)
                if not item:return self.send_json({"error":"Export expired or already downloaded"},404)
                raw=item.encode("utf-8-sig"); self.send_response(200); self.send_header("Content-Type","text/csv; charset=utf-8"); self.send_header("Content-Length",str(len(raw))); self.send_header("Content-Disposition",'attachment; filename="direct3_predictions.csv"'); self.send_header("Cache-Control","no-store"); self.end_headers(); return self.wfile.write(raw)
            if path == "/api/overview":
                with connect() as c:
                    sessions = [dict(r) for r in c.execute("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 100")]
                    def totals(where="1=1"):
                        return dict(c.execute("SELECT COUNT(*) AS sessions,COALESCE(SUM(rows),0) AS rows,COALESCE(SUM(doh_rows),0) AS doh,COALESCE(SUM(benign_rows),0) AS benign,COALESCE(SUM(malicious_rows),0) AS malicious,COALESCE(SUM(alerts),0) AS alerts FROM sessions WHERE "+where).fetchone())
                    operational=totals("source_kind IN ('live','csv','pcap')"); demo=totals("source_kind='demo'")
                    legacy=totals("source_kind='unknown_legacy'")
                    metric_rows=[(r["source_kind"],r["metrics_json"]) for r in c.execute("SELECT source_kind,metrics_json FROM sessions")]
                    unknown={"operational":0,"demo":0,"legacy":0}
                    for kind,raw_metrics in metric_rows:
                        try:
                            parsed_metrics=json.loads(raw_metrics or "{}"); capture_metrics=parsed_metrics.get("capture",{})
                            counts = parsed_metrics.get("prediction_counts") or capture_metrics.get("prediction_counts", {})
                            count = int(counts.get("Unknown / Needs Review", counts.get("Unknown", 0)))
                            bucket = "demo" if kind=="demo" else ("operational" if kind in ("live","csv","pcap") else "legacy")
                            unknown[bucket]+=count
                        except (TypeError,ValueError,AttributeError): pass
                    operational["unknown"]=unknown["operational"]; demo["unknown"]=unknown["demo"]; legacy["unknown"]=unknown["legacy"]
                for row in sessions: row["metrics"] = json.loads(row.pop("metrics_json") or "null")
                for row in sessions: row["source_label"]={"live":"Mạng trực tiếp","csv":"CSV","pcap":"PCAP","demo":"Demo","unknown_legacy":"Phiên cũ · chưa xác định nguồn"}.get(row.get("source_kind"),"Khác")
                recent_operational=[x for x in sessions if x.get("source_kind") in ("live","csv","pcap")][:8]
                recent_demo=[x for x in sessions if x.get("source_kind")=="demo"][:8]
                return self.send_json({"totals":operational,"operational_totals":operational,"demo_totals":demo,"legacy_unverified_totals":legacy,"recent":recent_operational,"demo_recent":recent_demo})
            if path == "/api/history":
                with connect() as c: rows = [dict(r) for r in c.execute("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 200")]
                for row in rows:
                    row["metrics"] = json.loads(row.pop("metrics_json") or "null")
                    row["source_label"]={"live":"Mạng trực tiếp","csv":"CSV","pcap":"PCAP","demo":"Demo","unknown_legacy":"Phiên cũ · chưa xác định nguồn"}.get(row.get("source_kind"),"Khác")
                with connect() as c: comparisons=[dict(r) for r in c.execute("SELECT id,created_at,filename,rows,summary_json,source_kind FROM comparisons ORDER BY created_at DESC LIMIT 100")]
                for row in comparisons:
                    summary=json.loads(row.pop("summary_json")); kind=row.get("source_kind") or "unknown_legacy"; row.update({"kind":"comparison","source_kind":kind,"source_label":{"csv":"So sánh CSV","demo":"So sánh dữ liệu demo","unknown_legacy":"Nguồn chưa xác định (phiên cũ)"}.get(kind,"So sánh"),"model":"five-model comparison","alerts":summary.get("disagreement_rows",0),"metrics":None})
                rows.extend(comparisons); rows.sort(key=lambda x:x["created_at"],reverse=True); rows=rows[:200]
                qs=parse_qs(u.query); source=(qs.get("source_kind",[""])[0] or "").strip()
                if source: rows=[r for r in rows if r.get("source_kind")==source]
                rows=filter_time_window(rows,qs.get("window",["all"])[0])
                return self.send_json(rows)
            if path == "/api/alerts":
                qs = parse_qs(u.query); q = (qs.get("q", [""])[0]).lower(); sid=(qs.get("session_id",[""])[0] or "").strip(); source=(qs.get("source_kind",[""])[0] or "").strip(); include_demo=qs.get("include_demo",["0"])[0]=="1"
                with connect() as c:
                    sql="SELECT p.*,s.created_at,s.filename,s.model,s.source_kind FROM predictions p JOIN sessions s ON s.id=p.session_id WHERE p.l2_label='Malicious'"; args=[]
                    if sid: sql+=" AND s.id=?"; args.append(sid)
                    if source: sql+=" AND s.source_kind=?"; args.append(source)
                    elif not sid and not include_demo: sql+=" AND s.source_kind IN ('live','csv','pcap')"
                    sql+=" ORDER BY p.id DESC LIMIT 1000"
                    rows = [dict(r) for r in c.execute(sql,args)]
                for row in rows:
                    row["features"]=json.loads(row.pop("features_json") or "{}")
                    row["metadata"]=json.loads(row.pop("metadata_json") or "{}")
                    row["source_label"]={"live":"Mạng trực tiếp","csv":"CSV","pcap":"PCAP","demo":"Demo","unknown_legacy":"Phiên cũ · chưa xác định nguồn"}.get(row.get("source_kind"),"Khác")
                rows=filter_time_window(rows,qs.get("window",["all"])[0])
                if q: rows = [r for r in rows if q in json.dumps(r, ensure_ascii=False).lower()]
                return self.send_json(rows)
            if path.startswith("/api/session/"):
                sid = path.rsplit("/",1)[-1]
                with connect() as c:
                    session = c.execute("SELECT * FROM sessions WHERE id=?",(sid,)).fetchone()
                    if not session: return self.send_json({"error":"Session not found"},404)
                    qs = parse_qs(u.query); limit = min(max(int(qs.get("limit",["100"])[0]),1),1000); offset = max(int(qs.get("offset",["0"])[0]),0)
                    q=(qs.get("q",[""])[0]).strip().lower(); order=qs.get("sort",["row"])[0]
                    order_sql={"row":"row_index ASC","newest":"row_index DESC","l1_probability":"l1_probability DESC","l2_probability":"l2_probability DESC"}.get(order,"row_index ASC")
                    clause="session_id=?"; args=[sid]
                    if q:
                        clause += " AND (CAST(row_index AS TEXT) LIKE ? OR LOWER(l1_label) LIKE ? OR LOWER(COALESCE(l2_label,'')) LIKE ? OR LOWER(COALESCE(ground_truth,'')) LIKE ? OR LOWER(metadata_json) LIKE ?)"
                        like="%"+q+"%"; args.extend([like,like,like,like,like])
                    total=int(c.execute("SELECT COUNT(*) FROM predictions WHERE "+clause,args).fetchone()[0])
                    rows = [dict(r) for r in c.execute("SELECT * FROM predictions WHERE "+clause+" ORDER BY "+order_sql+" LIMIT ? OFFSET ?",args+[limit,offset])]
                out = dict(session); out["metrics"] = json.loads(out.pop("metrics_json") or "null")
                for r in rows: r["features"] = json.loads(r.pop("features_json")); r["metadata"] = json.loads(r.pop("metadata_json"))
                return self.send_json({"session":out,"predictions":rows,"offset":offset,"limit":limit,"total":total})
            if path.startswith("/api/comparison/"):
                cid=path.rsplit("/",1)[-1]; qs=parse_qs(u.query)
                limit=min(max(int(qs.get("limit",["100"])[0]),1),500); offset=max(int(qs.get("offset",["0"])[0]),0)
                q=qs.get("q",[""])[0].strip().lower()
                with connect() as c:
                    comp=c.execute("SELECT * FROM comparisons WHERE id=?",(cid,)).fetchone()
                    if not comp:return self.send_json({"error":"Comparison not found"},404)
                    clause="comparison_id=?"; params=[cid]
                    if q:
                        clause+=" AND (CAST(row_index AS TEXT) LIKE ? OR LOWER(COALESCE(ground_truth,'')) LIKE ? OR LOWER(predictions_json) LIKE ? OR LOWER(record_json) LIKE ?)"
                        like="%"+q+"%"; params.extend([like,like,like,like])
                    total=int(c.execute("SELECT COUNT(*) FROM comparison_differences WHERE "+clause,params).fetchone()[0])
                    diff=[dict(r) for r in c.execute("SELECT * FROM comparison_differences WHERE "+clause+" ORDER BY row_index LIMIT ? OFFSET ?",params+[limit,offset])]
                return self.send_json({"comparison":{"id":comp["id"],"created_at":comp["created_at"],"filename":comp["filename"],"rows":comp["rows"],"summary":json.loads(comp["summary_json"])},"differences":[{"row_index":r["row_index"],"ground_truth":r["ground_truth"],"predictions":json.loads(r["predictions_json"]),"record":json.loads(r["record_json"])} for r in diff],"offset":offset,"limit":limit,"total":total})
            if path.startswith("/api/comparison-export/"):
                cid=path.rsplit("/",1)[-1]
                with connect() as c: rows=list(c.execute("SELECT * FROM comparison_differences WHERE comparison_id=? ORDER BY row_index",(cid,)))
                buff=io.StringIO(); w=csv.writer(buff); w.writerow(["row_index","ground_truth","fcn","lstm","bilstm","gru","deeprnn","record_json"])
                for r in rows:
                    preds=json.loads(r["predictions_json"]); w.writerow([r["row_index"],r["ground_truth"]]+[preds.get(m,"") for m in ("fcn","lstm","bilstm","gru","deeprnn")]+[r["record_json"]])
                raw=buff.getvalue().encode("utf-8-sig"); self.send_response(200); self.send_header("Content-Type","text/csv; charset=utf-8"); self.send_header("Content-Disposition",'attachment; filename="%s_model_disagreements.csv"'%cid); self.send_header("Content-Length",str(len(raw))); self.end_headers(); return self.wfile.write(raw)
            if path.startswith("/api/comparison-report/"):
                cid=path.rsplit("/",1)[-1]
                with connect() as c: comp=c.execute("SELECT * FROM comparisons WHERE id=?",(cid,)).fetchone()
                if not comp:return self.send_json({"error":"Comparison not found"},404)
                import html
                s=json.loads(comp["summary_json"]); model_rows=[]
                for name,m in s["models"].items():
                    metrics=m.get("metrics",{}); cm=metrics.get("confusion_matrix",[])
                    matrix="—"
                    if cm:matrix="<table><tbody>"+"".join("<tr>"+"".join("<td>%s</td>"%int(v) for v in row)+"</tr>" for row in cm)+"</tbody></table>"
                    scores=("Accuracy %.4f · Macro F1 %.4f · Malicious F1 %.4f · Malicious FNR %s"%(metrics["accuracy"],metrics["macro_f1"],metrics["malicious_f1"],"—" if metrics.get("malicious_fnr") is None else "%.4f"%metrics["malicious_fnr"])) if metrics else "No complete three-class ground truth; scores omitted"
                    counts=" · ".join("%s %s"%(html.escape(k),int(v)) for k,v in m["predicted_counts"].items())
                    model_rows.append("<tr><th>%s</th><td>%s</td><td>%s</td><td>%.4f s</td><td>%s</td></tr>"%(html.escape(name.upper()),counts,scores,m["prediction_seconds"],matrix))
                body="<h1>DoH Sentinel · five-model comparison</h1><p>Comparison %s · %s · %s rows · %s</p><p>Unanimous: %s · disagreements: %s · request %.3f s</p><table><thead><tr><th>Model</th><th>Predicted distribution</th><th>Metrics</th><th>Prediction time</th><th>3x3 confusion matrix (actual rows)</th></tr></thead><tbody>%s</tbody></table><p>%s</p>"%(html.escape(cid),html.escape(comp["filename"]),comp["rows"],html.escape(s.get("label_status","unlabeled")),s["unanimous_rows"],s["disagreement_rows"],s["request_elapsed_seconds"],"".join(model_rows),html.escape(s.get("ranking_note","")))
                raw=("<!doctype html><meta charset='utf-8'><title>DoH Sentinel comparison</title><style>body{font:14px system-ui;max-width:1250px;margin:32px auto;color:#253348}table{border-collapse:collapse}td,th{border:1px solid #dfe5eb;padding:8px;vertical-align:top}td table{font:11px monospace;margin-top:8px}td table td{text-align:center;padding:4px}p{color:#667589}</style>"+body).encode("utf-8")
                self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Disposition",'attachment; filename="%s_comparison_report.html"'%cid);self.send_header("Content-Length",str(len(raw)));self.end_headers();return self.wfile.write(raw)
            if path.startswith("/api/export/"):
                sid = path.rsplit("/",1)[-1]
                with connect() as c:
                    rows = list(c.execute("SELECT row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json FROM predictions WHERE session_id=? ORDER BY row_index",(sid,)))
                if not rows: return self.send_json({"error":"No predictions"},404)
                buff=io.StringIO(); w=csv.writer(buff); w.writerow(["row_index","layer1","layer1_probability","layer2","layer2_probability","ground_truth","features_json","metadata_json"])
                for r in rows: w.writerow([r["row_index"],r["l1_label"],r["l1_probability"],r["l2_label"],r["l2_probability"],r["ground_truth"],r["features_json"],r["metadata_json"]])
                raw=buff.getvalue().encode("utf-8-sig"); self.send_response(200); self.send_header("Content-Type","text/csv; charset=utf-8"); self.send_header("Content-Disposition",'attachment; filename="%s_predictions.csv"'%sid); self.send_header("Content-Length",str(len(raw))); self.end_headers(); return self.wfile.write(raw)
            if path.startswith("/api/report/"):
                sid = path.rsplit("/",1)[-1]
                with connect() as c:
                    session=c.execute("SELECT * FROM sessions WHERE id=?",(sid,)).fetchone()
                    alerts=[dict(r) for r in c.execute("SELECT row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,metadata_json,features_json FROM predictions WHERE session_id=? AND l2_label='Malicious' ORDER BY row_index",(sid,))]
                if not session:return self.send_json({"error":"Session not found"},404)
                import html
                alert_rows="".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%.5f</td><td><details><summary>Features</summary><pre>%s</pre></details></td></tr>"%(a["row_index"],html.escape(json.loads(a["metadata_json"]).get("SourceIP","—")),html.escape(json.loads(a["metadata_json"]).get("DestinationIP","—")),html.escape(a["ground_truth"] or "—"),a["l2_probability"],html.escape(json.dumps(json.loads(a["features_json"]),indent=2,ensure_ascii=False))) for a in alerts)
                body=f"<h1>DoH Sentinel — Analysis report</h1><p>Session {html.escape(sid)} · {html.escape(session['created_at'])}</p><p>File: {html.escape(session['filename'])} · model: {html.escape(session['model'])} · rows: {session['rows']}</p><p>DoH gated: {session['doh_rows']} · benign: {session['benign_rows']} · malicious alerts: {session['alerts']}</p><h2>Metrics</h2><pre>{html.escape(json.dumps(json.loads(session['metrics_json'] or '{}'),indent=2,ensure_ascii=False))}</pre><h2>Malicious predictions</h2><table><thead><tr><th>Row</th><th>Source</th><th>Destination</th><th>Ground truth</th><th>Probability</th><th>Feature detail</th></tr></thead><tbody>{alert_rows}</tbody></table>"
                raw=("<!doctype html><meta charset='utf-8'><title>DoH Sentinel report</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;color:#182230}pre{background:#f2f5f8;padding:16px;overflow:auto}</style>"+body).encode()
                self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Disposition",'attachment; filename="%s_report.html"'%sid); self.send_header("Content-Length",str(len(raw))); self.end_headers(); return self.wfile.write(raw)
            if path.startswith("/api/research/"):
                asset = Path(path[len("/api/research/"):])
                target=(APP/"research"/asset).resolve()
                if APP.joinpath("research").resolve() not in target.parents and target != (APP/"research").resolve(): return self.send_json({"error":"Invalid path"},400)
                if not target.is_file(): return self.send_json({"error":"Artifact not found"},404)
                raw=target.read_bytes(); self.send_response(200); self.send_header("Content-Type",mimetypes.guess_type(str(target))[0] or "application/octet-stream"); self.send_header("Content-Length",str(len(raw))); self.end_headers(); return self.wfile.write(raw)
            # Read-only demo CSVs are served from the separately packaged sample directory.
            if path.startswith("/demo/"):
                demo_root=(APP/"data"/"demo").resolve(); demo_target=(demo_root/Path(path[len("/demo/"):])).resolve()
                if demo_root not in demo_target.parents or not demo_target.is_file(): return self.send_json({"error":"Demo file not found"},404)
                raw=demo_target.read_bytes(); media=mimetypes.guess_type(str(demo_target))[0] or "application/octet-stream"; self.send_response(200); self.send_header("Content-Type",media+ ("; charset=utf-8" if media.startswith("text/") else "")); self.send_header("Content-Length",str(len(raw))); self.end_headers(); return self.wfile.write(raw)
            # Static frontend
            rel="index.html" if path=="/" else path.lstrip("/")
            target=(APP/"frontend"/rel).resolve()
            if APP.joinpath("frontend").resolve() not in target.parents and target != (APP/"frontend").resolve(): return self.send_json({"error":"Invalid path"},400)
            if not target.is_file(): return self.send_json({"error":"Not found"},404)
            raw=target.read_bytes(); self.send_response(200); self.send_header("Content-Type",mimetypes.guess_type(str(target))[0] or "application/octet-stream"); self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        except Exception as e:
            self.send_json({"error":str(e)},500)

    def do_POST(self):
        if not mutation_origin_allowed(self.headers.get("Host", ""), self.headers.get("Origin"), self.server.server_port):
            return self.send_json({"error":"Cross-origin or non-loopback mutation request rejected"},403)
        if self.headers.get("Transfer-Encoding"):
            return self.send_json({"error":"Transfer-encoded request bodies are not supported"},400)
        body_allowed, body_reason = request_body_status(self.headers.get("Content-Length", "0"), MAX_API_REQUEST_BYTES)
        if not body_allowed:
            status = 413 if body_reason == "request_too_large" else 400
            return self.send_json({"error":"Request body rejected: "+str(body_reason)},status)
        if self.path == "/api/shutdown":
            expected=PRO_SHUTDOWN_TOKEN.read_text(encoding="ascii").strip() if PRO_SHUTDOWN_TOKEN.is_file() else ""
            supplied=self.headers.get("X-Pro-Shutdown", "")
            if not expected or not hmac.compare_digest(expected,supplied): return self.send_json({"error":"Unauthorized"},403)
            self.send_json({"ok":True,"status":"shutting_down"})
            threading.Thread(target=self.server.shutdown,daemon=True).start()
            return
        if self.path == "/api/live/start":
            global LIVE_CAPTURE_ACTIVE
            try:
                length=int(self.headers.get("Content-Length","0") or 0)
                if length<=0 or length>4096:return self.send_json({"error":"Live capture options must be between 1 and 4096 bytes"},413 if length>4096 else 400)
                request=json.loads(self.rfile.read(length).decode("utf-8"))
                if request.get("consent") is not True:return self.send_json({"error":"Confirm per-capture consent before starting packet capture"},400)
                device=str(request.get("interface", ""))
                duration=float(request.get("max_duration_seconds",request.get("duration_seconds",3600)))
                if duration<1 or duration>3600:return self.send_json({"error":"Giới hạn an toàn của phiên phải từ 1 đến 3600 giây"},400)
                # Validate the device before spawning any capture thread.
                if device not in {x["name"] for x in live_interfaces()}:return self.send_json({"error":"Select an interface returned by /api/live/interfaces"},400)
                model_id=str(request.get("model_id","pro-direct3-rf-v1"))
                if model_id not in ("pro-direct3-rf-v1","pro-direct3-benign-priorweighted-v1"):
                    return self.send_json({"error":"Unknown or unavailable live model selection"},400)
                with LIVE_CAPTURE_LOCK:
                    if LIVE_CAPTURE_ACTIVE is not None and LIVE_CAPTURE_JOBS.get(LIVE_CAPTURE_ACTIVE,{}).get("state") in ("starting","capturing","processing"):
                        return self.send_json({"error":"Another live capture session is already active"},409)
                    session_id=uuid.uuid4().hex
                    stop_event=threading.Event()
                    try:
                        _create_live_session(session_id, device, model_id,
                                             next((x.get("description",device) for x in live_interfaces() if x.get("name")==device),device))
                    except Exception as exc:
                        return self.send_json({"error":"Không thể tạo phiên giám sát trong lịch sử: "+str(exc)},503)
                    LIVE_CAPTURE_JOBS[session_id]={"session_id":session_id,"state":"starting","interface":device,
                        "safety_duration_limit_seconds":duration,"model_id":model_id,"consent_recorded":True,
                        "progress":{"elapsed_seconds":0,"packets_captured":0,"captured_frame_bytes":0,
                                    "capture_rate_packets_per_second":0,"capture_rate_bytes_per_second":0,
                                    "active_flows":0,"completed_flows":0},
                        "prediction_counts":{"Non-DoH":0,"Benign DoH":0,"Malicious DoH":0,"Unknown":0},
                        "recent_flows":[],"stop_event":stop_event}
                    LIVE_CAPTURE_ACTIVE=session_id
                worker=threading.Thread(target=_run_live_capture_job,args=(session_id,device,duration,model_id,stop_event),daemon=True)
                worker.start()
                return self.send_json({"status":"started","session_id":session_id,"safety_duration_limit_seconds":duration,
                    "progress_url":"/api/live/session?id="+session_id,"stop_url":"/api/live/stop?id="+session_id})
            except Exception as exc:return self.send_json({"error":"Live capture could not start: "+str(exc)},400)
        if urlparse(self.path).path == "/api/live/stop":
            qs=parse_qs(urlparse(self.path).query); session_id=(qs.get("id",[""])[0] or "").strip()
            with LIVE_CAPTURE_LOCK: job=LIVE_CAPTURE_JOBS.get(session_id)
            if not job:return self.send_json({"error":"Live capture session not found"},404)
            if job.get("state") in ("starting","capturing","processing"):
                job["stop_event"].set()
                return self.send_json({"status":"stop_requested","session_id":session_id})
            return self.send_json({"status":"already_finished","session_id":session_id})
        if self.path == "/api/live/analyze":
            try:
                length=int(self.headers.get("Content-Length","0") or 0)
                if length<=0 or length>4096:return self.send_json({"error":"Live capture options must be between 1 and 4096 bytes"},413 if length>4096 else 400)
                request=json.loads(self.rfile.read(length).decode("utf-8"))
                if request.get("consent") is not True:
                    return self.send_json({"error":"Confirm per-capture consent before starting packet capture"},400)
                device=str(request.get("interface", "")); duration=float(request.get("duration_seconds",5))
                model_id=str(request.get("model_id","pro-direct3-rf-v1"))
                started=time.perf_counter()
                captured=capture_live(device,duration,True)
                parsed=analyze_dohmeter_pcap_bytes(captured["pcap_bytes"])
                del captured["pcap_bytes"]
                names=["Non-DoH","Benign DoH","Malicious DoH"]
                prediction_counts={name:0 for name in names}; prediction_counts["Unknown / Needs Review"]=parsed["flow_count"]
                inference_seconds=0.0; model_state="review_only_no_supported_flows"
                # The trained CIRA/DoHMeter checkpoint uses captured Ethernet frame lengths.
                # Loopback/raw link types are parsed for flow diagnostics but abstain from inference.
                if parsed["flows"] and captured["linktype"]==1:
                    bundle=load_direct3(model_id); features=bundle["features"]
                    rows=[flow["features"] for flow in parsed["flows"]]
                    matrix=np.asarray([[row.get(name,np.nan) for name in features] for row in rows],dtype=np.float32)
                    invalid=np.mean(~np.isfinite(matrix),axis=1)>.5
                    t0=time.perf_counter(); probs=bundle["model"].predict_proba(matrix); raw_pred=probs.argmax(axis=1); pred=raw_pred.copy()
                    threshold=bundle.get("benign_threshold")
                    if threshold is not None:pred[probs[:,1]>=float(threshold)]=1
                    scores=bundle["ood_detector"].score_samples(np.nan_to_num(matrix,nan=0.,posinf=0.,neginf=0.))
                    unknown=(scores<float(bundle["ood_threshold"]))|invalid
                    accepted=np.where(unknown,3,pred); inference_seconds=time.perf_counter()-t0
                    model_state="experimental_same_schema_live_capture_inference"
                    prediction_counts={names[i]:int((accepted==i).sum()) for i in range(3)}
                    prediction_counts["Unknown / Needs Review"]=int(unknown.sum())
                elif parsed["flow_count"]:
                    model_state="unknown_review_only_linktype_feature_contract_unverified"
                alerts=int(prediction_counts["Malicious DoH"])
                interface_entry=next((x for x in live_interfaces() if x["name"]==device),{"description":"Selected local interface"})
                output={"status":"completed","interface":device,"interface_description":interface_entry["description"],
                    "linktype":captured["linktype"],"duration_seconds":captured["duration_seconds"],"capture_filter":captured["filter"],
                    "promiscuous":False,"packets_captured":captured["packets_captured"],"capture_bytes_in_memory":captured["captured_frame_bytes"],
                    "raw_capture_persisted":False,"transport_flows":parsed["flow_count"],"unsupported_packets":parsed["unsupported_packets"],
                    "model_id":model_id if model_state.startswith("experimental") else None,"model_state":model_state,
                    "prediction_counts":prediction_counts,"malicious_candidate_alerts_for_review":alerts,
                    "inference_seconds":inference_seconds,"end_to_end_seconds":time.perf_counter()-started,
                    "notice":"Live output is a flow-classifier candidate, not a confirmed incident. Capture is limited to TCP/UDP port 443; nonstandard DoH ports are not captured. TLS payloads are never decrypted; captured bytes remain in memory for extraction and are then discarded. PCAP-derived model inference has no labeled live-capture validation. Unknown must be reviewed."}
                event={"created_at":datetime.now().isoformat(timespec="seconds"),"run_id":model_id if output["model_id"] else "live-capture-review-only","schema":parsed["schema"],"rows":parsed["flow_count"],"unknown_rate":prediction_counts["Unknown / Needs Review"]/float(max(1,parsed["flow_count"])),"drift_status":"not_computed_live_capture","high_psi_features":0,"attention_psi_features":0,"scored":False}
                try:append_observation(DB,event,retain=100)
                except (OSError,sqlite3.Error):pass
                return self.send_json(output)
            except Exception as exc:return self.send_json({"error":"Live capture failed: "+str(exc)},400)
        if self.path.startswith("/api/investigations/") and self.path.endswith("/review"):
            try:
                case_key=self.path[len("/api/investigations/"):-len("/review")].strip("/")
                if len(case_key)!=20 or any(ch not in "0123456789abcdef" for ch in case_key.lower()):
                    return self.send_json({"error":"Invalid investigation case identifier"},400)
                length=int(self.headers.get("Content-Length","0") or 0)
                if length<=0 or length>4096:return self.send_json({"error":"Review payload must be between 1 and 4096 bytes"},413 if length>4096 else 400)
                data=json.loads(self.rfile.read(length).decode("utf-8"))
                sid=str(data.get("session_id", "")); status=str(data.get("review_status", "open"))
                notes=str(data.get("notes", ""))
                if status not in ("open","investigating","closed"):return self.send_json({"error":"review_status must be open, investigating, or closed"},400)
                if len(notes)>2000:return self.send_json({"error":"Analyst notes are limited to 2,000 characters"},400)
                if not sid or len(sid)>80:return self.send_json({"error":"A valid session_id is required"},400)
                with connect() as c:
                    session=c.execute("SELECT id,model FROM sessions WHERE id=?",(sid,)).fetchone()
                    if not session:return self.send_json({"error":"Session not found"},404)
                    rows=[dict(row) for row in c.execute("SELECT id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json FROM predictions WHERE session_id=? ORDER BY row_index",(sid,))]
                    cases=build_investigations(rows,sid,session["model"])
                    if not any(case["case_key"]==case_key for case in cases):return self.send_json({"error":"Investigation case not found in this session"},404)
                    now=datetime.utcnow().replace(microsecond=0).isoformat()+"Z"
                    c.execute("INSERT INTO investigation_reviews(case_key,session_id,review_status,notes,updated_at) VALUES(?,?,?,?,?) ON CONFLICT(case_key) DO UPDATE SET review_status=excluded.review_status,notes=excluded.notes,updated_at=excluded.updated_at",(case_key,sid,status,notes,now))
                return self.send_json({"ok":True,"case_key":case_key,"review_status":status,"updated_at":now})
            except (ValueError,UnicodeDecodeError) as exc:return self.send_json({"error":"Invalid review payload: "+str(exc)},400)
        if self.path == "/api/pro/direct3":
            try:
                content_length=int(self.headers.get("Content-Length","0") or 0)
                if content_length<=0:return self.send_json({"error":"Choose a CSV file"},400)
                if content_length>100*1024*1024+1024*1024:return self.send_json({"error":"File exceeds 100 MB limit"},413)
                form=self.body_form(); upload=form["file"] if "file" in form else None
                if upload is None or not getattr(upload,"file",None):return self.send_json({"error":"Choose a CSV file"},400)
                filename=Path(upload.filename or "upload.csv").name; raw=upload.file.read(100*1024*1024+1)
                if len(raw)>100*1024*1024:return self.send_json({"error":"File exceeds 100 MB limit"},413)
                try: frame=pd.read_csv(io.BytesIO(raw),low_memory=False)
                except Exception as e:return self.send_json({"error":"Could not parse CSV: "+str(e)},400)
                if frame.empty:return self.send_json({"error":"CSV has no data rows"},400)
                if len(frame)>250000:return self.send_json({"error":"Limit is 250,000 rows per request"},413)
                model_id=(form.getfirst("model_id", "pro-direct3-rf-v1") or "pro-direct3-rf-v1").strip()
                if len(model_id)>100 or not model_id.replace("-", "").replace("_", "").isalnum():
                    return self.send_json({"error":"Invalid model_id"},400)
                bundle=load_direct3(model_id); features=bundle["features"]; missing=[x for x in features if x not in frame.columns]
                if missing:return self.send_json({"error":"Missing direct3 CIRA feature columns: "+", ".join(missing)},400)
                x=frame[features].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).to_numpy(dtype=np.float32)
                if float(np.isnan(x).mean())>0.5:return self.send_json({"error":"More than half of required feature values are missing or invalid"},400)
                started=time.perf_counter(); model=bundle["model"]; probs=model.predict_proba(x); elapsed=time.perf_counter()-started
                raw_pred=probs.argmax(axis=1)
                pred=raw_pred.copy()
                benign_threshold=bundle.get("benign_threshold")
                threshold_applied=benign_threshold is not None
                if threshold_applied:
                    pred[probs[:,1]>=float(benign_threshold)]=1
                scores=bundle["ood_detector"].score_samples(np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.))
                unknown=scores<float(bundle["ood_threshold"]); classes=bundle["class_names"]
                output=np.asarray([3 if unknown[i] else pred[i] for i in range(len(pred))],dtype=np.int8)
                truth_col,truth=tri_class_ground_truth(frame); scored=truth is not None
                drift=feature_drift_report(frame,features)
                unknown_label="Unknown / Needs Review"
                feature_importance=bundle.get("feature_importance") or json.loads((DIRECT3_DIR/"RESULT.json").read_text(encoding="utf-8"))["model"]["feature_importance"]["values"]
                confidence=probs[np.arange(len(pred)),pred]
                summary={"filename":filename,"run_id":bundle.get("run_id",model_id),"model_id":model_id,"model":"RandomForest calibrated; validation-selected Benign DoH threshold" if threshold_applied else "RandomForest calibrated; argmax decision","decision_policy":{"benign_threshold":None if benign_threshold is None else float(benign_threshold),"threshold_applied":threshold_applied,"selection_scope":"validation only" if threshold_applied else "argmax"},"schema":bundle["schema"],"rows":int(len(frame)),"elapsed_seconds":float(elapsed),"flows_per_second":float(len(frame)/elapsed) if elapsed else None,"prediction_counts":{classes[i]:int((output==i).sum()) for i in range(3)},"raw_argmax_prediction_counts":{classes[i]:int((probs.argmax(axis=1)==i).sum()) for i in range(3)},"accepted_prediction_counts":{classes[i]:int((pred==i).sum()) for i in range(3)},"unknown_rows":int(unknown.sum()),"unknown_rate":float(unknown.mean()),"label_column":truth_col,"scored":scored,"class_order":classes,"prediction_order":classes+[unknown_label],"unknown_label":unknown_label,"ood_threshold":float(bundle["ood_threshold"]),"feature_importance_top10":sorted(feature_importance.items(),key=lambda z:z[1],reverse=True)[:10],"feature_drift":drift,"notice":"Unknown is a validation-threshold abstention, not a malicious label. Final metrics count Unknown as an error. Global feature importance is descriptive, not causal. Results are same-source CIRA experiments; no external generalization claim is made."}
                event={"created_at":datetime.now().isoformat(timespec="seconds"),"run_id":bundle.get("run_id",model_id),"schema":bundle["schema"],"rows":int(len(frame)),"unknown_rate":float(unknown.mean()),"drift_status":drift.get("status"),"high_psi_features":drift.get("high_psi_features",0),"attention_psi_features":drift.get("attention_psi_features",0),"scored":scored}
                try:
                    drift_observation_id=append_observation(DB,event,retain=100)
                    drift_history_persisted=True
                except (OSError,sqlite3.Error):
                    drift_observation_id=None
                    drift_history_persisted=False
                if scored:
                    summary["metrics"]=multiclass_metrics_with_abstention(truth,output,class_labels=(0,1,2),abstain_label=3,malicious_label=2)
                    summary["metrics"]["raw_argmax_accuracy_before_abstention"]=float(accuracy_score(truth,raw_pred))
                    summary["metrics"]["raw_argmax_macro_f1_before_abstention"]=float(f1_score(truth,raw_pred,average="macro",zero_division=0))
                outbuf=io.StringIO(); writer=csv.writer(outbuf); writer.writerow(["row_index","predicted_class","raw_argmax_class","confidence","unknown","ood_score","ground_truth"])
                for i in range(len(frame)):
                    writer.writerow([i+1,"Unknown / Needs Review" if unknown[i] else classes[int(pred[i])],classes[int(raw_pred[i])],float(confidence[i]),bool(unknown[i]),float(scores[i]),"" if truth is None else classes[int(truth[i])]])
                token=uuid.uuid4().hex
                with PRO_EXPORT_LOCK:
                    while len(PRO_EXPORTS)>=3: PRO_EXPORTS.pop(next(iter(PRO_EXPORTS)))
                    PRO_EXPORTS[token]=outbuf.getvalue()
                summary["download_url"]="/api/pro/export/"+token
                summary["drift_history_persisted"]=drift_history_persisted
                summary["drift_observation_id"]=drift_observation_id
                preview=[]
                for i in range(min(200,len(frame))):
                    preview.append({"row":i+1,"prediction":"Unknown / Needs Review" if unknown[i] else classes[int(pred[i])],"raw_argmax":classes[int(raw_pred[i])],"confidence":float(confidence[i]),"ood_score":float(scores[i]),"truth":None if truth is None else classes[int(truth[i])]})
                local_explanations=local_feature_sensitivities(model,features,x,probs,pred,range(min(5,len(frame))),max_rows=5,top=8)
                explanations=[{"row":i+1,"predicted_class":classes[int(pred[i])],**local_explanations[i]} for i in sorted(local_explanations)]
                summary["explainability"]={"global_method":"RandomForest impurity-based importance","local_method":"single-feature median replacement probability sensitivity","local_rows":len(explanations),"caveat":"These are model sensitivity diagnostics, not causal evidence or exact Shapley values."}
                return self.send_json({"summary":summary,"preview":preview,"explanations":explanations})
            except FileNotFoundError as e:return self.send_json({"error":str(e)},503)
            except Exception as e:return self.send_json({"error":"Direct 3-class analysis failed: "+str(e)},400)
        if self.path == "/api/pcap/analyze":
            try:
                content_length=int(self.headers.get("Content-Length","0") or 0)
                if content_length<=0:return self.send_json({"error":"Choose a PCAP or PCAPNG file"},400)
                if content_length>100*1024*1024+1024*1024:return self.send_json({"error":"Capture exceeds 100 MB limit"},413)
                form=self.body_form(); upload=form["file"] if "file" in form else None
                if upload is None or not getattr(upload,"file",None):return self.send_json({"error":"Choose a PCAP or PCAPNG file"},400)
                filename=Path(upload.filename or "capture.pcap").name
                source_kind=(form.getfirst("source_kind","pcap") or "pcap").strip().lower()
                raw=upload.file.read(100*1024*1024+1)
                if len(raw)>100*1024*1024:return self.send_json({"error":"Capture exceeds 100 MB limit"},413)
                demo_path=(APP/"data"/"demo"/filename).resolve()
                if source_kind!="demo" or not demo_path.is_file() or hashlib.sha256(raw).hexdigest()!=file_sha256(demo_path): source_kind="pcap"
                result=analyze_pcap_bytes(raw)
                doh_result=analyze_dohmeter_pcap_bytes(raw)
                model_id=(form.getfirst("model_id","pro-direct3-rf-v1") or "pro-direct3-rf-v1").strip()
                bundle=load_direct3(model_id)
                if list(bundle.get("features", [])) != list(doh_result["features"]):
                    return self.send_json({"error":"PCAP feature schema does not match the registered CIRA model"},503)
                doh_frame=pd.DataFrame([flow["features"] for flow in doh_result["flows"]],columns=doh_result["features"])
                doh_matrix=doh_frame.to_numpy(dtype=float)
                doh_started=time.perf_counter()
                doh_probs=bundle["model"].predict_proba(doh_matrix) if len(doh_frame) else np.empty((0,len(bundle["class_names"])))
                doh_scores=bundle["ood_detector"].score_samples(np.nan_to_num(doh_matrix,nan=0.0,posinf=0.0,neginf=0.0)) if len(doh_frame) else np.empty((0,))
                doh_elapsed=time.perf_counter()-doh_started
                doh_pred=doh_probs.argmax(axis=1) if len(doh_probs) else np.empty((0,),dtype=np.int64)
                doh_unknown=doh_scores<float(bundle["ood_threshold"]) if len(doh_scores) else np.empty((0,),dtype=bool)
                doh_names=list(bundle["class_names"])
                for idx,flow in enumerate(doh_result["flows"]):
                    flow["raw_prediction"]=doh_names[int(doh_pred[idx])]
                    flow["prediction"]="Unknown / Needs Review" if bool(doh_unknown[idx]) else doh_names[int(doh_pred[idx])]
                    flow["confidence"]=float(doh_probs[idx].max())
                    flow["ood_score"]=float(doh_scores[idx])
                doh_counts={name:int(sum(1 for flow in doh_result["flows"] if flow["prediction"]==name)) for name in doh_names}
                doh_counts["Unknown / Needs Review"]=int(doh_unknown.sum())
                local_explanations=local_feature_sensitivities(bundle["model"],bundle["features"],doh_matrix,doh_probs,doh_pred,
                    np.flatnonzero((doh_pred==2)&(~doh_unknown)),max_rows=100,top=5)
                token=uuid.uuid4().hex
                fields=["source_ip","destination_ip","source_port","destination_port","protocol"]+list(result["features"])+["encrypted_dns_candidate"]
                buff=io.StringIO(); writer=csv.DictWriter(buff,fieldnames=fields,extrasaction="ignore"); writer.writeheader(); writer.writerows(result["flows"])
                with PCAP_EXPORT_LOCK:
                    while len(PCAP_EXPORTS)>=3: PCAP_EXPORTS.pop(next(iter(PCAP_EXPORTS)))
                    PCAP_EXPORTS[token]=buff.getvalue()
                doh_token=uuid.uuid4().hex
                doh_fields=["source_ip","destination_ip","source_port","destination_port","protocol","first_timestamp"]+list(doh_result["features"])+["prediction","raw_prediction","confidence","ood_score","timestamp_available"]
                doh_buff=io.StringIO(); doh_writer=csv.DictWriter(doh_buff,fieldnames=doh_fields,extrasaction="ignore"); doh_writer.writeheader()
                for flow in doh_result["flows"]:
                    row={k:flow.get(k) for k in ("source_ip","destination_ip","source_port","destination_port","protocol","first_timestamp","prediction","raw_prediction","confidence","ood_score","timestamp_available")}
                    row.update(flow["features"]); doh_writer.writerow(row)
                with PCAP_EXPORT_LOCK:
                    while len(PCAP_EXPORTS)>=3: PCAP_EXPORTS.pop(next(iter(PCAP_EXPORTS)))
                    PCAP_EXPORTS[doh_token]=doh_buff.getvalue()
                importance=bundle.get("feature_importance") or json.loads((DIRECT3_DIR/"RESULT.json").read_text(encoding="utf-8"))["model"]["feature_importance"]["values"]
                top_importance=sorted(importance.items(),key=lambda pair:pair[1],reverse=True)[:10]
                doh_sample=[]
                for flow in doh_result["flows"][:100]:
                    row={k:flow.get(k) for k in ("source_ip","destination_ip","source_port","destination_port","protocol","packets_forward","packets_reverse","duration_seconds","first_timestamp","encrypted_dns_candidate","prediction","raw_prediction","confidence","ood_score","timestamp_available")}
                    row["features"]=flow["features"]
                    if len(doh_sample) in local_explanations:
                        row["local_explanation"]=local_explanations[len(doh_sample)]
                    row["top_global_features"]=[{"feature":name,"importance":float(value),"observed_value":flow["features"].get(name)} for name,value in top_importance]
                    doh_sample.append(row)
                pcap_model={"run_id":bundle.get("run_id",model_id),"model_id":model_id,"schema":doh_result["schema"],"rows":len(doh_result["flows"]),"prediction_counts":doh_counts,"unknown_rows":int(doh_unknown.sum()),"inference_seconds":float(doh_elapsed),"state":"experimental_feature_compatible_not_validated_on_labeled_pcap","explainability":{"global_method":"RandomForest impurity-based importance","top_features":[{"feature":name,"importance":float(value)} for name,value in top_importance],"local_method":"single-feature replacement with fit-partition median; correlated features are not controlled","local_explanations_computed":len(local_explanations),"local_explanation_limit":100,"caveat":"Model sensitivity diagnostics only; not causal evidence or exact Shapley values."},"notice":"Experimental transfer from a CIRA model using public DoHMeter feature definitions. No labeled PCAP validation has been completed. Unknown is an abstention, and port 443 is not proof of DoH; do not use this result as production security enforcement."}
                sid=uuid.uuid4().hex[:12]; row_predictions=[]
                for i,flow in enumerate(doh_result["flows"]):
                    label=str(flow["prediction"]); is_unknown=label=="Unknown / Needs Review"
                    l1_label="Non-DoH" if label=="Non-DoH" else "DoH"
                    l2_label="Malicious" if label=="Malicious DoH" else ("Benign" if label=="Benign DoH" else None)
                    reason=("Điểm ngoài phân phối thấp hơn ngưỡng; cần xem xét thủ công." if is_unknown else
                            ("Mô hình gắn cờ Nghi ngờ độc hại; cần xác minh độc lập." if l2_label=="Malicious" else
                             ("Mô hình dự đoán DoH lành tính." if l2_label=="Benign" else "Mô hình dự đoán Không phải DoH.")))
                    first_ts=flow.get("first_timestamp")
                    timestamp_utc=datetime.fromtimestamp(float(first_ts),timezone.utc).isoformat(timespec="milliseconds") if first_ts is not None else None
                    metadata={k:flow.get(k) for k in ("source_ip","destination_ip","source_port","destination_port","protocol","packets_forward","packets_reverse","duration_seconds","timestamp_available")}
                    metadata.update({"timestamp_utc":timestamp_utc,"source_kind":source_kind,"source_label":"Tệp PCAP mẫu" if source_kind=="demo" else "Tệp PCAP","input_format":"pcap","prediction":label,"raw_prediction":flow.get("raw_prediction"),"confidence":flow.get("confidence"),"ood_score":flow.get("ood_score"),"ai_reason":reason,"model_state":pcap_model["state"]})
                    if i in local_explanations:
                        metadata["local_explanation"] = local_explanations[i]
                        metadata["explanation_caveat"] = "Độ nhạy của mô hình, không phải quan hệ nhân quả hay bằng chứng xác nhận mã độc."
                    row_predictions.append({"row_index":i,"l1_label":l1_label,"l1_probability":float(flow.get("confidence") or 0.0),"l2_label":l2_label,"l2_probability":float(flow.get("confidence") or 0.0) if l2_label else None,"features":flow.get("features",{}),"metadata":metadata})
                try:
                    _persist_operational_session(sid,filename,model_id,source_kind,len(row_predictions),
                        int(doh_counts.get("Benign DoH",0)+doh_counts.get("Malicious DoH",0)+doh_counts.get("Unknown / Needs Review",0)),
                        int(doh_counts.get("Benign DoH",0)),int(doh_counts.get("Malicious DoH",0)),doh_elapsed,
                        {"source_kind":source_kind,"input_format":"pcap","capture":{"packets_seen":result["packets_seen"],"unsupported_packets":result["unsupported_packets"],"transport_flows":result["flow_count"],"doh_candidate_count":result["doh_candidate_count"],"model_state":pcap_model["state"],"prediction_counts":doh_counts}},row_predictions)
                    history_persisted=True
                except Exception as persist_exc:
                    history_persisted=False; persist_error=str(persist_exc)
                response={"filename":filename,"source_kind":source_kind,"schema":result["schema"],"packets_seen":result["packets_seen"],"unsupported_packets":result["unsupported_packets"],"flow_count":result["flow_count"],"doh_candidate_count":result["doh_candidate_count"],"classification_status":pcap_model["state"],"pcap_model":pcap_model,"dohmeter_segmentation":doh_result["segmentation"],"notice":result["notice"],"dohmeter_notice":doh_result["notice"],"sample_flows":result["flows"][:100],"dohmeter_sample_flows":doh_sample,"download_url":"/api/pcap/export/"+token,"dohmeter_download_url":"/api/pcap/export/"+doh_token,"retention":"Capture and generated exports are held in process memory until each is downloaded or the server restarts; no raw capture is persisted.","session_id":sid if history_persisted else None,"history_persisted":history_persisted}
                if not history_persisted: response["persistence_error"]=persist_error
                return self.send_json(response)
            except ValueError as e:return self.send_json({"error":str(e)},400)
            except Exception as e:return self.send_json({"error":"PCAP analysis failed: "+str(e)},400)
        if self.path == "/api/compare":
            started=time.perf_counter()
            try:
                content_length=int(self.headers.get("Content-Length","0") or 0)
                if content_length>100*1024*1024+1024*1024:return self.send_json({"error":"File exceeds 100 MB limit"},413)
                form=self.body_form(); upload=form["file"] if "file" in form else None
                if upload is None or not getattr(upload,"file",None):return self.send_json({"error":"Choose a CSV file"},400)
                filename=Path(upload.filename or "upload.csv").name; raw=upload.file.read(100*1024*1024+1)
                if len(raw)>100*1024*1024:return self.send_json({"error":"File exceeds 100 MB limit"},413)
                comparison_source="csv"
                sample_path=APP/"data"/"demo"/"demo_mixed.csv"
                if sample_path.is_file() and hashlib.sha256(raw).hexdigest()==file_sha256(sample_path): comparison_source="demo"
                try: frame=pd.read_csv(io.BytesIO(raw),low_memory=False)
                except Exception as e:return self.send_json({"error":"Could not parse CSV: "+str(e)},400)
                if len(frame)==0:return self.send_json({"error":"CSV has no data rows"},400)
                if len(frame)>250000:return self.send_json({"error":"Limit is 250,000 rows per comparison"},413)
                # Validate against the common product schema before running any model.
                first=REGISTRY["models"]["fcn"]; state=json.loads((APP/"models"/"layer1"/"fcn"/"preprocessing.json").read_text(encoding="utf-8"))
                missing=[f for f in state["features"] if f not in frame.columns]
                if missing:return self.send_json({"error":"Missing required features: "+", ".join(missing)},400)
                labels={"non-doh":0,"nondoh":0,"benign":1,"doh benign":1,"malicious":2,"doh malicious":2}
                label_col=None; truth=None; label_status="unlabeled"
                for col in ("GroundTruth","Label","label","Class","class"):
                    if col in frame.columns:
                        vals=frame[col].astype(str).str.strip().str.lower(); mapped=vals.map(labels)
                        if mapped.notna().all():
                            label_col=col
                            if set(mapped.unique().tolist())=={0,1,2}: truth=mapped.to_numpy(dtype=np.int8); label_status="complete_three_class"
                            else: label_status="incomplete_class_coverage"
                            break
                model_results={}; per_row={}; pairwise={}; preds_by_model={}; total_pred_seconds=0.
                for name in ("fcn","lstm","bilstm","gru","deeprnn"):
                    wall=time.perf_counter(); p1,prob1,_,p2,_,_,model_seconds,doh=infer(frame,name)
                    final=np.where(p1==1,0,np.where(p2==0,1,2)).astype(np.int8)
                    preds_by_model[name]=final; total_pred_seconds+=model_seconds
                    model_results[name]={"rows":len(frame),"prediction_seconds":float(model_seconds),"elapsed_seconds":float(time.perf_counter()-wall),"predicted_counts":{"Non-DoH":int((final==0).sum()),"Benign DoH":int((final==1).sum()),"Malicious DoH":int((final==2).sum())},"gate_doh_rows":int((p1==0).sum())}
                    if truth is not None:
                        cm=confusion_matrix(truth,final,labels=[0,1,2]); tp=int(cm[2,2]); fn=int(cm[2,:].sum()-tp); fp=int(cm[:,2].sum()-tp); tn=int(cm.sum()-tp-fn-fp)
                        model_results[name]["metrics"]={"accuracy":float(accuracy_score(truth,final)),"precision_macro":float(precision_score(truth,final,average="macro",zero_division=0)),"recall_macro":float(recall_score(truth,final,average="macro",zero_division=0)),"macro_f1":float(f1_score(truth,final,average="macro",zero_division=0)),"malicious_f1":float(f1_score(truth==2,final==2,zero_division=0)),"malicious_recall":float(recall_score(truth==2,final==2,zero_division=0)),"malicious_fpr":float(fp/(fp+tn)) if fp+tn else None,"malicious_fnr":float(fn/(fn+tp)) if fn+tp else None,"confusion_matrix_labels":["Non-DoH","Benign DoH","Malicious DoH"],"confusion_matrix":cm.tolist()}
                for i,a in enumerate(("fcn","lstm","bilstm","gru","deeprnn")):
                    for b in ("fcn","lstm","bilstm","gru","deeprnn")[i+1:]: pairwise[f"{a}__{b}"]=int(np.sum(preds_by_model[a]==preds_by_model[b]))
                predmat=np.vstack([preds_by_model[n] for n in ("fcn","lstm","bilstm","gru","deeprnn")]).T
                disagree_ix=np.flatnonzero(np.any(predmat!=predmat[:,[0]],axis=1))
                consensus=np.sum(np.all(predmat==predmat[:,[0]],axis=1))
                cid=uuid.uuid4().hex[:12]; now=datetime.now().astimezone().isoformat(timespec="seconds")
                summary={"models":model_results,"label_column":label_col,"label_status":label_status,"scored":truth is not None,"class_order":["Non-DoH","Benign DoH","Malicious DoH"],"prediction_distributions":{"Non-DoH":int((predmat==0).sum()),"Benign DoH":int((predmat==1).sum()),"Malicious DoH":int((predmat==2).sum())},"agreement_pairwise_rows":pairwise,"unanimous_rows":int(consensus),"unanimous_fraction":float(consensus/len(frame)),"disagreement_rows":int(len(disagree_ix)),"total_model_prediction_seconds":float(total_pred_seconds),"request_elapsed_seconds":float(time.perf_counter()-started),"ranking_note":"No metric ranking is supplied without complete labels for all three classes." if truth is None else "Metrics are computed from uploaded labels; this upload is an operational comparison, not a protected research test."}
                excluded={label_col} if label_col else set(); excluded.update({"GroundTruth","Label","label","Class","class"})
                with connect() as c:
                    c.execute("INSERT INTO comparisons(id,created_at,filename,rows,summary_json,source_kind) VALUES(?,?,?,?,?,?)",(cid,now,filename,len(frame),json.dumps(summary,allow_nan=False,ensure_ascii=False),comparison_source))
                    diff_rows=[]
                    for i in disagree_ix:
                        meta={k:(None if pd.isna(frame.iloc[i][k]) else str(frame.iloc[i][k])) for k in [col for col in frame.columns if col not in state["features"] and col not in excluded][:12]}
                        pred={n:("Non-DoH","Benign DoH","Malicious DoH")[int(preds_by_model[n][i])] for n in preds_by_model}
                        diff_rows.append((cid,int(i),str(frame.iloc[i][label_col]) if label_col else None,json.dumps(pred),json.dumps(meta,ensure_ascii=False,default=str)))
                    c.executemany("INSERT INTO comparison_differences VALUES(?,?,?,?,?)",diff_rows)
                return self.send_json({"comparison_id":cid,"filename":filename,"source_kind":comparison_source,"rows":len(frame),"summary":summary,"first_differences":[{"row_index":int(i),"ground_truth":str(frame.iloc[i][label_col]) if label_col else None,"predictions":{n:("Non-DoH","Benign DoH","Malicious DoH")[int(preds_by_model[n][i])] for n in preds_by_model}} for i in disagree_ix[:100]],"difference_endpoint":f"/api/comparison/{cid}"})
            except Exception as e:return self.send_json({"error":str(e)},500)
        if self.path == "/api/compare-shared":
            try:
                started = time.perf_counter()
                content_length = int(self.headers.get("Content-Length", "0") or 0)
                if content_length > 100*1024*1024+1024*1024: return self.send_json({"error":"File exceeds 100 MB limit"},413)
                form = self.body_form(); upload = form["file"] if "file" in form else None
                if upload is None or not getattr(upload,"file",None): return self.send_json({"error":"Choose a CSV file"},400)
                filename = Path(upload.filename or "upload.csv").name; raw = upload.file.read(100*1024*1024+1)
                if len(raw)>100*1024*1024: return self.send_json({"error":"File exceeds 100 MB limit"},413)
                try: frame = pd.read_csv(io.BytesIO(raw),low_memory=False)
                except Exception as e: return self.send_json({"error":"Could not parse CSV: "+str(e)},400)
                if len(frame)==0: return self.send_json({"error":"CSV has no data rows"},400)
                if len(frame)>250000: return self.send_json({"error":"Limit is 250,000 rows per comparison"},413)
                missing = [f for f in SHARED_FEATURES if f not in frame.columns]
                if missing: return self.send_json({"error":"Missing required features: "+", ".join(missing)},400)
                # Load both model pairs before timing so the first model does not pay a cold-load penalty.
                for profile in SHARED_PROFILES:
                    load_model(profile,1); load_model(profile,2)
                label_col, truth = tri_class_ground_truth(frame)
                complete_three_class = truth is not None
                reports = {}
                for profile, spec in SHARED_PROFILES.items():
                    t0 = time.perf_counter()
                    p1, p1max, _, p2, _, _, stage_seconds, gate = infer(frame, profile)
                    total_seconds = time.perf_counter() - t0
                    pred = np.where(p1 == 1, 0, p2 + 1).astype(np.int8)
                    counts = {"Non-DoH":int((pred==0).sum()),"Benign DoH":int((pred==1).sum()),"Malicious DoH":int((pred==2).sum())}
                    metrics = three_class_metrics(truth,pred) if complete_three_class else None
                    reports[profile] = {"display_name":spec["display_name"],"variant":spec["variant"],"rows":len(frame),
                                        "predicted_counts":counts,"metrics":metrics,"processing_seconds":float(total_seconds),
                                        "model_prediction_seconds":float(stage_seconds),"layer1_doh_rows":int(len(gate)),
                                        "malicious_gate_missed_rows":int(((truth==2)&(p1==1)).sum()) if truth is not None else None}
                base=reports["bilstm_shared_baseline"]; improved=reports["bilstm_shared_improved"]
                delta=None
                if complete_three_class:
                    bm=base["metrics"]; im=improved["metrics"]
                    delta={"accuracy_percentage_points":100*(im["accuracy"]-bm["accuracy"]),
                           "macro_f1_percentage_points":100*(im["macro_f1"]-bm["macro_f1"]),
                           "malicious_f1_percentage_points":100*(im["malicious_f1"]-bm["malicious_f1"]),
                           "malicious_missed_reduction_percent":100*(bm["malicious_missed_rows"]-im["malicious_missed_rows"])/bm["malicious_missed_rows"] if bm["malicious_missed_rows"] else None}
                return self.send_json({"comparison_id":uuid.uuid4().hex[:12],"filename":filename,"rows":len(frame),
                                       "label_column":label_col,"scored":bool(complete_three_class),"class_order":["Non-DoH","Benign DoH","Malicious DoH"],
                                       "input_comparison":reports,"delta":delta,"request_elapsed_seconds":time.perf_counter()-started,
                                       "reference_run_id":SHARED_RESULTS["protocol"]["run_id"],
                                       "ranking_note":"Metrics compare these two shared-test BiLSTM checkpoints on this uploaded labeled CSV only; they do not replace or alter the locked research-test result." if complete_three_class else "A complete supported three-class label column is required for metrics. Predictions, counts and processing times are shown without ranking."})
            except Exception as e: return self.send_json({"error":str(e)},500)
        if self.path == "/api/analyze":
            started=time.perf_counter()
            try:
                content_length=int(self.headers.get("Content-Length","0") or 0)
                if content_length>100*1024*1024+1024*1024:
                    return self.send_json({"error":"File exceeds 100 MB limit"},413)
                form=self.body_form(); upload=form["file"] if "file" in form else None
                if upload is None or not getattr(upload,"file",None):return self.send_json({"error":"Choose a CSV file"},400)
                filename=Path(upload.filename or "upload.csv").name
                source_kind=form.getfirst("source_kind","csv")
                demo_names={"demo_mixed.csv","demo_unlabeled.csv","non-doh.csv","doh_benign.csv","doh_malicious.csv","demo_invalid_missing_feature.csv","doh_sentinel_test_csv.csv"}
                if source_kind!="demo" or filename.lower() not in demo_names: source_kind="csv"
                raw=upload.file.read(100*1024*1024+1)
                if len(raw)>100*1024*1024:return self.send_json({"error":"File exceeds 100 MB limit"},413)
                if source_kind=="demo":
                    demo_path=(APP/"data"/"demo"/filename).resolve()
                    if filename.lower() not in demo_names or not demo_path.is_file() or hashlib.sha256(raw).hexdigest()!=file_sha256(demo_path):
                        source_kind="csv"
                name=form.getfirst("model","bilstm")
                try:
                    frame=pd.read_csv(io.BytesIO(raw),low_memory=False)
                except Exception as e:
                    return self.send_json({"error":"Could not parse CSV: "+str(e)},400)
                if len(frame)==0:return self.send_json({"error":"CSV has no data rows"},400)
                if len(frame)>250000:return self.send_json({"error":"Limit is 250,000 rows per analysis"},413)
                if name in SHARED_PROFILES:
                    variant=SHARED_PROFILES[name]["variant"]
                    state=json.loads((SHARED_ROOT/variant/"layer1"/"preprocessing.json").read_text(encoding="utf-8"))
                    required=SHARED_ROOT/variant/"layer1"/"best_validation.h5"
                    feature_list=SHARED_FEATURES
                elif name in REGISTRY["models"]:
                    required=APP/REGISTRY["models"][name]["layer1_checkpoint"]
                    state=json.loads((APP/"models"/"layer1"/name/"preprocessing.json").read_text(encoding="utf-8"))
                    feature_list=state["features"]
                else:
                    return self.send_json({"error":"Unknown model selection"},400)
                if not required.is_file():return self.send_json({"error":"Selected checkpoint is unavailable"},503)
                missing=[f for f in feature_list if f not in frame.columns]
                if missing:return self.send_json({"error":"Missing required features: "+", ".join(missing)},400)
                pred1,prob1,prob1_nondoh,pred2,prob2,prob2_malicious,model_time,doh=infer(frame,name)
                l1names=np.where(pred1==0,"DoH","Non-DoH")
                l2names=np.where(pred2==0,"Benign",np.where(pred2==1,"Malicious","—"))
                label_col, gt, gt_names=ground_truth(frame)
                metrics={"layer1":None,"layer2":None,"label_column":label_col}
                metrics["source_kind"]=source_kind
                if gt is not None:
                    # Ground truth stays out of features; map source labels to the stage-specific targets.
                    raw_labels=frame[label_col].astype(str).str.strip().str.lower()
                    gt_l1=np.array([0 if v in ("doh","doh benign","doh malicious","benign","malicious") else 1 for v in raw_labels])
                    metrics["layer1"]=metric_pack(gt_l1,pred1,prob1_nondoh)
                    known_doh=np.flatnonzero(raw_labels.isin(["doh","doh benign","doh malicious","benign","malicious"]).to_numpy())
                    if len(known_doh):
                        gt2_all=np.array([1 if raw_labels.iloc[i] in ("malicious","doh malicious") else 0 for i in known_doh])
                        cascade_malicious=((pred1[known_doh]==0)&(pred2[known_doh]==1)).astype(np.int8)
                        cascade_score=np.where(pred1[known_doh]==0,prob2_malicious[known_doh],0.0)
                        metrics["layer2_end_to_end_on_labeled_doh"]=metric_pack(gt2_all,cascade_malicious,cascade_score)
                        metrics["layer2_end_to_end_on_labeled_doh"]["note"]="Includes ground-truth DoH records rejected by Layer 1 as missed detections; these rows receive no Layer 2 inference and count as non-malicious for the end-to-end detection calculation."
                    known_doh_reached=known_doh[pred1[known_doh]==0]
                    metrics["layer2_gate_missed_ground_truth_doh"] = int(len(known_doh)-len(known_doh_reached))
                    if len(known_doh_reached):
                        gt2=np.array([1 if raw_labels.iloc[i] in ("malicious","doh malicious") else 0 for i in known_doh_reached])
                        metrics["layer2_on_known_doh_rows_reached_by_gate"]=metric_pack(gt2,pred2[known_doh_reached],prob2_malicious[known_doh_reached])
                        metrics["layer2_evaluable_rows"] = int(len(known_doh_reached))
                sid=uuid.uuid4().hex[:12]; now=datetime.now().astimezone().isoformat(timespec="seconds"); elapsed=time.perf_counter()-started
                doh_rows=int((pred1==0).sum()); mal_rows=int((pred2==1).sum()); ben_rows=int((pred2==0).sum())
                stored=[]
                excluded={label_col} if label_col else set()
                excluded.update({"GroundTruth","Label","label","Class","class"})
                featcols=feature_list
                meta_cols=[c for c in frame.columns if c not in featcols and c not in excluded]
                for i in range(len(frame)):
                    features={k:(None if pd.isna(frame.iloc[i][k]) else frame.iloc[i][k]) for k in featcols}
                    metadata={k:(None if pd.isna(frame.iloc[i][k]) else str(frame.iloc[i][k])) for k in meta_cols[:12]}
                    truth_value=str(frame.iloc[i][label_col]) if label_col else None
                    stored.append((sid,i,str(l1names[i]),float(prob1[i]),None if pred2[i]<0 else str(l2names[i]),None if pred2[i]<0 else float(prob2[i]),truth_value,json.dumps(features,allow_nan=False,default=str),json.dumps(metadata,allow_nan=False,default=str)))
                with connect() as c:
                    source_provenance = "sha256_verified_bundled_sample" if source_kind == "demo" else "user_uploaded_file"
                    c.execute("INSERT INTO sessions(id,created_at,filename,model,rows,doh_rows,benign_rows,malicious_rows,alerts,duration_seconds,metrics_json,label_column,source_kind,source_provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(sid,now,filename,name,len(frame),doh_rows,ben_rows,mal_rows,mal_rows,elapsed,json.dumps(metrics,allow_nan=False,default=str,ensure_ascii=False),label_col,source_kind,source_provenance))
                    c.executemany("INSERT INTO predictions(session_id,row_index,l1_label,l1_probability,l2_label,l2_probability,ground_truth,features_json,metadata_json) VALUES(?,?,?,?,?,?,?,?,?)",stored)
                head=[]
                for i in range(min(len(frame),100)):
                    head.append({"row_index":i,"layer1":l1names[i],"layer1_probability":float(prob1[i]),"layer2":l2names[i],"layer2_probability":None if pred2[i]<0 else float(prob2[i]),"ground_truth":str(frame.iloc[i][label_col]) if label_col else None, **{k:(None if pd.isna(frame.iloc[i][k]) else frame.iloc[i][k]) for k in meta_cols[:5]}})
                display_name=SHARED_PROFILES[name]["display_name"] if name in SHARED_PROFILES else name.upper()
                return self.send_json({"session_id":sid,"filename":filename,"source_kind":source_kind,"model":name,"model_display_name":display_name,"rows":len(frame),"layer1":{"doh":doh_rows,"non_doh":len(frame)-doh_rows},"layer2":{"benign":ben_rows,"malicious":mal_rows,"gate_rows":doh_rows},"alerts":mal_rows,"duration_seconds":elapsed,"model_inference_seconds":model_time,"metrics":metrics,"label_column":label_col,"preview":head})
            except Exception as e:
                return self.send_json({"error":str(e)},500)
        if self.path.startswith("/api/review/"):
            try:
                pid=int(self.path.rsplit("/",1)[-1]); data=json.loads(self.rfile.read(int(self.headers.get("Content-Length",0)) or 0)); reviewed=1 if data.get("reviewed") else 0
                with connect() as c: c.execute("UPDATE predictions SET reviewed=? WHERE id=?",(reviewed,pid))
                return self.send_json({"ok":True})
            except Exception as e:return self.send_json({"error":str(e)},400)
        return self.send_json({"error":"Unknown endpoint"},404)

    def do_DELETE(self):
        if not mutation_origin_allowed(self.headers.get("Host", ""), self.headers.get("Origin"), self.server.server_port):
            return self.send_json({"error":"Cross-origin or non-loopback mutation request rejected"},403)
        if self.path.startswith("/api/session/"):
            sid=self.path.rsplit("/",1)[-1]
            with connect() as c: c.execute("DELETE FROM predictions WHERE session_id=?",(sid,)); c.execute("DELETE FROM investigation_reviews WHERE session_id=?",(sid,)); c.execute("DELETE FROM sessions WHERE id=?",(sid,))
            return self.send_json({"ok":True})
        return self.send_json({"error":"Unknown endpoint"},404)


def main():
    init_db()
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765); a=p.parse_args()
    if not is_loopback_bind_host(a.host):
        p.error("DoH Sentinel binds only to localhost or a loopback IP; network-wide binding is disabled")
    print("DoH Sentinel serving http://%s:%s"%(a.host,a.port),flush=True)
    ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()

if __name__=="__main__":main()
