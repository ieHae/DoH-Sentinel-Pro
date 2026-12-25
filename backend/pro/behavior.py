"""Transparent, source-row-linked investigation clusters for local analysis sessions.

Clusters are triage aids derived from model predictions and observed source/time
metadata. They are not confirmed incidents or severity estimates.
"""
from __future__ import print_function

import hashlib
import json
from datetime import datetime, timezone


def _metadata(row):
    value = row.get("metadata", row.get("metadata_json", {}))
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    return value if isinstance(value, dict) else {}


def _timestamp(value):
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    try:
        number = float(text)
        if number > 1e12:
            number /= 1000.0
        if number > 0:
            dt = datetime.fromtimestamp(number, tz=timezone.utc)
            return dt.timestamp(), dt.isoformat().replace("+00:00", "Z")
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                dt = None
        if dt is None:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.isoformat().replace("+00:00", "Z")


def _probability(row):
    value = row.get("l2_probability", row.get("prediction_probability"))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if 0.0 <= value <= 1.0 else None


def build_investigations(rows, session_id, model_id, reviews=None,
                         gap_seconds=600, max_related_flows=50):
    """Group same-source-host flows into 10-minute clusters with predicted alerts.

    All source rows are kept linked by row index in the response. No predictions
    are changed and no label is inferred from an IP address or port.
    """
    if gap_seconds <= 0:
        raise ValueError("gap_seconds must be positive")
    reviews = reviews or {}
    hosts = {}
    for raw in rows:
        row = dict(raw)
        meta = _metadata(row)
        row_index = int(row.get("row_index", row.get("id", 0)))
        source_ip = meta.get("SourceIP", meta.get("source_ip"))
        dest_ip = meta.get("DestinationIP", meta.get("destination_ip"))
        host = str(source_ip or dest_ip or "").strip()
        # Without endpoint metadata, preserve an alert as a one-row case rather
        # than pretending unrelated rows share a host.
        host_key = host if host else "__missing_endpoint_row_%d" % row_index
        prediction = row.get("l2_label", row.get("prediction", ""))
        if prediction in (None, "") and str(row.get("l1_label", "")).strip().lower() in ("non-doh", "nondoh"):
            prediction = "Non-DoH"
        timestamp = _timestamp(meta.get("TimeStamp", meta.get("timestamp")))
        row.update({"_meta": meta, "_row_index": row_index, "_host": host,
                    "_prediction": str(prediction or "Unknown / Needs Review"),
                    "_probability": _probability(row), "_timestamp": timestamp})
        hosts.setdefault(host_key, []).append(row)

    cases = []
    for host_key, host_rows in hosts.items():
        valid_times = all(row["_timestamp"] is not None for row in host_rows)
        ordered = sorted(host_rows, key=lambda row: (row["_timestamp"][0], row["_row_index"])) if valid_times else sorted(host_rows, key=lambda row: row["_row_index"])
        clusters = []
        for row in ordered:
            if valid_times and clusters:
                prior_time = clusters[-1][-1]["_timestamp"][0]
                if row["_timestamp"][0] - prior_time > gap_seconds:
                    clusters.append([])
            if not clusters:
                clusters.append([])
            clusters[-1].append(row)

        for cluster in clusters:
            alert_rows = [row for row in cluster if row["_prediction"].lower() in
                          ("malicious", "suspected malicious", "unknown", "unknown / needs review")]
            if not alert_rows:
                continue
            first_index = min(row["_row_index"] for row in cluster)
            stable_host = host_key if host else "missing-endpoint"
            digest = hashlib.sha256((str(session_id) + "\x1f" + stable_host +
                                     "\x1f" + str(first_index)).encode("utf-8")).hexdigest()[:20]
            probabilities = [row["_probability"] for row in alert_rows if row["_probability"] is not None]
            timestamps = [row["_timestamp"] for row in cluster if row["_timestamp"] is not None]
            destinations = sorted(set(str(row["_meta"].get("DestinationIP", row["_meta"].get("destination_ip", ""))).strip()
                                      for row in cluster) - {""})
            label_counts = {}
            for row in cluster:
                label_counts[row["_prediction"]] = label_counts.get(row["_prediction"], 0) + 1
            related = []
            for row in cluster[:max_related_flows]:
                meta = row["_meta"]
                related.append({"row_index": row["_row_index"],
                                "prediction": row["_prediction"],
                                "probability": row["_probability"],
                                "source_ip": meta.get("SourceIP", meta.get("source_ip")),
                                "destination_ip": meta.get("DestinationIP", meta.get("destination_ip")),
                                "timestamp": row["_timestamp"][1] if row["_timestamp"] else meta.get("TimeStamp")})
            review = reviews.get(digest, {})
            cases.append({
                "incident_id": "INV-" + digest.upper(), "case_key": digest,
                "session_id": str(session_id), "model_version": str(model_id),
                "triage_type": "prediction_correlation_cluster",
                "claim_boundary": "Investigation aid only; a model prediction is not a confirmed compromise or severity judgment.",
                "host": host or None, "related_destinations": destinations,
                "first_seen": min(timestamps, key=lambda item: item[0])[1] if timestamps else None,
                "last_seen": max(timestamps, key=lambda item: item[0])[1] if timestamps else None,
                "timestamp_basis": "CSV timestamp metadata" if timestamps else "timestamp unavailable; grouped by source row session and host only",
                "related_flow_count": len(cluster), "alert_flow_count": len(alert_rows),
                "prediction_counts": label_counts,
                "confidence_max": max(probabilities) if probabilities else None,
                "confidence_mean": sum(probabilities) / len(probabilities) if probabilities else None,
                "evidence": ["%d model-flagged flow(s) within this host/time cluster" % len(alert_rows),
                             "Related model outputs: " + ", ".join("%s=%d" % item for item in sorted(label_counts.items()))],
                "review_status": review.get("review_status", "open"),
                "analyst_notes": review.get("notes", ""),
                "related_flows": related,
                "related_flows_truncated": len(cluster) > len(related),
            })
    cases.sort(key=lambda item: (item["last_seen"] or "", item["incident_id"]), reverse=True)
    return cases


if __name__ == "__main__":
    import unittest
    unittest.main()
