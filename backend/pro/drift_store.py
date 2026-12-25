"""Persistent, aggregate-only drift observations for the local Pro service."""
from __future__ import print_function

import math
import pathlib
import sqlite3


TABLE_SQL = """CREATE TABLE IF NOT EXISTS drift_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    run_id TEXT NOT NULL,
    schema TEXT NOT NULL,
    rows INTEGER NOT NULL CHECK (rows >= 0),
    unknown_rate REAL NOT NULL CHECK (unknown_rate >= 0 AND unknown_rate <= 1),
    drift_status TEXT NOT NULL,
    high_psi_features INTEGER NOT NULL CHECK (high_psi_features >= 0),
    attention_psi_features INTEGER NOT NULL CHECK (attention_psi_features >= 0),
    scored INTEGER NOT NULL CHECK (scored IN (0, 1))
)"""

EVENT_FIELDS = ("created_at", "run_id", "schema", "rows", "unknown_rate",
                "drift_status", "high_psi_features", "attention_psi_features", "scored")


def initialize(connection):
    connection.execute(TABLE_SQL)
    connection.execute("CREATE INDEX IF NOT EXISTS idx_drift_observations_id ON drift_observations(id)")


def _validated_values(event):
    if not isinstance(event, dict):
        raise ValueError("Drift observation must be a mapping")
    if any(name not in event for name in EVENT_FIELDS):
        raise ValueError("Drift observation is missing required aggregate fields")
    text_fields = ("created_at", "run_id", "schema", "drift_status")
    for name in text_fields:
        if not isinstance(event[name], str) or not event[name] or len(event[name]) > 128:
            raise ValueError("Invalid drift observation text field: " + name)
    count_fields = ("rows", "high_psi_features", "attention_psi_features")
    values = []
    for name in count_fields:
        value = event[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Invalid drift observation count: " + name)
        values.append(value)
    rate = event["unknown_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)) or not 0 <= float(rate) <= 1:
        raise ValueError("Invalid Unknown rate")
    return (event["created_at"], event["run_id"], event["schema"], values[0],
            float(rate), event["drift_status"], values[1], values[2],
            1 if bool(event["scored"]) else 0)


def append_observation(database_path, event, retain=100):
    """Persist only explicitly selected aggregates and prune to the newest retain rows."""
    if isinstance(retain, bool) or not isinstance(retain, int) or retain < 1 or retain > 1000:
        raise ValueError("Retention must be between 1 and 1000 observations")
    values = _validated_values(event)
    path = pathlib.Path(database_path)
    connection = sqlite3.connect(str(path), timeout=20)
    try:
        initialize(connection)
        cursor = connection.execute(
            "INSERT INTO drift_observations "
            "(created_at,run_id,schema,rows,unknown_rate,drift_status,high_psi_features,attention_psi_features,scored) "
            "VALUES (?,?,?,?,?,?,?,?,?)", values)
        observation_id = int(cursor.lastrowid)
        connection.execute(
            "DELETE FROM drift_observations WHERE id NOT IN "
            "(SELECT id FROM drift_observations ORDER BY id DESC LIMIT ?)", (retain,))
        connection.commit()
        return observation_id
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def recent_observations(database_path, limit=100):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 1000:
        raise ValueError("Limit must be between 1 and 1000 observations")
    path = pathlib.Path(database_path)
    if not path.is_file():
        return []
    connection = sqlite3.connect(str(path), timeout=20)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT id,created_at,run_id,schema,rows,unknown_rate,drift_status,"
            "high_psi_features,attention_psi_features,scored FROM ("
            "SELECT * FROM drift_observations ORDER BY id DESC LIMIT ?) ORDER BY id ASC", (limit,)).fetchall()
        result = []
        for row in rows:
            event = dict(row)
            event["scored"] = bool(event["scored"])
            result.append(event)
        return result
    finally:
        connection.close()
