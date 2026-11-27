"""Local SQLite pilot imports and idempotent submitted results."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .data import DataError, fingerprint, validate
from .grading import grade

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS submissions (
    session_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
    learner_id TEXT NOT NULL,
    attempt_sha256 TEXT NOT NULL,
    result_json TEXT NOT NULL,
    submitted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def connect(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        with conn:
            yield conn
    finally:
        conn.close()


def _import(conn, dataset: dict) -> dict:
    summary = validate(dataset)
    existing = conn.execute(
        "SELECT sha256 FROM datasets WHERE dataset_id=?", (dataset["dataset_id"],)
    ).fetchone()
    if existing and existing[0] != summary["sha256"]:
        raise DataError("Dataset ID already exists with different content; use a new versioned ID")
    conn.execute(
        "INSERT OR IGNORE INTO datasets VALUES (?, ?, ?, ?)",
        (dataset["dataset_id"], summary["sha256"], dataset["kind"],
         json.dumps(dataset, ensure_ascii=False)),
    )
    return summary


def import_dataset(path: str | Path, dataset: dict) -> dict:
    with connect(path) as conn:
        return _import(conn, dataset)


def submit(path: str | Path, dataset: dict, attempt: dict,
           session_id: str, learner_id: str = "local-demo") -> dict:
    if not session_id.strip() or not learner_id.strip():
        raise DataError("Session and learner IDs must not be empty")
    result = grade(dataset, attempt)
    digest = fingerprint(attempt)
    with connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        _import(conn, dataset)
        previous = conn.execute(
            "SELECT dataset_id, learner_id, attempt_sha256, result_json "
            "FROM submissions WHERE session_id=?", (session_id,)
        ).fetchone()
        if previous:
            if previous[:3] != (dataset["dataset_id"], learner_id, digest):
                raise DataError("Submitted session is immutable; use a new session ID for a redo")
            return {"session_id": session_id, "already_submitted": True,
                    "result": json.loads(previous[3])}
        conn.execute(
            "INSERT INTO submissions(session_id,dataset_id,learner_id,attempt_sha256,result_json) "
            "VALUES (?,?,?,?,?)",
            (session_id, dataset["dataset_id"], learner_id, digest,
             json.dumps(result, ensure_ascii=False)),
        )
        return {"session_id": session_id, "already_submitted": False, "result": result}

