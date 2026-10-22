"""Persist API inputs and predictions for later drift analysis."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def save_event(
    database_path: Path,
    *,
    request_id: str,
    endpoint: str,
    requested_at: str,
    request: dict[str, Any],
    status: str,
    response: dict[str, Any] | None = None,
    model_version: str | None = None,
) -> None:
    """Insert or update one endpoint event without losing its original request."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS api_events (
                request_id TEXT PRIMARY KEY,
                endpoint TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                request_json TEXT NOT NULL,
                response_json TEXT,
                model_version TEXT,
                status TEXT NOT NULL
            )"""
        )
        connection.execute(
            """INSERT INTO api_events (
                request_id, endpoint, requested_at, request_json, response_json, model_version, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(request_id) DO UPDATE SET
                response_json = excluded.response_json,
                model_version = excluded.model_version,
                status = excluded.status""",
            (
                request_id,
                endpoint,
                requested_at,
                json.dumps(request, sort_keys=True, allow_nan=False),
                json.dumps(response, sort_keys=True, allow_nan=False) if response is not None else None,
                model_version,
                status,
            ),
        )


def load_events(database_path: Path) -> list[dict[str, Any]]:
    """Return persisted events in request order for drift-report inputs."""
    if not database_path.exists():
        return []
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT request_id, endpoint, requested_at, request_json, response_json,
                      model_version, status
               FROM api_events ORDER BY requested_at, request_id"""
        ).fetchall()
    return [
        {
            "request_id": row["request_id"],
            "endpoint": row["endpoint"],
            "requested_at": row["requested_at"],
            "request": json.loads(row["request_json"]),
            "response": json.loads(row["response_json"]) if row["response_json"] else None,
            "model_version": row["model_version"],
            "status": row["status"],
        }
        for row in rows
    ]
