"""Tests for durable request and prediction event persistence."""

import json
from pathlib import Path

import pytest

from happiness_ml.event_store import load_events, save_event


def test_event_lifecycle_and_drift_input(tmp_path: Path) -> None:
    database = tmp_path / "events" / "api.sqlite"
    request = {"country_name": "Example", "year": 2021}
    save_event(
        database,
        request_id="request-1",
        endpoint="predict",
        requested_at="2026-01-01T00:00:00+00:00",
        request=request,
        status="started",
    )
    save_event(
        database,
        request_id="request-1",
        endpoint="predict",
        requested_at="2026-01-01T00:00:00+00:00",
        request=request,
        response={"prediction": 6.2},
        model_version="1",
        status="completed",
    )
    events = load_events(database)
    assert len(events) == 1
    assert events[0]["request"] == request
    assert events[0]["response"] == {"prediction": 6.2}
    assert events[0]["model_version"] == "1"
    assert events[0]["status"] == "completed"


def test_events_are_ordered_and_missing_database_is_empty(tmp_path: Path) -> None:
    database = tmp_path / "events.sqlite"
    assert load_events(database) == []
    for request_id, timestamp in (("later", "2026-01-02"), ("earlier", "2026-01-01")):
        save_event(
            database,
            request_id=request_id,
            endpoint="predict",
            requested_at=timestamp,
            request={},
            response={},
            status="completed",
        )
    assert [event["request_id"] for event in load_events(database)] == ["earlier", "later"]


def test_non_finite_json_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        save_event(
            tmp_path / "events.sqlite",
            request_id="bad",
            endpoint="predict",
            requested_at="2026-01-01",
            request={"value": float("nan")},
            status="started",
        )
