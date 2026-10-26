"""Verify the scheduled task uses the guarded training API."""

import io
import json
from typing import Any
from urllib.request import Request

import pytest

import happiness_ml.airflow_jobs as jobs


class FakeResponse(io.BytesIO):
    status: int

    def __init__(self, payload: Any, status: int = 200) -> None:
        super().__init__(json.dumps(payload).encode())
        self.status = status


def test_trigger_training_uses_configured_api(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[Request] = []
    payload = {"best_model": "svr_tuned", "promoted": False, "validation_mae": 0.2682}

    def respond(request: Request, timeout: int) -> FakeResponse:
        assert timeout == 600
        requests.append(request)
        return FakeResponse(payload)

    monkeypatch.setenv("HAPPINESS_API_URL", "http://api:8000/")
    monkeypatch.setattr(jobs, "urlopen", respond)
    assert jobs.trigger_training() == payload
    assert requests[0].full_url == "http://api:8000/train"
    assert requests[0].get_method() == "POST"
    assert requests[0].data == b"{}"


@pytest.mark.parametrize("payload", [
    [],
    {"best_model": "svr_tuned", "promoted": "no", "validation_mae": 0.2},
    {"best_model": "svr_tuned", "promoted": False},
])
def test_trigger_training_rejects_invalid_response(
    monkeypatch: pytest.MonkeyPatch, payload: Any,
) -> None:
    monkeypatch.setattr(jobs, "urlopen", lambda *args, **kwargs: FakeResponse(payload))
    with pytest.raises(ValueError, match="Training API"):
        jobs.trigger_training("http://example.test")


def test_trigger_training_rejects_failed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAPPINESS_API_URL", raising=False)
    monkeypatch.setattr(jobs, "urlopen", lambda *args, **kwargs: FakeResponse({}, status=503))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        jobs.trigger_training()
