"""Test REST validation, service behavior, MLflow events and failure handling."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import happiness_ml.api as api
from happiness_ml.training import TrainingSummary


class FakeMlflowError(Exception):
    def __init__(self, error_code: str) -> None:
        self.error_code = error_code
        super().__init__(error_code)


class FakeModel:
    def __init__(self, prediction: float = 6.2) -> None:
        self.prediction = prediction
        self.received: pd.DataFrame | None = None

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.received = features.copy()
        return np.array([self.prediction])


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "runs": [], "tags": [], "artifacts": [], "uri": None, "experiment": None,
        "version": "3", "alias_error": None, "model": FakeModel(), "start_error": None,
        "loaded_model_uri": None,
        "error_artifact_error": False,
    }
    library = ModuleType("mlflow")
    library.__path__ = []
    sklearn = ModuleType("mlflow.sklearn")
    exceptions = ModuleType("mlflow.exceptions")
    tracking = ModuleType("mlflow.tracking")

    @contextmanager
    def start_run(run_name: str | None = None, run_id: str | None = None) -> Iterator[SimpleNamespace]:
        if state["start_error"] is not None:
            raise state["start_error"]
        identifier = run_id or f"api-run-{len(state['runs']) + 1}"
        state["runs"].append((run_name, identifier))
        yield SimpleNamespace(info=SimpleNamespace(run_id=identifier))

    class FakeClient:
        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            if state["alias_error"] is not None:
                raise FakeMlflowError(state["alias_error"])
            return SimpleNamespace(version=state["version"])

    library.set_tracking_uri = lambda uri: state.__setitem__("uri", uri)
    library.set_experiment = lambda name: state.__setitem__("experiment", name)
    library.start_run = start_run
    library.set_tag = lambda key, value: state["tags"].append((key, value))

    def log_dict(value: dict[str, Any], path: str) -> None:
        if state["error_artifact_error"] and path.startswith("api/errors/"):
            raise RuntimeError("artifact storage unavailable")
        state["artifacts"].append((path, value))

    library.log_dict = log_dict
    library.sklearn = sklearn
    sklearn.load_model = lambda uri: state.update({"loaded_model_uri": uri}) or state["model"]
    exceptions.MlflowException = FakeMlflowError
    tracking.MlflowClient = FakeClient
    for module in (library, sklearn, exceptions, tracking):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


@pytest.fixture
def settings(tmp_path: Path) -> api.ApiSettings:
    return api.ApiSettings(
        tracking_uri="sqlite:///test.db",
        data_path=tmp_path / "dataset.csv",
        event_database=tmp_path / "events.sqlite",
    )


class StubService:
    def train(self, request_id: str, request: dict[str, Any]) -> api.TrainingResponse:
        return api.TrainingResponse(
            request_id=request_id,
            best_model="ridge",
            validation_mae=0.4,
            run_id="training-run",
            promoted=True,
            model_version="2",
            previous_champion_mae=None,
        )

    def predict(self, request_id: str, request: api.PredictionRequest) -> api.PredictionResponse:
        return api.PredictionResponse(
            request_id=request_id,
            prediction=6.2,
            model_name="world-happiness-life-ladder",
            model_version="2",
        )


def client_request(
    application: api.FastAPI,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    async def send_request() -> Any:
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://testserver") as client:
            kwargs: dict[str, Any] = {}
            if payload is not None:
                kwargs = {
                    "content": json.dumps(payload, allow_nan=True),
                    "headers": {"content-type": "application/json"},
                }
            return await client.request(method, path, **kwargs)

    return asyncio.run(send_request())


def valid_request() -> dict[str, Any]:
    return {
        "country_name": " Example ",
        "year": 2021,
        "log_gdp_per_capita": 9.2,
        "social_support": 0.8,
        "healthy_life_expectancy_at_birth": 67.0,
        "freedom_to_make_life_choices": 0.7,
        "generosity": 0.1,
        "perceptions_of_corruption": 0.2,
        "positive_affect": 0.6,
        "negative_affect": 0.3,
        "confidence_in_national_government": None,
    }


def test_health_and_train_endpoints() -> None:
    application = api.create_app(service=StubService())
    assert client_request(application, "GET", "/health").json() == {"status": "ok"}
    response = client_request(application, "POST", "/train", {})
    assert response.status_code == 200
    assert response.json()["best_model"] == "ridge"
    assert response.json()["request_id"]


def test_predict_endpoint_response() -> None:
    response = client_request(api.create_app(service=StubService()), "POST", "/predict", valid_request())
    assert response.status_code == 200
    assert response.json()["prediction"] == 6.2
    assert response.json()["model_version"] == "2"


@pytest.mark.parametrize(
    "payload",
    [
        {"country_name": "   ", "year": 2020},
        {"country_name": "X", "year": 2000},
        {"country_name": "Finland", "year": 2022},
        {**valid_request(), "social_support": None, "log_gdp_per_capita": None,
         "positive_affect": None, "negative_affect": None},
        {**valid_request(), "unexpected": 1},
        {**valid_request(), "social_support": float("nan")},
        {**valid_request(), "social_support": 1.5},
        {**valid_request(), "positive_affect": -0.2},
        {**valid_request(), "healthy_life_expectancy_at_birth": 200},
    ],
)
def test_prediction_validation(payload: dict[str, Any]) -> None:
    response = client_request(api.create_app(service=StubService()), "POST", "/predict", payload)
    assert response.status_code == 422


def test_non_finite_json_returns_safe_validation_error() -> None:
    response = client_request(
        api.create_app(service=StubService()), "POST", "/predict",
        {**valid_request(), "social_support": float("nan")},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["input"] == "non-finite number"


def test_training_request_rejects_unknown_dataset() -> None:
    response = client_request(
        api.create_app(service=StubService()), "POST", "/train", {"dataset": "other"},
    )
    assert response.status_code == 422


class FailingService(StubService):
    def predict(self, request_id: str, request: api.PredictionRequest) -> api.PredictionResponse:
        raise RuntimeError("internal implementation detail")


def test_endpoint_errors_do_not_leak_details() -> None:
    application = api.create_app(service=FailingService())
    endpoint = next(route.endpoint for route in application.routes if getattr(route, "path", None) == "/predict")
    with pytest.raises(api.HTTPException) as result:
        asyncio.run(endpoint(api.PredictionRequest.model_validate(valid_request())))
    assert result.value.status_code == 500
    assert "internal implementation detail" not in result.value.detail


class FailingTrainingService(StubService):
    def train(self, request_id: str, request: dict[str, Any]) -> api.TrainingResponse:
        raise RuntimeError("internal training detail")


def test_training_endpoint_error_does_not_leak_details() -> None:
    application = api.create_app(service=FailingTrainingService())
    endpoint = next(route.endpoint for route in application.routes if getattr(route, "path", None) == "/train")
    with pytest.raises(api.HTTPException) as result:
        asyncio.run(endpoint(api.TrainingRequest()))
    assert result.value.status_code == 500
    assert "internal training detail" not in result.value.detail


def test_missing_champion_returns_service_unavailable() -> None:
    class MissingModelService(StubService):
        def predict(self, request_id: str, request: api.PredictionRequest) -> api.PredictionResponse:
            raise api.ModelUnavailableError("Champion model is not registered")

    application = api.create_app(service=MissingModelService())
    endpoint = next(route.endpoint for route in application.routes if getattr(route, "path", None) == "/predict")
    with pytest.raises(api.HTTPException) as result:
        asyncio.run(endpoint(api.PredictionRequest.model_validate(valid_request())))
    assert result.value.status_code == 503


def test_feature_mapping_preserves_missing_values() -> None:
    request = api.PredictionRequest.model_validate(valid_request())
    frame = request.to_features()
    assert frame.loc[0, "Country name"] == "Example"
    assert pd.isna(frame.loc[0, "Confidence in national government"])
    assert "Life Ladder" not in frame.columns


def test_prediction_allows_partially_missing_data() -> None:
    payload = valid_request()
    payload.update({"year": 2022, "social_support": None, "generosity": None,
                    "perceptions_of_corruption": None})
    response = client_request(api.create_app(service=StubService()), "POST", "/predict", payload)
    assert response.status_code == 200
    request = api.PredictionRequest.model_validate(payload)
    assert request.to_features().loc[0, "Year"] == 2022


def test_real_prediction_response_warns_for_extrapolated_year(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    request = api.PredictionRequest.model_validate({**valid_request(), "year": 2022})
    result = api.MLOpsService(settings).predict("future-1", request)
    assert result.warning is not None
    assert "2021" in result.warning


def test_service_prediction_logs_mlflow_artifacts_and_sqlite(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    service = api.MLOpsService(settings)
    request_id = "predict-001"
    request = api.PredictionRequest.model_validate(valid_request())
    response = service.predict(request_id, request)
    assert response.prediction == 6.2
    assert fake_mlflow["uri"] == settings.tracking_uri
    assert fake_mlflow["model"].received is not None
    assert fake_mlflow["loaded_model_uri"] == "models:/world-happiness-life-ladder/3"
    assert fake_mlflow["model"].received.loc[0, "Country name"] == "Example"
    paths = [path for path, _ in fake_mlflow["artifacts"]]
    assert f"api/requests/{request_id}.json" in paths
    assert f"api/responses/{request_id}.json" in paths
    from happiness_ml.event_store import load_events

    event = load_events(settings.event_database)[0]
    assert event["status"] == "completed"
    assert event["response"]["prediction"] == 6.2


def test_service_training_logs_request_and_response(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "run_training", lambda *args, **kwargs: TrainingSummary(
        "ridge", 0.4, "train-001", False, None, 0.5,
    ))
    response = api.MLOpsService(settings).train("train-request-1", {"dataset": "world_happiness_2005_2021"})
    assert response.model_version is None
    paths = [path for path, _ in fake_mlflow["artifacts"]]
    assert "api/requests/train-request-1.json" in paths
    assert "api/responses/train-request-1.json" in paths


def test_missing_champion_is_recorded_as_failed_event(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    fake_mlflow["alias_error"] = "RESOURCE_DOES_NOT_EXIST"
    service = api.MLOpsService(settings)
    with pytest.raises(api.ModelUnavailableError):
        service.predict("missing-champion", api.PredictionRequest.model_validate(valid_request()))
    from happiness_ml.event_store import load_events

    event = load_events(settings.event_database)[0]
    assert event["status"] == "failed"
    assert event["response"] == {"error_type": "ModelUnavailableError"}
    assert "api/errors/missing-champion.json" in [path for path, _ in fake_mlflow["artifacts"]]


def test_unexpected_model_registry_error_is_raised(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    fake_mlflow["alias_error"] = "INTERNAL_ERROR"
    with pytest.raises(FakeMlflowError, match="INTERNAL_ERROR"):
        api.MLOpsService(settings).predict(
            "registry-error", api.PredictionRequest.model_validate(valid_request()),
        )


def test_training_failure_is_recorded(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(*args: Any, **kwargs: Any) -> TrainingSummary:
        raise RuntimeError("failed")

    monkeypatch.setattr(api, "run_training", fail_training)
    with pytest.raises(RuntimeError, match="failed"):
        api.MLOpsService(settings).train("training-error", {"dataset": "world_happiness_2005_2021"})
    from happiness_ml.event_store import load_events

    event = load_events(settings.event_database)[0]
    assert event["status"] == "failed"
    assert event["response"] == {"error_type": "RuntimeError"}


def test_event_start_failure_still_records_input(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    fake_mlflow["start_error"] = RuntimeError("tracking unavailable")
    with pytest.raises(RuntimeError, match="tracking unavailable"):
        api.MLOpsService(settings).predict(
            "tracking-error", api.PredictionRequest.model_validate(valid_request()),
        )
    from happiness_ml.event_store import load_events

    event = load_events(settings.event_database)[0]
    assert event["status"] == "failed"
    assert event["response"] == {"error_type": "RuntimeError"}


def test_failure_artifact_error_is_logged_and_preserved(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings, caplog: pytest.LogCaptureFixture,
) -> None:
    fake_mlflow["alias_error"] = "RESOURCE_DOES_NOT_EXIST"
    fake_mlflow["error_artifact_error"] = True
    with pytest.raises(api.ModelUnavailableError):
        api.MLOpsService(settings).predict(
            "artifact-error", api.PredictionRequest.model_validate(valid_request()),
        )
    assert "Could not log failure artifact" in caplog.text


def test_mlflow_failure_is_recorded(
    fake_mlflow: dict[str, Any], settings: api.ApiSettings,
) -> None:
    fake_mlflow["model"].prediction = float("nan")
    service = api.MLOpsService(settings)
    with pytest.raises(ValueError, match="invalid prediction"):
        service.predict("invalid-output", api.PredictionRequest.model_validate(valid_request()))
    from happiness_ml.event_store import load_events

    assert load_events(settings.event_database)[0]["status"] == "failed"


def test_settings_read_runtime_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("HAPPINESS_DATA_PATH", "/app/data/input.csv")
    monkeypatch.setenv("API_EVENT_DATABASE", "/app/data/events.sqlite")
    settings = api.ApiSettings()
    assert settings.tracking_uri == "http://mlflow:5000"
    assert settings.data_path == Path("/app/data/input.csv")
    assert settings.event_database == Path("/app/data/events.sqlite")


def test_response_json_is_serializable() -> None:
    response = api.PredictionResponse(
        request_id="req", prediction=6.2, model_name="model", model_version="1",
    )
    assert json.loads(response.model_dump_json())["prediction"] == 6.2
