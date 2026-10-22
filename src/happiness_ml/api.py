"""REST API for model training and Life Ladder predictions."""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sklearn.pipeline import Pipeline

from happiness_ml.data import API_FEATURE_MAPPING, FEATURE_COLUMNS
from happiness_ml.event_store import save_event
from happiness_ml.training import DEFAULT_EXPERIMENT, REGISTERED_MODEL, run_training


LOGGER = logging.getLogger(__name__)
CHAMPION_ALIAS = "champion"


class ApiSettings(BaseModel):
    """Environment-backed runtime settings."""

    model_config = ConfigDict(frozen=True)

    tracking_uri: str = Field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    experiment: str = Field(default=DEFAULT_EXPERIMENT)
    model_name: str = Field(default=REGISTERED_MODEL)
    data_path: Path = Field(default_factory=lambda: Path(
        os.getenv("HAPPINESS_DATA_PATH", "data/raw/world_happiness_report_2005_2021.csv")
    ))
    event_database: Path = Field(default_factory=lambda: Path(
        os.getenv("API_EVENT_DATABASE", "data/api_events.sqlite")
    ))


class TrainingRequest(BaseModel):
    """Select the bundled dataset for a controlled retraining request."""

    model_config = ConfigDict(extra="forbid")

    dataset: Literal["world_happiness_report_2005_2021"] = "world_happiness_report_2005_2021"


class PredictionRequest(BaseModel):
    """Country-year indicators accepted by the prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    country_name: str = Field(min_length=1, max_length=120)
    year: int = Field(ge=2005)
    log_gdp_per_capita: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    social_support: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    healthy_life_expectancy_at_birth: float | None = Field(default=None, ge=0, le=120, allow_inf_nan=False)
    freedom_to_make_life_choices: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    generosity: float | None = Field(default=None, allow_inf_nan=False)
    perceptions_of_corruption: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    positive_affect: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    negative_affect: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    confidence_in_national_government: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @field_validator("country_name")
    @classmethod
    def country_name_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("country_name must not be blank")
        return normalized

    @model_validator(mode="after")
    def require_indicators(self) -> PredictionRequest:
        available = sum(
            getattr(self, name) is not None
            for name in API_FEATURE_MAPPING if name not in ("country_name", "year")
        )
        if available < 5:
            raise ValueError("At least 5 of the 9 indicators are required for a meaningful prediction")
        return self

    def to_features(self) -> pd.DataFrame:
        values = self.model_dump()
        row = {dataset_name: values[api_name] for api_name, dataset_name in API_FEATURE_MAPPING.items()}
        return pd.DataFrame([row], columns=pd.Index(FEATURE_COLUMNS))


class PredictionResponse(BaseModel):
    request_id: str
    prediction: float
    model_name: str
    model_version: str
    warning: str | None = None


class TrainingResponse(BaseModel):
    request_id: str
    best_model: str
    validation_mae: float
    run_id: str
    promoted: bool
    model_version: str | None
    previous_champion_mae: float | None


class MLOpsService:
    """Coordinate model operations, MLflow artifacts and durable API events."""

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def _start_event(self, request_id: str, endpoint: str, requested_at: str, request: dict[str, Any]) -> str:
        import mlflow

        save_event(
            self.settings.event_database,
            request_id=request_id,
            endpoint=endpoint,
            requested_at=requested_at,
            request=request,
            status="started",
        )
        mlflow.set_tracking_uri(self.settings.tracking_uri)
        mlflow.set_experiment(self.settings.experiment)
        with mlflow.start_run(run_name=f"api-{endpoint}-{request_id}") as run:
            mlflow.set_tag("api_endpoint", endpoint)
            mlflow.set_tag("request_id", request_id)
            mlflow.log_dict(
                {"request_id": request_id, "requested_at": requested_at, "request": request},
                f"api/requests/{request_id}.json",
            )
            return str(run.info.run_id)

    def _finish_event(
        self,
        run_id: str,
        request_id: str,
        endpoint: str,
        requested_at: str,
        request: dict[str, Any],
        response: dict[str, Any],
        model_version: str | None,
    ) -> None:
        import mlflow

        with mlflow.start_run(run_id=run_id):
            mlflow.log_dict(
                {"request_id": request_id, "response": response},
                f"api/responses/{request_id}.json",
            )
            if model_version is not None:
                mlflow.set_tag("model_version", model_version)
        save_event(
            self.settings.event_database,
            request_id=request_id,
            endpoint=endpoint,
            requested_at=requested_at,
            request=request,
            response=response,
            model_version=model_version,
            status="completed",
        )

    def _fail_event(
        self,
        run_id: str | None,
        request_id: str,
        endpoint: str,
        requested_at: str,
        request: dict[str, Any],
        error: Exception,
    ) -> None:
        failure = {"error_type": type(error).__name__}
        save_event(
            self.settings.event_database,
            request_id=request_id,
            endpoint=endpoint,
            requested_at=requested_at,
            request=request,
            response=failure,
            status="failed",
        )
        if run_id is None:
            return
        try:
            import mlflow

            with mlflow.start_run(run_id=run_id):
                mlflow.log_dict({"request_id": request_id, "error": failure}, f"api/errors/{request_id}.json")
        except Exception:
            LOGGER.exception("Could not log failure artifact for API request %s", request_id)

    def train(self, request_id: str, request: dict[str, Any]) -> TrainingResponse:
        endpoint = "train"
        requested_at = datetime.now(timezone.utc).isoformat()
        run_id: str | None = None
        try:
            run_id = self._start_event(request_id, endpoint, requested_at, request)
            result = run_training(
                self.settings.data_path,
                self.settings.tracking_uri,
                experiment=self.settings.experiment,
                registry_name=self.settings.model_name,
            )
            response = TrainingResponse(
                request_id=request_id,
                best_model=result.best_model,
                validation_mae=result.validation_mae,
                run_id=result.run_id,
                promoted=result.promoted,
                model_version=result.model_version,
                previous_champion_mae=result.previous_champion_mae,
            )
            self._finish_event(
                run_id, request_id, endpoint, requested_at, request, response.model_dump(mode="json"),
                result.model_version,
            )
            return response
        except Exception as error:
            self._fail_event(run_id, request_id, endpoint, requested_at, request, error)
            raise

    def predict(self, request_id: str, request: PredictionRequest) -> PredictionResponse:
        endpoint = "predict"
        requested_at = datetime.now(timezone.utc).isoformat()
        payload = request.model_dump(mode="json")
        run_id: str | None = None
        try:
            run_id = self._start_event(request_id, endpoint, requested_at, payload)
            import mlflow.sklearn as mlflow_sklearn
            from mlflow.exceptions import MlflowException
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            try:
                version = client.get_model_version_by_alias(self.settings.model_name, CHAMPION_ALIAS)
            except MlflowException as error:
                if error.error_code == "RESOURCE_DOES_NOT_EXIST":
                    raise ModelUnavailableError("Champion model is not registered") from error
                raise
            # Pin inference to the resolved version if a retrain changes the alias.
            model = cast(Pipeline, mlflow_sklearn.load_model(f"models:/{self.settings.model_name}/{version.version}"))
            predictions = np.asarray(model.predict(request.to_features()), dtype=float).reshape(-1)
            if predictions.size != 1 or not np.isfinite(predictions[0]):
                raise ValueError("Champion model returned an invalid prediction")
            response = PredictionResponse(
                request_id=request_id,
                prediction=float(predictions[0]),
                model_name=self.settings.model_name,
                model_version=str(version.version),
                warning=("The year is outside the 2005-2021 dataset; this prediction extrapolates "
                         "beyond observed years.") if request.year > 2021 else None,
            )
            self._finish_event(
                run_id, request_id, endpoint, requested_at, payload, response.model_dump(mode="json"),
                response.model_version,
            )
            return response
        except Exception as error:
            self._fail_event(run_id, request_id, endpoint, requested_at, payload, error)
            raise


class ModelUnavailableError(RuntimeError):
    """Raised when a Champion model has not been registered."""


def create_app(settings: ApiSettings | None = None, service: MLOpsService | None = None) -> FastAPI:
    """Build the HTTP application with injectable settings and model operations."""
    configured = settings or ApiSettings()
    operations = service or MLOpsService(configured)
    application = FastAPI(title="World Happiness API", version="0.1.0")

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Any, error: RequestValidationError) -> JSONResponse:
        details = []
        for item in error.errors():
            cleaned = dict(item)
            cleaned.pop("ctx", None)
            value = cleaned.get("input")
            if isinstance(value, float) and not math.isfinite(value):
                cleaned["input"] = "non-finite number"
            details.append(cleaned)
        return JSONResponse(status_code=422, content={"detail": details})

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/train", response_model=TrainingResponse)
    async def train(request: TrainingRequest) -> TrainingResponse:
        request_id = str(uuid4())
        try:
            return operations.train(request_id, request.model_dump(mode="json"))
        except Exception as error:
            LOGGER.exception("Training request %s failed", request_id)
            raise HTTPException(
                status_code=500,
                detail=f"Training failed; check server logs for request {request_id}",
            ) from error

    @application.post("/predict", response_model=PredictionResponse)
    async def predict(request: PredictionRequest) -> PredictionResponse:
        request_id = str(uuid4())
        try:
            return operations.predict(request_id, request)
        except ModelUnavailableError as error:
            LOGGER.warning("Prediction request %s has no Champion model", request_id)
            raise HTTPException(status_code=503, detail=str(error)) from error
        except Exception as error:
            LOGGER.exception("Prediction request %s failed", request_id)
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed; check server logs for request {request_id}",
            ) from error

    return application


app = create_app()
