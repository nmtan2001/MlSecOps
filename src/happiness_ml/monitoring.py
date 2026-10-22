"""Prepare Evidently drift reports from historical data and logged API predictions."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, cast

import numpy as np
import pandas as pd

from happiness_ml.data import API_FEATURE_MAPPING, FEATURE_COLUMNS, load_dataset, split_by_year


PREDICTION_COLUMN = "Predicted Life Ladder"
MINIMUM_CURRENT_ROWS = 5
CHAMPION_ALIAS = "champion"


class Predictor(Protocol):
    """The prediction interface needed to produce a historical baseline."""

    def predict(self, features: pd.DataFrame) -> Any:
        """Return model outputs for the supplied feature rows."""


@dataclass(frozen=True)
class DriftDatasets:
    """Reference and production observations with matching feature columns."""

    reference: pd.DataFrame
    current: pd.DataFrame
    model_version: str


def load_champion_model(tracking_uri: str, registry_name: str) -> tuple[str, Predictor]:
    """Load the registered Champion and return its version with the model."""
    import mlflow
    import mlflow.sklearn as mlflow_sklearn
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    version = client.get_model_version_by_alias(registry_name, CHAMPION_ALIAS)
    model = cast(Predictor, mlflow_sklearn.load_model(f"models:/{registry_name}/{version.version}"))
    return str(version.version), model


def prepare_drift_datasets(
    data_path: Path,
    events: Sequence[dict[str, Any]],
    model_version: str,
    model: Predictor,
) -> DriftDatasets:
    """Build comparable validation and API datasets for the active model version."""
    splits = split_by_year(load_dataset(data_path))
    reference_features = splits.validation.loc[:, FEATURE_COLUMNS].reset_index(drop=True)
    reference_predictions = np.asarray(model.predict(reference_features), dtype=float).reshape(-1)
    if reference_predictions.size != len(reference_features) or not np.isfinite(reference_predictions).all():
        raise ValueError("Champion model returned invalid reference predictions")

    reference = reference_features.copy()
    reference[PREDICTION_COLUMN] = reference_predictions
    current_rows = _current_rows(events, model_version)
    current = pd.DataFrame(current_rows, columns=pd.Index([*FEATURE_COLUMNS, PREDICTION_COLUMN]))
    return DriftDatasets(reference=reference, current=current, model_version=model_version)


def _current_rows(events: Sequence[dict[str, Any]], model_version: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in events:
        if (
            event.get("endpoint") != "predict"
            or event.get("status") != "completed"
            or event.get("model_version") != model_version
        ):
            continue
        request = event.get("request")
        response = event.get("response")
        if not isinstance(request, dict) or not isinstance(response, dict):
            continue

        country = request.get("country_name")
        year = request.get("year")
        prediction = response.get("prediction")
        if not isinstance(country, str) or not country.strip() or not isinstance(year, int) or year < 2005:
            continue
        if not isinstance(prediction, (int, float)) or not math.isfinite(float(prediction)):
            continue

        row: dict[str, Any] = {
            API_FEATURE_MAPPING["country_name"]: country.strip(),
            API_FEATURE_MAPPING["year"]: year,
        }
        valid = True
        for api_name, dataset_name in API_FEATURE_MAPPING.items():
            if api_name in {"country_name", "year"}:
                continue
            value = request.get(api_name)
            if value is None:
                row[dataset_name] = None
            elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                row[dataset_name] = float(value)
            else:
                valid = False
                break
        if valid:
            row[PREDICTION_COLUMN] = float(prediction)
            rows.append(row)
    return rows


def create_drift_report_html(reference: pd.DataFrame, current: pd.DataFrame) -> str:
    """Render an Evidently data-drift report for a sufficiently large current sample."""
    if len(current) < MINIMUM_CURRENT_ROWS:
        raise ValueError(f"At least {MINIMUM_CURRENT_ROWS} completed Champion predictions are required")
    if list(reference.columns) != list(current.columns):
        raise ValueError("Reference and current data must have the same columns in the same order")

    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset()])
    evaluation = report.run(current_data=current, reference_data=reference)
    with tempfile.TemporaryDirectory() as temporary_directory:
        html_path = Path(temporary_directory) / "drift-report.html"
        evaluation.save_html(str(html_path))
        return html_path.read_text(encoding="utf-8")
