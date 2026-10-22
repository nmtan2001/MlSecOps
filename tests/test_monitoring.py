"""Tests for drift inputs and Evidently report generation."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from happiness_ml.data import API_FEATURE_MAPPING, DATA_COLUMNS, FEATURE_COLUMNS, NUMERIC_FEATURES
from happiness_ml.monitoring import (
    PREDICTION_COLUMN,
    create_drift_report_html,
    load_champion_model,
    prepare_drift_datasets,
)


def write_reference_data(path: Path) -> Path:
    rows = []
    for year in (2017, 2018, 2020):
        row: dict[str, Any] = {column: 0.5 for column in NUMERIC_FEATURES}
        row.update({"Country name": "Hungary", "Year": year, "Life Ladder": 6.0})
        rows.append(row)
    pd.DataFrame(rows, columns=DATA_COLUMNS).to_csv(path, index=False)
    return path


class FixedPredictor:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), 6.1)


def prediction_event(
    *,
    request: Any | None = None,
    response: Any | None = None,
    endpoint: str = "predict",
    status: str = "completed",
    model_version: str = "3",
) -> dict[str, Any]:
    payload = {key: 0.5 for key in API_FEATURE_MAPPING if key not in {"country_name", "year"}}
    payload.update({"country_name": " Hungary ", "year": 2021})
    return {
        "endpoint": endpoint,
        "status": status,
        "model_version": model_version,
        "request": payload if request is None else request,
        "response": {"prediction": 6.2} if response is None else response,
    }


def test_prepare_drift_datasets_uses_only_valid_active_champion_predictions(tmp_path: Path) -> None:
    source = write_reference_data(tmp_path / "reference.csv")
    invalid_features = {key: 0.5 for key in API_FEATURE_MAPPING if key not in {"country_name", "year"}}
    invalid_features.update({"country_name": "Hungary", "year": 2021, "social_support": "invalid"})
    events = [
        prediction_event(endpoint="train"),
        prediction_event(status="started"),
        prediction_event(model_version="2"),
        prediction_event(request=[]),
        prediction_event(request={"country_name": " ", "year": 2021}),
        prediction_event(request={"country_name": "Hungary", "year": True}),
        prediction_event(response={"prediction": float("inf")}),
        prediction_event(response={"prediction": "invalid"}),
        {**prediction_event(), "response": None},
        prediction_event(request=invalid_features),
        prediction_event(),
    ]

    result = prepare_drift_datasets(source, events, "3", FixedPredictor())

    assert result.model_version == "3"
    assert list(result.reference.columns) == [*FEATURE_COLUMNS, PREDICTION_COLUMN]
    assert len(result.reference) == 1
    assert result.reference[PREDICTION_COLUMN].tolist() == [6.1]
    assert len(result.current) == 1
    assert result.current["Country name"].tolist() == ["Hungary"]
    assert result.current["Social support"].tolist() == [0.5]
    assert result.current[PREDICTION_COLUMN].tolist() == [6.2]


def test_prepare_drift_datasets_keeps_nullable_features_and_empty_current_schema(tmp_path: Path) -> None:
    source = write_reference_data(tmp_path / "reference.csv")
    request = {key: 0.5 for key in API_FEATURE_MAPPING if key not in {"country_name", "year"}}
    request.update({"country_name": "Hungary", "year": 2021, "social_support": None})

    populated = prepare_drift_datasets(source, [prediction_event(request=request)], "3", FixedPredictor())
    empty = prepare_drift_datasets(source, [], "3", FixedPredictor())

    assert pd.isna(populated.current.loc[0, "Social support"])
    assert empty.current.empty
    assert list(empty.current.columns) == [*FEATURE_COLUMNS, PREDICTION_COLUMN]


@pytest.mark.parametrize("predictions", [np.array([]), np.array([float("nan")])])
def test_prepare_drift_datasets_rejects_invalid_reference_predictions(
    tmp_path: Path,
    predictions: np.ndarray,
) -> None:
    class InvalidPredictor:
        def predict(self, _features: pd.DataFrame) -> np.ndarray:
            return predictions

    with pytest.raises(ValueError, match="invalid reference predictions"):
        prepare_drift_datasets(
            write_reference_data(tmp_path / "reference.csv"), [], "3", InvalidPredictor()
        )


def test_create_drift_report_html_renders_evidently_output(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_html = "<html>drift report</html>"
    calls: dict[str, Any] = {}

    class FakeEvaluation:
        def save_html(self, path: str) -> None:
            Path(path).write_text(expected_html, encoding="utf-8")

    class FakeReport:
        def __init__(self, presets: list[object]) -> None:
            calls["presets"] = presets

        def run(self, *, current_data: pd.DataFrame, reference_data: pd.DataFrame) -> FakeEvaluation:
            calls["current"] = current_data
            calls["reference"] = reference_data
            return FakeEvaluation()

    evidently = ModuleType("evidently")
    setattr(evidently, "Report", FakeReport)
    presets = ModuleType("evidently.presets")
    setattr(presets, "DataDriftPreset", lambda: "data-drift")
    monkeypatch.setitem(sys.modules, "evidently", evidently)
    monkeypatch.setitem(sys.modules, "evidently.presets", presets)
    reference = pd.DataFrame({"value": [1, 2]})
    current = pd.DataFrame({"value": [3, 4, 5, 6, 7]})

    result = create_drift_report_html(reference, current)

    assert result == expected_html
    assert calls["presets"] == ["data-drift"]
    assert calls["current"] is current
    assert calls["reference"] is reference


def test_create_drift_report_html_rejects_small_or_misaligned_inputs() -> None:
    reference = pd.DataFrame({"value": [1]})
    with pytest.raises(ValueError, match="At least 5"):
        create_drift_report_html(reference, pd.DataFrame({"value": [1, 2, 3, 4]}))
    with pytest.raises(ValueError, match="same columns"):
        create_drift_report_html(reference, pd.DataFrame({"other": [1, 2, 3, 4, 5]}))


def test_load_champion_model_uses_registry_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    expected_model = object()

    class FakeClient:
        def __init__(self, *, tracking_uri: str) -> None:
            calls["client_uri"] = tracking_uri

        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            calls["alias"] = (name, alias)
            return SimpleNamespace(version=7)

    mlflow = ModuleType("mlflow")
    setattr(mlflow, "__path__", [])
    setattr(mlflow, "set_tracking_uri", lambda uri: calls.update({"tracking_uri": uri}))
    sklearn = ModuleType("mlflow.sklearn")
    setattr(sklearn, "load_model", lambda uri: calls.update({"model_uri": uri}) or expected_model)
    tracking = ModuleType("mlflow.tracking")
    setattr(tracking, "MlflowClient", FakeClient)
    setattr(mlflow, "sklearn", sklearn)
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.sklearn", sklearn)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)

    version, model = load_champion_model("http://mlflow:5000", "registered-happiness-model")

    assert version == "7"
    assert model is expected_model
    assert calls == {
        "tracking_uri": "http://mlflow:5000",
        "client_uri": "http://mlflow:5000",
        "alias": ("registered-happiness-model", "champion"),
        "model_uri": "models:/registered-happiness-model@champion",
    }
