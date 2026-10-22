"""Exercise MLflow orchestration using an in-memory tracking test double."""

from contextlib import contextmanager
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pytest

import happiness_ml.training as training
from happiness_ml.data import NUMERIC_FEATURES
from happiness_ml.modeling import ModelResult


class FakeMlflowError(Exception):
    def __init__(self, error_code: str) -> None:
        self.error_code = error_code
        super().__init__(error_code)


class ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "uri": None, "experiment": None, "runs": [], "models": [], "metrics": [],
        "parameters": [], "artifacts": [], "tags": [], "registered": [], "aliases": [],
        "champion": None, "champion_prediction": 5.5, "registry_error": None,
        "loaded_model_uri": None,
    }
    library = ModuleType("mlflow")
    library.__path__ = []
    sklearn = ModuleType("mlflow.sklearn")
    models = ModuleType("mlflow.models")
    tracking = ModuleType("mlflow.tracking")
    exceptions = ModuleType("mlflow.exceptions")

    @contextmanager
    def start_run(run_name: str | None = None, run_id: str | None = None) -> Iterator[SimpleNamespace]:
        identifier = run_id or f"run-{len(state['runs']) + 1}"
        state["runs"].append((run_name, identifier))
        yield SimpleNamespace(info=SimpleNamespace(run_id=identifier))

    def log_model(**kwargs: Any) -> SimpleNamespace:
        state["models"].append(kwargs)
        return SimpleNamespace(model_uri=f"models:/m-{kwargs['name']}")

    def register_model(uri: str, name: str) -> SimpleNamespace:
        state["registered"].append((uri, name))
        return SimpleNamespace(version="7")

    class FakeClient:
        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            if state["registry_error"] is not None:
                raise FakeMlflowError(state["registry_error"])
            if state["champion"] is None:
                raise FakeMlflowError("RESOURCE_DOES_NOT_EXIST")
            return SimpleNamespace(version=state["champion"])

        def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
            state["aliases"].append((name, alias, version))

    library.sklearn = sklearn
    library.set_tracking_uri = lambda uri: state.__setitem__("uri", uri)
    library.set_experiment = lambda name: state.__setitem__("experiment", name)
    library.start_run = start_run
    library.log_params = lambda params: state["parameters"].append(params)
    library.log_metrics = lambda metrics: state["metrics"].append(metrics)
    library.log_metric = lambda key, value: state["metrics"].append({key: value})
    library.log_dict = lambda data, path: state["artifacts"].append((path, data))
    library.set_tag = lambda key, value: state["tags"].append((key, value))
    library.register_model = register_model
    sklearn.log_model = log_model
    sklearn.load_model = lambda uri: state.update({"loaded_model_uri": uri}) or ConstantModel(
        state["champion_prediction"]
    )
    models.infer_signature = lambda x, y: "signature"
    tracking.MlflowClient = FakeClient
    exceptions.MlflowException = FakeMlflowError

    for module in (library, sklearn, models, tracking, exceptions):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


@pytest.fixture
def mocked_training(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    rows = []
    for year in (2017, 2018, 2020):
        row = {column: 0.5 for column in NUMERIC_FEATURES}
        row.update({"Country name": "Test", "Year": year, "Life Ladder": 5.5})
        rows.append(row)
    monkeypatch.setattr(training, "load_dataset", lambda path: pd.DataFrame(rows))
    fake_model = ConstantModel(5.5)
    monkeypatch.setattr(training, "train_candidates", lambda splits: [
        ModelResult("dummy", fake_model, 0.1, 0.15, 0.5, 0.6),
        ModelResult("ridge", fake_model, 0.1, 0.15, 0.2, 0.3),
    ])
    path = tmp_path / "source.csv"
    path.write_text("dataset content", encoding="utf-8")
    return path


def test_first_training_registers_champion(fake_mlflow: dict[str, Any], mocked_training: Path) -> None:
    summary = training.run_training(mocked_training, "sqlite:///test.db", experiment="test")
    assert summary.best_model == "ridge"
    assert summary.promoted
    assert summary.previous_champion_mae is None
    assert summary.model_version == "7"
    assert summary.run_id == "run-2"
    assert fake_mlflow["uri"] == "sqlite:///test.db"
    assert fake_mlflow["experiment"] == "test"
    assert len(fake_mlflow["models"]) == 2
    assert all(model["skops_trusted_types"] == ["numpy.dtype"] for model in fake_mlflow["models"])
    assert all(any(requirement.startswith("skops==") for requirement in model["pip_requirements"])
               for model in fake_mlflow["models"])
    assert len(fake_mlflow["metrics"]) == 3
    assert fake_mlflow["metrics"][0]["train_rmse"] == 0.15
    assert fake_mlflow["metrics"][0]["validation_train_mae_gap"] == pytest.approx(0.4)
    assert fake_mlflow["metrics"][2] == {"holdout_mae": 0.0, "holdout_rmse": 0.0}
    assert len(fake_mlflow["parameters"]) == 2
    assert len(fake_mlflow["registered"]) == 1
    assert fake_mlflow["aliases"] == [(training.REGISTERED_MODEL, "champion", "7")]
    assert fake_mlflow["tags"] == [("promoted", "true")]
    files = [path for path, _ in fake_mlflow["artifacts"]]
    assert files.count("data/lineage.json") == 2
    assert files.count("evaluation/validation_predictions.json") == 2
    assert "evaluation/holdout_summary.json" in files
    assert "decisions/promotion.json" in files
    assert fake_mlflow["models"][0]["input_example"].shape[0] == 1
    assert fake_mlflow["models"][0]["input_example"]["Year"].dtype == np.dtype("float64")


def test_tuned_model_logs_search_artifacts_and_tree_allowlist(
    fake_mlflow: dict[str, Any], mocked_training: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ConstantModel(5.5)
    monkeypatch.setattr(training, "train_candidates", lambda splits: [
        ModelResult("support_vector_tuned", model, 0.1, 0.15, 0.2, 0.3, 0.25,
                    {"C": 10.0, "gamma": 0.05}, ({"C": "10.0", "cv_mae": 0.25},)),
        ModelResult("random_forest", model, 0.1, 0.15, 0.4, 0.5),
    ])
    training.run_training(mocked_training, "sqlite:///test.db")
    assert fake_mlflow["models"][1]["skops_trusted_types"] == [
        "numpy.dtype", "sklearn.tree._tree.Tree",
    ]
    assert fake_mlflow["parameters"][0]["model_C"] == 10.0
    assert ("evaluation/tuning.json", {
        "scoring": "neg_mean_absolute_error",
        "splits": "expanding train years, held-out whole year",
        "trials": [{"C": "10.0", "cv_mae": 0.25}],
    }) in fake_mlflow["artifacts"]


def test_existing_better_champion_is_preserved(fake_mlflow: dict[str, Any], mocked_training: Path) -> None:
    fake_mlflow["champion"] = "2"
    result = training.run_training(mocked_training, "sqlite:///test.db")
    assert not result.promoted
    assert result.model_version is None
    assert result.previous_champion_mae == 0.0
    assert fake_mlflow["registered"] == []
    assert fake_mlflow["loaded_model_uri"] == f"models:/{training.REGISTERED_MODEL}/2"
    assert fake_mlflow["aliases"] == []
    assert fake_mlflow["tags"] == [("promoted", "false")]


def test_improved_candidate_replaces_champion(fake_mlflow: dict[str, Any], mocked_training: Path) -> None:
    fake_mlflow["champion"] = "2"
    fake_mlflow["champion_prediction"] = 1.0
    result = training.run_training(mocked_training, "sqlite:///test.db")
    assert result.promoted
    assert result.previous_champion_mae == 4.5
    assert fake_mlflow["aliases"] == [(training.REGISTERED_MODEL, "champion", "7")]


def test_registry_errors_are_not_suppressed(fake_mlflow: dict[str, Any], mocked_training: Path) -> None:
    fake_mlflow["registry_error"] = "INTERNAL_ERROR"
    with pytest.raises(FakeMlflowError, match="INTERNAL_ERROR"):
        training.run_training(mocked_training, "sqlite:///test.db")


def test_promotion_tolerance() -> None:
    assert training.should_promote(0.5, None)
    assert training.should_promote(0.4, 0.5)
    assert not training.should_promote(0.5, 0.5)
    assert not training.should_promote(0.4999999, 0.5)
    with pytest.raises(ValueError, match="tolerance"):
        training.should_promote(0.4, 0.5, -1)
    with pytest.raises(ValueError, match="finite"):
        training.should_promote(float("nan"), 0.5)
    with pytest.raises(ValueError, match="finite"):
        training.should_promote(0.4, float("inf"))


def test_data_fingerprint(mocked_training: Path) -> None:
    assert len(training.data_fingerprint(mocked_training)) == 64
    old_hash = training.data_fingerprint(mocked_training)
    mocked_training.write_text("updated", encoding="utf-8")
    assert training.data_fingerprint(mocked_training) != old_hash


def test_cli_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    summary = training.TrainingSummary("ridge", 0.2, "run-2", True, "7", None)
    monkeypatch.setattr(training, "run_training", lambda *args, **kwargs: summary)
    assert training.main(["--input", "data.csv", "--tracking-uri", "sqlite:///test.db"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["model_version"] == "7"
    assert output["promoted"] is True
