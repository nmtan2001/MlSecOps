#!/usr/bin/env bash
set -euo pipefail

docker compose exec -T api python3 - <<'PY'
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import mlflow
from mlflow.tracking import MlflowClient

from happiness_ml.data import API_FEATURE_MAPPING, load_dataset, split_by_year
from happiness_ml.event_store import load_events
from happiness_ml.monitoring import load_champion_model, prepare_drift_datasets
from happiness_ml.training import DEFAULT_EXPERIMENT, REGISTERED_MODEL


def http_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"http://127.0.0.1:8000/{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=180) as response:
        assert response.status == 200
        return json.load(response)


for url in (
    "http://127.0.0.1:8000/health", "http://127.0.0.1:8000/docs",
    "http://mlflow:5000/", "http://dashboard:8501/_stcore/health",
):
    with urlopen(url, timeout=10) as response:
        assert response.status == 200, url

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
client = MlflowClient()
before = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
training = http_json("train", {})
assert training["promoted"] is False, training
assert client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version == before.version

source = Path(os.environ["HAPPINESS_DATA_PATH"])
samples = split_by_year(load_dataset(source)).validation.dropna().head(5)
results = []
for _, row in samples.iterrows():
    payload = {key: row[column] for key, column in API_FEATURE_MAPPING.items()}
    payload["year"] = int(payload["year"])
    prediction = http_json("predict", payload)
    assert math.isfinite(prediction["prediction"]), prediction
    assert prediction["model_version"] == before.version, prediction
    results.append(prediction)
assert len(results) == 5

try:
    http_json("predict", {"country_name": "Hungary", "year": 2021})
except HTTPError as error:
    assert error.code == 422
else:
    raise AssertionError("Incomplete prediction request was accepted")

events = load_events(Path(os.environ["API_EVENT_DATABASE"]))
for result, endpoint in [(training, "train"), *((item, "predict") for item in results)]:
    event = next(item for item in events if item["request_id"] == result["request_id"])
    assert event["status"] == "completed", event
    assert event["endpoint"] == endpoint
    assert event["response"] == result
    runs = client.search_runs(
        experiment_ids=[client.get_experiment_by_name(DEFAULT_EXPERIMENT).experiment_id],
        filter_string=f"tags.request_id = '{result['request_id']}'",
    )
    assert len(runs) == 1
    with tempfile.TemporaryDirectory() as destination:
        for kind in ("requests", "responses"):
            artifact = client.download_artifacts(
                runs[0].info.run_id, f"api/{kind}/{result['request_id']}.json", destination,
            )
            content = json.loads(Path(artifact).read_text())
            assert content["request_id"] == result["request_id"]
            if kind == "responses":
                assert content["response"] == result
            else:
                assert content["request"] == event["request"]

version, model = load_champion_model(os.environ["MLFLOW_TRACKING_URI"], REGISTERED_MODEL)
datasets = prepare_drift_datasets(source, events, version, model)
assert len(datasets.current) >= 5
print(json.dumps({
    "status": "passed", "champion_version": version, "promotion_blocked": True,
    "successful_predictions": len(results), "matching_drift_events": len(datasets.current),
    "artifacts_verified": True,
}, indent=2))
PY

docker compose exec -T dashboard python3 - <<'PY'
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("apps/drift_dashboard.py").run(timeout=120)
assert not app.exception, app.exception
assert not app.error, app.error
iframes = app.get("iframe")
assert len(iframes) == 1, "Evidently report must allow JavaScript in an iframe"
assert "<script" in iframes[0].proto.srcdoc, "Interactive report scripts are missing"
assert len(app.dataframe) == 1, "Latest prediction table is missing"
print("Streamlit produced the interactive Evidently report and predictions table")
PY

docker compose exec -T airflow python3 - <<'PY'
from airflow.models import DagBag

dag_bag = DagBag(dag_folder="/opt/airflow/dags", include_examples=False)
assert not dag_bag.import_errors, dag_bag.import_errors
dag = dag_bag.get_dag("world_happiness_guarded_retraining")
assert dag is not None, "Scheduled retraining DAG is missing"
assert [task.task_id for task in dag.tasks] == ["train_via_api"]
print("Airflow parsed the scheduled retraining DAG successfully")
PY
