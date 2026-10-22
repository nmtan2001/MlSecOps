# World Happiness MLOps

Semester project for supervised regression using the World Happiness Report 2005–2021 dataset.
The target is `Life Ladder` (0–10). The original dataset has 2,089 country-year records,
166 countries and 12 columns. Its source is the World Happiness Report dataset on Kaggle
(CC0, as described in the dataset-selection report).

## Phase 1: Data preparation

Requirements: Python 3.10 or later and the dependencies in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 -m happiness_ml.data \
  --input data/raw/world_happiness_report_2005_2021.csv \
  --output-dir data/processed
pytest -q
```

The pipeline validates all columns, converts numeric fields, removes accidental country-name
whitespace, rejects invalid targets and duplicate country-years, and sorts observations by
year and country. It writes these chronological partitions:

| File | Years | Rows |
| --- | --- | ---: |
| `data/processed/train.csv` | 2005–2017 | 1,568 |
| `data/processed/validation.csv` | 2018–2019 | 286 |
| `data/processed/test.csv` | 2020–2021 | 235 |

Numeric feature missing values remain empty in these CSVs. To prevent information leakage,
missing-value imputation and categorical encoding must be fitted on the training data inside
the model pipeline, then applied unchanged to validation, test and prediction inputs.
The test partition is reserved for final evaluation, not model promotion decisions.

## Phase 2: Training and MLflow

The scikit-learn pipelines fit numeric median imputation, scaling and country one-hot encoding
on training observations only. Candidates are DummyRegressor, Ridge, Random Forest and
HistGradientBoosting. All use a fixed random seed where relevant. Candidate selection uses
validation MAE (and validation RMSE to break ties), keeping the test split untouched.

Once the pinned dependencies, including MLflow 3.16.1, are installed, run:

```bash
PYTHONPATH=src python3 -m happiness_ml.training \
  --input data/raw/world_happiness_report_2005_2021.csv \
  --tracking-uri sqlite:///mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` to inspect the `world-happiness-regression` experiment and
registered `world-happiness-life-ladder` model. The tracking URI can also be supplied through
`MLFLOW_TRACKING_URI` for an external MLflow tracking server. Each run records parameters,
training/validation MAE, validation RMSE, the dataset SHA-256, a model artifact with an input
signature, data lineage and validation predictions. The selected candidate also saves the
promotion decision as an artifact.

The model registry alias `champion` is created on the first run. On later runs, the current
champion and new candidate are evaluated against the same validation observations. The alias
is updated only if the candidate improves validation MAE by more than 0.000001; otherwise it
remains unchanged. This is a validation gate, not a guarantee of future production quality.

## REST API

Start the API after MLflow is available and a Champion model has been registered:

```bash
PYTHONPATH=src \
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
uvicorn happiness_ml.api:app --host 127.0.0.1 --port 8000
```

Swagger UI is served at `http://127.0.0.1:8000/docs`. `GET /health` reports API status.
`POST /train` accepts `{}` or `{"dataset":"world_happiness_report_2005_2021"}` and returns
candidate metrics and promotion status. `POST /predict` accepts `country_name`, `year`, and
the nine socio-economic and wellbeing indicators in snake_case; indicator values may be null
and are imputed by the fitted model pipeline. The response includes the request ID, predicted
Life Ladder, model name and Champion version.

For example:

```bash
curl -X POST http://127.0.0.1:8000/train \
  -H 'Content-Type: application/json' \
  -d '{}'

curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"country_name":"Hungary","year":2021,"log_gdp_per_capita":10.2,"social_support":0.8,"healthy_life_expectancy_at_birth":67.0,"freedom_to_make_life_choices":0.7,"generosity":0.0,"perceptions_of_corruption":0.8,"positive_affect":0.6,"negative_affect":0.3,"confidence_in_national_government":0.4}'
```

The API writes each request and response as separate MLflow artifacts and stores request
features, predictions, model version and status in `data/api_events.sqlite`. The SQLite event
store is the durable local input for the planned Evidently drift report. Configure
`HAPPINESS_DATA_PATH` and `API_EVENT_DATABASE` to change their file locations.

`dvc.yaml` defines the reproducible `prepare` stage. Once the DVC CLI is available, initialize
DVC and track the source CSV, run `dvc repro`, and configure a reachable DVC remote before
removing the source CSV from Git. A DVC remote has not yet been configured; the source CSV is
currently kept in Git to make this initial phase reproducible.

## Quality checks

`pytest -q` runs preprocessing, model selection, API and event-store tests,
with coverage measured over both `src/` and `tests/`. The configured minimum is 95%, including
branch coverage. `pyproject.toml` also defines the requested Pyright strict settings. Flake8
uses a 120-character line limit once the lint tool is installed.

Enable the repository's local pre-commit test and coverage hook with:

```bash
git config core.hooksPath .githooks
```

The GitHub Actions workflow runs the same tests on pushes and pull requests. Additional lint,
typing and Docker image-build checks will be added with the infrastructure components.

## Remaining phases

Docker Compose, CI lint/typing and image builds, Evidently, Streamlit and optional Airflow
remain planned. MLflow integration and REST endpoint logic have unit tests, but have not yet
been exercised against a running MLflow server in this environment.
