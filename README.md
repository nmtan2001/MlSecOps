# World Happiness MLOps

Semester project for supervised regression using the World Happiness Report 2005–2021 dataset.
The target is `Life Ladder` (0–10). The original dataset has 2,089 country-year records,
166 countries and 12 columns. Its source is the World Happiness Report dataset on Kaggle
(CC0, as described in the dataset-selection report).

## Phase 1: Data preparation

Requirements: Python 3.10 or later and uv. Install the exact locked development and runtime
dependencies with `uv sync --locked --all-groups`.

```bash
uv run --locked python3 -m happiness_ml.data \
  --input data/raw/world_happiness_report_2005_2021.csv \
  --output-dir data/processed
uv run --locked pytest -q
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
on training observations only. Candidates are DummyRegressor, Ridge, RBF-kernel SVR,
SVR tuned with GridSearchCV, and RandomForestRegressor. SVR tuning searches C, epsilon and
gamma using three expanding chronological folds drawn exclusively from 2005–2017. The full
2018–2019 validation period selects the winner by MAE (RMSE breaks ties); the 2020–2021
test period is held out for final evaluation. The locally trained Random Forest is serialized
using an explicit, reviewed skops type allowlist containing sklearn.tree._tree.Tree; do not
use these trust settings to load arbitrary third-party models.

Once the pinned dependencies, including MLflow 3.16.1, are installed, run:

```bash
uv run --locked python3 -m happiness_ml.training \
  --input data/raw/world_happiness_report_2005_2021.csv \
  --tracking-uri sqlite:///mlflow.db
uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` to inspect the `world-happiness-regression` experiment and
registered `world-happiness-life-ladder` model. The tracking URI can also be supplied through
`MLFLOW_TRACKING_URI` for an external MLflow tracking server. Each run records parameters,
training/validation MAE and RMSE, their MAE gap, the dataset SHA-256, a model artifact with an
input signature, data lineage and validation predictions. The tuned SVR run additionally logs
the temporal cross-validation MAE and every search trial. A large gap between train and
validation errors signals possible overfitting. The selected candidate saves the promotion
decision as an artifact. After the selection decision, its run also logs the 2020–2021
holdout MAE and RMSE for an independent check. Holdout metrics do not influence selection
or registry promotion. Saved model artifacts include the installed, pinned ML dependencies
to avoid environment inference failures in restricted runtimes.

Results on the fixed dataset split (lower MAE/RMSE is better):

| Candidate | Train MAE | Validation MAE | Validation RMSE |
| --- | ---: | ---: | ---: |
| Dummy baseline | 0.9288 | 0.9046 | 1.1136 |
| Ridge | 0.3030 | 0.3761 | 0.4873 |
| SVR, fixed parameters | 0.1017 | 0.2781 | 0.3692 |
| SVR, tuned | 0.1344 | **0.2682** | **0.3696** |
| Random Forest | 0.1447 | 0.3500 | 0.4772 |

The tuned SVR uses `C=10`, `epsilon=0.1`, `gamma=0.05`, and RBF kernel. Its temporal CV
MAE is 0.2848; the independent 2020–2021 holdout gives MAE 0.3123 and RMSE 0.4145.
The difference between train and validation errors indicates some overfitting. Tree-based
models did not improve validation MAE in these trials.

The model registry alias `champion` is created on the first run. On later runs, the current
champion and new candidate are evaluated against the same validation observations. The alias
is updated only if the candidate improves validation MAE by more than 0.000001; otherwise it
remains unchanged. This is a validation gate, not a guarantee of future production quality.

## REST API

Start the API after MLflow is available and a Champion model has been registered:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
uv run --locked uvicorn happiness_ml.api:app --host 127.0.0.1 --port 8000
```

Swagger UI is served at `http://127.0.0.1:8000/docs`. `GET /health` reports API status.
`POST /train` accepts `{}` or `{"dataset":"world_happiness_report_2005_2021"}` and returns
candidate metrics and promotion status. `POST /predict` accepts `country_name`, `year`, and
the nine socio-economic and wellbeing indicators in snake_case. At least five indicators must
be provided; missing indicators are imputed from training data. Share-like indicators must
fall within 0–1, life expectancy within 0–120, and log GDP per capita must be nonnegative.
Requests with only country and year are rejected because imputation would dominate the result.
The response includes the request ID, predicted Life Ladder, model name and exact Champion
version, and a warning when extrapolating beyond the last observed year (2021). Inference
loads the resolved registry version to avoid discrepancies if the Champion alias changes.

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
store is the durable input for the Evidently drift report. Configure
`HAPPINESS_DATA_PATH` and `API_EVENT_DATABASE` to change their file locations.

## Dataset versioning with DVC

DVC 3.67.1 with its S3 extra is pinned in the development dependencies. `dvc.yaml` defines the
reproducible `prepare` stage and `dvc.lock` records the source, code and processed-data hashes.
The three processed CSVs are stored in the DVC cache and shared S3 remote, rather than Git. The
source CSV remains in Git so CI can regenerate the data without AWS credentials.

```bash
uv run --locked dvc repro
uv run --locked dvc push
uv run --locked dvc pull
uv run --locked dvc status
```

The default `shared` remote uses `s3://mlsecops-deploy-bucket-2026/dvc/mlsecops-i0rbwb` in
`eu-north-1`. The initial push of all three processed CSVs has succeeded. Set the local AWS
profile in the ignored `.dvc/config.local` file on each machine:

```bash
uv run --locked dvc remote modify --local shared profile hocdaihoc
```

Replace `hocdaihoc` with your AWS profile name. The previous `local` remote remains available at
`../world-happiness-dvc-store` via `dvc push -r local`. S3 storage and request charges apply.
GitHub Actions reproduces the pipeline and publishes processed CSVs as a 30-day workflow artifact.
It does not push to S3 yet: the current AWS Organizations policy denies inspection/creation of the
GitHub OIDC provider needed for short-lived CI credentials. Local DVC push/pull uses the AWS CLI
profile above. Commit `dvc.lock` after intentional data changes.

## Quality checks

`uv run --locked pytest -q` runs preprocessing, model selection, API, monitoring and event-store tests,
with coverage measured over both `src/` and `tests/`. The configured minimum is 95%, including
branch coverage. `uv run --locked flake8 src tests apps airflow` checks PEP 8 with a 120-character line limit.
`npx --yes pyright@1.1.414 src` uses the requested strict settings and the project's `.venv`.
GitHub Actions also reproduces the DVC pipeline and tests the running Docker Compose stack.

The Docker runtime dependency file is exported from `uv.lock`. After changing dependencies, run
`uv lock` and regenerate it with `uv export --frozen --no-dev --no-emit-project --no-annotate --no-hashes --output-file requirements-runtime.txt`.

Enable the repository's local pre-commit test and coverage hook with:

```bash
git config core.hooksPath .githooks
```

The GitHub Actions workflow runs tests, coverage, lint, typing, DVC preprocessing, a Docker
image build and an end-to-end Compose smoke test on pushes and pull requests.

## Docker Compose

With Docker Engine and Compose available, the MLflow, API and drift-dashboard stack starts with:

```bash
docker compose up --build
```

Compose starts MLflow, trains and registers the initial Champion, then starts the REST API and
Streamlit dashboard. Persistent named volumes retain MLflow's SQLite database/artifacts and
API request events across restarts. Open MLflow at `http://127.0.0.1:5000`, Swagger at
`http://127.0.0.1:8000/docs`, API health at `http://127.0.0.1:8000/health`, and the dashboard
at `http://127.0.0.1:8501`. Send at least five successful `/predict` requests to the active
Champion to populate the Evidently report. It compares validation-period features and Champion
predictions with matching production requests and predictions; events from older model
versions are excluded after promotion. The report runs inside an iframe so Evidently's
JavaScript can render the interactive charts. `docker compose down` stops services without removing
stored data; `docker compose down --volumes` removes it.

The Docker image installs the fully pinned runtime dependencies from `requirements-runtime.txt` and runs as a
non-root user. The training service exits after recording candidate metrics and registering
or retaining the Champion. The API starts only after training succeeds.

Verify the running stack with:

```bash
docker compose up -d --build --wait --wait-timeout 240
bash scripts/smoke_compose.sh
```

The smoke test calls `/train` and verifies that an equal-quality candidate leaves the Champion
unchanged. It sends five valid predictions, checks rejection of incomplete input, verifies the
SQLite events and downloads both request and response artifacts from MLflow. It then runs
the actual Streamlit app with AppTest, generates a real Evidently report and checks the report
iframe and prediction table. AppTest checks server output; screenshots still require a browser.

Screenshots of MLflow, the API, Compose, Streamlit/Evidently, Airflow, GitHub checks, tests,
Pyright, Git history, and local DVC status are committed under `screenshots/`. The latest
GitHub screenshot shows all four checks passing: test and Docker-build jobs each ran for both
the push and pull-request events. The “4 hours ago” label on the pull request is its age; the
captured jobs completed in 1–6 minutes. Compose was stopped after screenshots were captured.

Before Moodle submission, export [SUBMISSION_REPORT.md](SUBMISSION_REPORT.md) as a one-page PDF
and package it with the three processed CSVs in the Neptun-named ZIP. If the instructor cannot
access GitHub, include a separate full-project ZIP with `.git/`. GitHub Actions keeps processed
CSV artifacts for 30 days. An AWS Organizations SCP blocks configuring the GitHub OIDC provider
for direct CI access to the shared DVC S3 remote; the local DVC status screenshot does not check
S3. See the report for evidence and submission notes.

## Airflow scheduled retraining

Docker Compose starts an Airflow 2.10.5 standalone service at `http://localhost:8081`
(local host only). The `world_happiness_guarded_retraining` DAG runs every Monday at
03:00 UTC, or can be triggered manually from the Airflow dashboard. Its task invokes
the existing `POST /train` API, reusing MLflow promotion checks. The DAG lives in
`airflow/dags/`, and its task logic in `src/happiness_ml/airflow_jobs.py`.
Airflow starts after the REST API is healthy. Standalone SQLite mode is intended for
course demonstrations, not a high-availability deployment. The first run creates an
admin account with a generated password; retrieve it from the Airflow container logs
or the password file announced during initialization. Do not commit credentials.

## AI assistance

OpenAI Codex assisted with implementation, tests, Docker configuration and documentation.
Generated changes were reviewed and covered by local tests; GitHub Actions is configured to run
the tests, coverage, lint, typing and Docker build checks.
