# World Happiness MLOps

Semester project for supervised regression using the World Happiness Report 2005–2021 dataset.
The target is `Life Ladder` (0–10). The original dataset has 2,089 country-year records,
166 countries and 12 columns. Its source is the World Happiness Report dataset on Kaggle
(CC0, as described in the dataset-selection report).

## Data preparation

Install Python 3.10 or later and uv. Run `uv sync --locked --all-groups` to install the
development and runtime dependencies from the lockfile.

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

The CSVs leave missing numeric values blank. The model pipeline fits imputation and categorical
encoding on the training data and applies the same transformations to validation, test, and
prediction inputs. The training pipeline uses the test partition only for final evaluation.

## Training and MLflow

The scikit-learn pipelines fit numeric median imputation, scaling and country one-hot encoding
on training observations only. Candidates are DummyRegressor, Ridge, RBF-kernel SVR,
SVR tuned with GridSearchCV, and RandomForestRegressor. SVR tuning searches C, epsilon and
gamma using three expanding folds within the 2005–2017 training period. The training pipeline
ranks candidates by mean absolute error (MAE) on the 2018–2019 validation set. It breaks ties
using root mean squared error (RMSE) and reserves the 2020–2021 test set for final evaluation.
The pipeline serializes the locally trained Random Forest with a skops allowlist that includes
`sklearn.tree._tree.Tree`. Use this allowlist only for models trained by this project.

Once the pinned dependencies, including MLflow 3.16.1, are installed, run:

```bash
uv run --locked python3 -m happiness_ml.training \
  --input data/raw/world_happiness_report_2005_2021.csv \
  --tracking-uri sqlite:///mlflow.db
uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` to inspect the `world-happiness-regression` experiment and
registered `world-happiness-life-ladder` model. Set `MLFLOW_TRACKING_URI` to use an external
MLflow server. Each run records parameters,
training/validation MAE and RMSE, their MAE gap, the dataset SHA-256, a model artifact with an
input signature, data lineage and validation predictions. The tuned SVR run also logs
the cross-validation MAE and every search trial. A large gap between train and validation
errors may indicate overfitting. The training pipeline records the promotion decision as an
artifact and logs the 2020–2021 test MAE and RMSE after selecting the candidate. Model artifacts
include the installed, pinned ML dependencies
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
MAE is 0.2848. On the 2020–2021 test set, its MAE is 0.3123 and its RMSE is 0.4145.
Its validation MAE is about twice its training MAE. Random Forest had a higher validation MAE
than the tuned SVR in these runs.

The training pipeline creates the model registry alias `champion` on the first run. On later
runs, it evaluates the current champion and the new candidate on the same validation
observations. It updates the alias only if the candidate lowers validation MAE by more than
0.000001.

## REST API

Start the API after MLflow is available and a Champion model has been registered:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
uv run --locked uvicorn happiness_ml.api:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs`. `GET /health` reports API status.
`POST /train` accepts `{}` or `{"dataset":"world_happiness_report_2005_2021"}` and returns
candidate metrics and promotion status. `POST /predict` accepts `country_name`, `year`, and
the nine socio-economic and wellbeing indicators in snake_case. At least five indicators must
be provided. The model imputes missing indicators using training data. Share-like indicators must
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
features, predictions, model version and status in `data/api_events.sqlite`. The Evidently
drift report uses these records. Configure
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
GitHub Actions reproduces the pipeline and stores the processed CSVs as a workflow artifact for
30 days. An AWS Organizations policy blocks inspection and creation of the OpenID Connect
provider needed for GitHub Actions to authenticate to S3. Use the AWS CLI profile above for
local DVC uploads and downloads. Commit `dvc.lock` after intentional data changes.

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
the Streamlit app with AppTest, generates an Evidently report, and checks the report iframe and
prediction table.

The repository stores screenshots and command output in [screenshots/](screenshots/).
[SUBMISSION_REPORT.md](SUBMISSION_REPORT.md) lists the evidence for each service.

For Moodle, put the one-page PDF and three processed CSVs in `I0RBWB.zip`. If the instructor
cannot access the GitHub repository, include a separate project ZIP with `.git/`.

## Airflow scheduled retraining

Docker Compose starts an Airflow 2.10.5 standalone service at `http://localhost:8081`
(local host only). The `world_happiness_guarded_retraining` DAG runs every Monday at
03:00 UTC, or can be triggered manually from the Airflow dashboard. Its task invokes
the existing `POST /train` API, reusing MLflow promotion checks. The DAG lives in
`airflow/dags/`, and its task logic in `src/happiness_ml/airflow_jobs.py`.
Airflow starts after the REST API is healthy. It runs in standalone mode with SQLite for
the course demo. The first run creates an
admin account with a generated password; retrieve it from the Airflow container logs
or the password file announced during initialization. Do not commit credentials.

## AI assistance

OpenAI Codex assisted with implementation, tests, Docker configuration and documentation.
The project changes were reviewed and checked with local tests.
