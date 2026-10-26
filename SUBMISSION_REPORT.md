# World Happiness MLOps — Semester Submission Report

**Student:** Ngo Minh Tan · **Neptun code:** I0RBWB · **Report date:** 2026-10-26<br>
**GitHub repository:** <https://github.com/nmtan2001/MlSecOps><br>
**Screenshot location:** `screenshots/` at the repository root (images **to be added by student**).<br>
**Submission deadline:** 2026-12-06, 23:59.

## Project and implemented pipeline

The project predicts **Life Ladder** using the World Happiness Report 2005–2021 dataset
(2,089 country-year records, 166 countries). Data is validated and split chronologically:
**train** 2005–2017 (1,568 rows), **validation** 2018–2019 (286), and **holdout**
2020–2021 (235). Missing-value imputation and feature encoding are fitted on training data.

The system compares Dummy, Ridge, SVR, tuned SVR and Random Forest. **GridSearchCV**
uses time-aware folds; **MLflow** tracks model parameters, metrics, artifacts and registry
versions. A validation-MAE promotion gate retains the existing `champion` when retraining
does not improve it. **FastAPI** exposes `POST /train` and `POST /predict` with input
validation; prediction requests/responses are saved as MLflow artifacts and logged in SQLite.
**Evidently** generates drift reports in **Streamlit**. **DVC** versions the preprocessed
dataset; **Docker Compose** launches the stack with `docker compose up --build`.
**Airflow** schedules guarded retraining weekly. GitHub Actions runs quality and Compose
checks and publishes processed-data artifacts.

## Measured results and local verification

The tuned RBF SVR (`C=10`, `epsilon=0.1`, `gamma=0.05`) achieved **train MAE 0.1344**,
**validation MAE 0.2682**, **validation RMSE 0.3696**, **holdout MAE 0.3123**, and
**holdout RMSE 0.4145**. Validation MAE improved by about **3.6%** against untuned SVR.
The train/validation error gap indicates potential overfitting; holdout performance is worse
than validation. The last verified MLflow Champion was **version 2**.

Current code checks: **81 tests passed**, **99.58% coverage** (source and tests),
**Flake8 passed**, **Pyright strict: 0 errors**, Docker Compose and end-to-end smoke tests
passed (including `/train`, `/predict`, model promotion guard, logged artifacts, and an
Evidently report). The feature branch contains **at least 50 commits**. Its GitHub Actions PR workflow
passed on 2026-10-26.

## Screenshot evidence — TO BE CAPTURED AND ADDED BY STUDENT

Save real screenshots in the repository's `screenshots/` folder and commit them.
The paths below are the intended locations; **the files do not exist yet**.

| Evidence | Planned files in `screenshots/` | What to capture |
| --- | --- | --- |
| MLflow | `01-mlflow-experiments.png`, `02-mlflow-metrics.png`, `03-mlflow-registry.png` | Runs, tuned SVR metrics/artifacts, registered Champion at <http://localhost:5000>. |
| REST API | `04-api-train.png`, `05-api-predict.png` | Successful requests and responses for both endpoints in <http://localhost:8000/docs>. |
| Docker Compose | `07-docker-compose.png` | `docker compose ps --all`: healthy services and trainer exit code 0. |
| Streamlit / Evidently | `08-streamlit-dashboard.png`, `09-evidently-report.png` | Running dashboard and populated drift report at <http://localhost:8501>. |
| Airflow | `15-airflow.png` | Dashboard at <http://localhost:8081>, with a successful `world_happiness_guarded_retraining` run. |

Optional additional evidence: `06-api-validation.png` (HTTP 422), `10-ci-pipeline.png`
(successful hosted GitHub Actions run), `11-tests-coverage.png`, `12-pyright.png`,
`13-git-commits.png` and `14-dvc.png`.

**[AIRFLOW SCREENSHOT REQUIRED — STUDENT TO ADD]** `screenshots/15-airflow.png`:
show `world_happiness_guarded_retraining` at <http://localhost:8081> with its latest
successful scheduled task run.

## Incomplete technical work and important remarks

- **DVC shared remote:** `s3://mlsecops-deploy-bucket-2026/dvc/mlsecops-i0rbwb` in `eu-north-1`.
  The initial upload of the three processed CSVs succeeded using the local AWS profile. GitHub
  Actions still uses its 30-day artifact; an AWS Organizations SCP denies inspection/creation of
  the GitHub OIDC provider needed for Actions to synchronize directly with S3.
- **GitHub Actions:** The PR workflow for commit `8994879` passed tests, coverage, Flake8,
  Pyright, DVC preprocessing, Docker build and the Compose end-to-end smoke test on 2026-10-26.
  It uploaded the processed CSVs as a 30-day workflow artifact.
- **Airflow:** Implemented as a weekly scheduled DAG that calls the guarded `/train` API.
  Compose startup and a successful scheduled run have been verified locally. Airflow uses
  standalone SQLite mode for the course demo, not a highly available deployment.
- **Submission evidence — pending.** Screenshots above still need to be captured and
  committed; instructor GitHub access must be checked.

**Final packaging:** submit `I0RBWB.zip` containing this report exported as a
**one-page PDF** (`I0RBWB.pdf`) and the preprocessed dataset files
(`data/processed/train.csv`, `validation.csv`, `test.csv`). If the instructor cannot
access the GitHub repository, also include a separate full-project ZIP **including `.git/`**.
OpenAI Codex assisted with code, tests, Docker setup and documentation; output was reviewed
and locally validated.
