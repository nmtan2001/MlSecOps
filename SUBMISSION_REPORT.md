# World Happiness MLOps — Submission Report

**Student:** Ngo Minh Tan · **Neptun:** I0RBWB · **Date:** 2026-10-26<br>
**Repository:** <https://github.com/nmtan2001/MlSecOps> · **Evidence:** `screenshots/`

## Project

The project predicts **Life Ladder** from the World Happiness Report 2005–2021 dataset (2,089 country-year rows, 166 countries). It validates and chronologically splits the data into train (2005–2017), validation (2018–2019), and holdout (2020–2021) sets. Imputation and encoding are fitted on training data.

Dummy, Ridge, SVR, tuned SVR, and Random Forest models are compared. Time-aware GridSearchCV tuning and MLflow record experiments, metrics, artifacts, and model versions. A validation-MAE promotion gate keeps the current Champion when a candidate does not improve it. The tuned SVR achieved validation MAE **0.2682** and holdout MAE **0.3123**; improving these values is not the project assessment target.

FastAPI provides `POST /train` and `POST /predict`; both log MLflow artifacts, and prediction requests and outputs are recorded for monitoring. Evidently drift reports appear in Streamlit. DVC versions processed data. Docker Compose starts the local stack with one command; Airflow schedules guarded weekly retraining.

## Verification and evidence

The latest local checks passed: **81 tests**, **99.58% coverage**, Flake8, and Pyright strict (**0 errors**). Compose end-to-end checks exercised both endpoints, validation, MLflow artifacts, and the Evidently report. The GitHub screenshot shows **4/4 checks passed** (push and pull-request test and Docker-build jobs). The branch had at least **50 non-merge commits** when captured.

Screenshots `01`–`05`, `07`–`09`, and `15` show MLflow, successful API calls, Compose, Streamlit/Evidently, and Airflow. Optional evidence: API validation (`06`), GitHub checks (`10`, `16`), test coverage (`11`), Pyright (`12`), Git history (`13`), and local DVC status (`14`). The Compose services were stopped after capture; the persistent local volumes were retained. CLI evidence (`07`, `11`–`14`) is rendered from actual command output because this environment has no desktop terminal display.

## Notes for submission

- The DVC remote is `s3://mlsecops-deploy-bucket-2026/dvc/mlsecops-i0rbwb` in `eu-north-1`. The initial processed-data upload succeeded with the local AWS profile. GitHub Actions publishes processed CSVs as a 30-day run artifact; an AWS Organizations SCP prevents configuring the GitHub OIDC provider for CI access. Screenshot `14` confirms local DVC status only, not a live S3 check.
- Airflow uses standalone SQLite for the course demonstration, not a highly available deployment. The Airflow screenshot records a successful DAG run.
- Upload `I0RBWB.zip` to Moodle with this report exported as `I0RBWB.pdf` (one page) and `data/processed/{train,validation,test}.csv`. If the instructor cannot access GitHub, include a separate project ZIP with its `.git/` directory. Screenshots are committed under `screenshots/`.
- OpenAI Codex assisted with implementation, tests, Docker configuration, and documentation; generated changes were reviewed and locally validated.
