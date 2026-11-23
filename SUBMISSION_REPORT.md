# World Happiness MLOps

Ngo Minh Tan · Neptun code I0RBWB · 26 October 2026

[GitHub repository](https://github.com/nmtan2001/MlSecOps)

## Project overview

The project predicts Life Ladder scores from World Happiness Report data for 2005 through 2021. The processed files are `train.csv` for 2005 through 2017, `validation.csv` for 2018 and 2019, and `test.csv` for 2020 and 2021.

The FastAPI endpoints `POST /train` and `POST /predict` log requests and responses to MLflow. Streamlit displays an Evidently drift report based on logged prediction requests and outputs. Airflow schedules retraining every week. The training pipeline replaces the registered champion only when the candidate lowers the validation mean absolute error by more than 0.000001.

## Verification and screenshots

All 81 local tests passed with 99.58% coverage. Flake8 passed, and Pyright reported zero errors in strict mode. GitHub Actions built the Docker image and ran a Compose smoke test that checked both API endpoints, MLflow artifacts, and the Evidently report.

The repository stores the evidence in [screenshots/](https://github.com/nmtan2001/MlSecOps/tree/main/screenshots).

- Images 01 through 03 show MLflow experiments, metrics, and the model registry.
- Images 04 and 05 show HTTP 200 responses for `/train` and `/predict` in Swagger.
- Image 07 shows four healthy services and the trainer's exit code of 0 in the Docker Compose terminal.
- Images 08 and 09 show the Evidently drift report in Streamlit.
- Image 15 shows two successful Airflow runs.

## Technical remarks

DVC uploaded the processed data to S3 using a local AWS profile. An AWS Organizations policy blocked setup of the OpenID Connect provider for GitHub Actions. GitHub Actions regenerates the CSVs from the source data in Git and publishes them as a workflow artifact. Docker Compose starts locally without AWS credentials.

Airflow runs in standalone mode with SQLite. The optional images 11 through 14 are renderings of recorded command output.
