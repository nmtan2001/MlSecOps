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

`dvc.yaml` defines the reproducible `prepare` stage. Once the DVC CLI is available, initialize
DVC and track the source CSV, run `dvc repro`, and configure a reachable DVC remote before
removing the source CSV from Git. A DVC remote has not yet been configured; the source CSV is
currently kept in Git to make this initial phase reproducible.

## Quality checks

`pytest -q` runs preprocessing validation, chronological splitting, CLI and real-dataset tests,
with coverage measured over both `src/` and `tests/`. The configured minimum is 95%, including
branch coverage. `pyproject.toml` also defines the requested Pyright strict settings. Flake8
uses a 120-character line limit once the lint tool is installed.

Enable the repository's local pre-commit test and coverage hook with:

```bash
git config core.hooksPath .githooks
```

The GitHub Actions workflow runs the same tests on pushes and pull requests. Additional lint,
typing and Docker image-build checks will be added with their corresponding components.

## Remaining phases

FastAPI `/train` and `/predict`, request/prediction artifacts, Docker Compose, CI lint/typing
and image builds, Evidently, Streamlit and optional Airflow are planned for subsequent
implementation phases. The MLflow integration is implemented but has not yet been tested
against a running server in this environment.
