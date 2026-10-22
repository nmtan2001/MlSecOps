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

MLflow experiment tracking and registry, model improvement gate, FastAPI `/train` and
`/predict`, request/prediction artifacts, Docker Compose, CI, Evidently, Streamlit and optional
Airflow are planned for subsequent implementation phases. They are not running yet.
