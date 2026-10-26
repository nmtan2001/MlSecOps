"""Track candidate models and protect the registered champion from regression."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Sequence, cast

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

from happiness_ml.data import (
    FEATURE_COLUMNS, TARGET_COLUMN, TRAIN_END_YEAR, VALIDATION_END_YEAR, YEAR_COLUMN, load_dataset, split_by_year,
)
from happiness_ml.modeling import best_candidate, features_and_target, train_candidates


DEFAULT_EXPERIMENT = "world-happiness-regression"
REGISTERED_MODEL = "world-happiness-life-ladder"
CHAMPION_ALIAS = "champion"
MODEL_DEPENDENCIES = ("mlflow", "numpy", "pandas", "scikit-learn", "skops")


@dataclass(frozen=True)
class TrainingSummary:
    best_model: str
    validation_mae: float
    run_id: str
    promoted: bool
    model_version: str | None
    previous_champion_mae: float | None


def data_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def should_promote(candidate_mae: float, champion_mae: float | None, tolerance: float = 1e-6) -> bool:
    """Promote only if MAE strictly improves on the same validation observations."""
    if tolerance < 0:
        raise ValueError("Promotion tolerance must not be negative")
    if not math.isfinite(candidate_mae) or (champion_mae is not None and not math.isfinite(champion_mae)):
        raise ValueError("Promotion metrics must be finite")
    return champion_mae is None or candidate_mae < champion_mae - tolerance


def run_training(
    data_path: Path,
    tracking_uri: str,
    experiment: str = DEFAULT_EXPERIMENT,
    registry_name: str = REGISTERED_MODEL,
) -> TrainingSummary:
    """Log every candidate and register a winner only after validation checks."""
    import mlflow
    import mlflow.sklearn as mlflow_sklearn
    from mlflow.exceptions import MlflowException
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    splits = split_by_year(load_dataset(data_path))
    fingerprint = data_fingerprint(data_path)
    candidates = train_candidates(splits)
    winner = best_candidate(candidates)
    train_x, _ = features_and_target(splits.train)
    validation_x, validation_y = features_and_target(splits.validation)
    holdout_x, holdout_y = features_and_target(splits.test)
    holdout_predictions = np.asarray(winner.pipeline.predict(holdout_x), dtype=float)
    holdout_mae = float(mean_absolute_error(holdout_y, holdout_predictions))
    holdout_rmse = float(root_mean_squared_error(holdout_y, holdout_predictions))

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    model_uris: dict[str, str] = {}
    run_ids: dict[str, str] = {}

    for result in candidates:
        with mlflow.start_run(run_name=result.name) as run:
            mlflow.log_params({
                "model": result.name,
                **{f"model_{key}": value for key, value in result.parameters.items()},
                "dataset_sha256": fingerprint,
                "train_end_year": TRAIN_END_YEAR,
                "validation_end_year": VALIDATION_END_YEAR,
                "train_rows": len(splits.train),
                "validation_rows": len(splits.validation),
            })
            mlflow.log_metrics({
                "train_mae": result.train_mae,
                "train_rmse": result.train_rmse,
                "validation_mae": result.validation_mae,
                "validation_rmse": result.validation_rmse,
                "validation_train_mae_gap": result.validation_mae - result.train_mae,
            })
            if result.cv_mae is not None:
                mlflow.log_metric("temporal_cv_mae", result.cv_mae)
                mlflow.log_dict({
                    "scoring": "neg_mean_absolute_error",
                    "splits": "expanding train years, held-out whole year",
                    "trials": list(result.tuning_trials),
                }, "evaluation/tuning.json")
            mlflow.log_dict({
                "target": TARGET_COLUMN,
                "features": list(FEATURE_COLUMNS),
                "dataset_sha256": fingerprint,
                "training_years": [int(splits.train[YEAR_COLUMN].min()), TRAIN_END_YEAR],
                "validation_years": [TRAIN_END_YEAR + 1, VALIDATION_END_YEAR],
            }, "data/lineage.json")
            predictions = np.asarray(result.pipeline.predict(validation_x), dtype=float)
            mlflow.log_dict({
                "observations": [
                    {"year": int(year), "actual": float(actual), "prediction": float(predicted)}
                    for year, actual, predicted in zip(
                        splits.validation[YEAR_COLUMN], validation_y, predictions, strict=True
                    )
                ],
            }, "evaluation/validation_predictions.json")
            example = train_x.head(5).copy()
            integer_columns = example.select_dtypes(include=["integer"]).columns
            example = example.astype({column: "float64" for column in integer_columns})
            signature = infer_signature(example, result.pipeline.predict(example))
            logged = mlflow_sklearn.log_model(
                sk_model=result.pipeline,
                name=f"model_{result.name}",
                input_example=example,
                signature=signature,
                pip_requirements=[f"{package}=={installed_version(package)}" for package in MODEL_DEPENDENCIES],
                # Tree states are generated locally from validated source data, not external model files.
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"] if result.name == "random_forest"
                else ["numpy.dtype"],
            )
            model_uris[result.name] = logged.model_uri
            run_ids[result.name] = run.info.run_id

    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(registry_name, CHAMPION_ALIAS)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        champion = None

    champion_mae: float | None = None
    if champion is not None:
        previous_model = cast(Pipeline, mlflow_sklearn.load_model(f"models:/{registry_name}/{champion.version}"))
        previous_prediction = previous_model.predict(validation_x)
        champion_mae = float(mean_absolute_error(validation_y, previous_prediction))

    promoted = should_promote(winner.validation_mae, champion_mae)
    version = None
    if promoted:
        registered = mlflow.register_model(model_uris[winner.name], registry_name)
        version = str(registered.version)
        client.set_registered_model_alias(registry_name, CHAMPION_ALIAS, version)

    run_id = run_ids[winner.name]
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({
            "holdout_mae": holdout_mae,
            "holdout_rmse": holdout_rmse,
        })
        mlflow.log_dict({
            "holdout_years": [VALIDATION_END_YEAR + 1, int(splits.test[YEAR_COLUMN].max())],
            "rows": len(splits.test),
            "used_for_model_selection": False,
        }, "evaluation/holdout_summary.json")
        mlflow.log_dict({
            "candidate": winner.name,
            "candidate_validation_mae": winner.validation_mae,
            "previous_champion_mae": champion_mae,
            "promoted": promoted,
            "registered_version": version,
            "reason": "initial champion" if champion_mae is None else (
                "lower validation MAE" if promoted else "candidate did not improve validation MAE"
            ),
        }, "decisions/promotion.json")
        mlflow.set_tag("promoted", str(promoted).lower())

    return TrainingSummary(
        best_model=winner.name,
        validation_mae=winner.validation_mae,
        run_id=run_id,
        promoted=promoted,
        model_version=version,
        previous_champion_mae=champion_mae,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train candidates and track them in MLflow")
    parser.add_argument("--input", type=Path, default=Path("data/raw/world_happiness_report_2005_2021.csv"))
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args(argv)
    result = run_training(args.input, args.tracking_uri, experiment=args.experiment)
    print(json.dumps({
        "best_model": result.best_model,
        "validation_mae": result.validation_mae,
        "run_id": result.run_id,
        "promoted": result.promoted,
        "model_version": result.model_version,
        "previous_champion_mae": result.previous_champion_mae,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
