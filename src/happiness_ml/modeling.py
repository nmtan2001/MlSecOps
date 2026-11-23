"""Fit regression models on training data and score them on validation data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from happiness_ml.data import COUNTRY_COLUMN, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN, YEAR_COLUMN, DataSplits


ModelName = Literal["dummy", "ridge", "support_vector", "support_vector_tuned", "random_forest"]
MODEL_NAMES: tuple[ModelName, ...] = (
    "dummy", "ridge", "support_vector", "support_vector_tuned", "random_forest",
)
SVR_SEARCH_SPACE: dict[str, list[float | str]] = {
    "model__C": [0.5, 2.0, 10.0, 30.0],
    "model__epsilon": [0.1, 0.2],
    "model__gamma": ["scale", 0.01, 0.05],
}


@dataclass(frozen=True)
class ModelResult:
    name: ModelName
    pipeline: Pipeline
    train_mae: float
    train_rmse: float
    validation_mae: float
    validation_rmse: float
    cv_mae: float | None = None
    parameters: dict[str, float | str | int] = field(default_factory=dict)
    tuning_trials: tuple[dict[str, float | str], ...] = ()


def build_pipeline(name: ModelName) -> Pipeline:
    """Build a pipeline that learns preprocessing during training."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, [YEAR_COLUMN, *NUMERIC_FEATURES]),
        ("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [COUNTRY_COLUMN]),
    ])
    if name == "dummy":
        regressor = DummyRegressor(strategy="median")
    elif name == "ridge":
        regressor = Ridge(alpha=10.0)
    elif name in ("support_vector", "support_vector_tuned"):
        regressor = SVR(C=10.0, epsilon=0.1, kernel="rbf")
    elif name == "random_forest":
        regressor = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, random_state=42, n_jobs=2)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Keep the Life Ladder target out of the model inputs."""
    return data.loc[:, FEATURE_COLUMNS], cast(pd.Series, data[TARGET_COLUMN])


def forward_year_splits(training: pd.DataFrame) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Validate on whole years and train on the years before each one."""
    years = sorted(int(year) for year in training[YEAR_COLUMN].unique())
    if len(years) < 6:
        raise ValueError("At least six distinct training years are needed for temporal CV")
    splits = []
    for year in years[-5::2]:
        train_rows = np.flatnonzero(training[YEAR_COLUMN].to_numpy() < year)
        validation_rows = np.flatnonzero(training[YEAR_COLUMN].to_numpy() == year)
        splits.append((train_rows, validation_rows))
    return splits


def _tuned_support_vector(
    training: pd.DataFrame, features: pd.DataFrame, target: pd.Series,
) -> tuple[Pipeline, float, tuple[dict[str, float | str], ...]]:
    search = GridSearchCV(
        build_pipeline("support_vector"), SVR_SEARCH_SPACE, scoring="neg_mean_absolute_error",
        cv=forward_year_splits(training), n_jobs=2, refit=True,
    )
    # sklearn 1.7 infers error_score as float although its API also accepts "raise".
    search.set_params(error_score="raise")
    search.fit(features, target)
    if search.best_estimator_ is None:
        raise ValueError("SVR search did not produce a fitted model")
    trials = tuple(
        {
            **{key.removeprefix("model__"): str(value) for key, value in params.items()},
            "cv_mae": float(-score),
        }
        for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True)
    )
    return search.best_estimator_, float(-search.best_score_), trials


def _model_parameters(pipeline: Pipeline, name: ModelName) -> dict[str, float | str | int]:
    model = pipeline.named_steps["model"]
    keys = {
        "dummy": ("strategy",),
        "ridge": ("alpha",),
        "support_vector": ("C", "epsilon", "gamma", "kernel"),
        "support_vector_tuned": ("C", "epsilon", "gamma", "kernel"),
        "random_forest": ("n_estimators", "min_samples_leaf", "random_state"),
    }[name]
    values = model.get_params(deep=False)
    return {key: values[key] for key in keys}


def train_candidates(splits: DataSplits, names: Sequence[ModelName] = MODEL_NAMES) -> list[ModelResult]:
    if not names:
        raise ValueError("At least one candidate model is required")
    train_x, train_y = features_and_target(splits.train)
    validation_x, validation_y = features_and_target(splits.validation)
    results = []
    for name in names:
        cv_mae: float | None = None
        trials: tuple[dict[str, float | str], ...] = ()
        if name == "support_vector_tuned":
            pipeline, cv_mae, trials = _tuned_support_vector(splits.train, train_x, train_y)
        else:
            pipeline = build_pipeline(name)
            pipeline.fit(train_x, train_y)
        train_predictions = np.asarray(pipeline.predict(train_x), dtype=float)
        validation_predictions = np.asarray(pipeline.predict(validation_x), dtype=float)
        results.append(ModelResult(
            name=name,
            pipeline=pipeline,
            train_mae=float(mean_absolute_error(train_y, train_predictions)),
            train_rmse=float(root_mean_squared_error(train_y, train_predictions)),
            validation_mae=float(mean_absolute_error(validation_y, validation_predictions)),
            validation_rmse=float(root_mean_squared_error(validation_y, validation_predictions)),
            cv_mae=cv_mae,
            parameters=_model_parameters(pipeline, name),
            tuning_trials=trials,
        ))
    return results


def best_candidate(results: Sequence[ModelResult]) -> ModelResult:
    if not results:
        raise ValueError("Cannot select a model without evaluation results")
    return min(results, key=lambda result: (result.validation_mae, result.validation_rmse, result.name))
