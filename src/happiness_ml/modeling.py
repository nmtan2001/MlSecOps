"""Leakage-safe regression pipelines and candidate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from happiness_ml.data import COUNTRY_COLUMN, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN, YEAR_COLUMN, DataSplits


ModelName = Literal["dummy", "ridge", "support_vector"]
MODEL_NAMES: tuple[ModelName, ...] = ("dummy", "ridge", "support_vector")


@dataclass(frozen=True)
class ModelResult:
    name: ModelName
    pipeline: Pipeline
    train_mae: float
    validation_mae: float
    validation_rmse: float


def build_pipeline(name: ModelName) -> Pipeline:
    """Keep every learned transform inside the fitted estimator."""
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
    elif name == "support_vector":
        regressor = SVR(C=10.0, epsilon=0.1, kernel="rbf")
    elif name == "random_forest":
        regressor = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, random_state=42, n_jobs=2)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select explicit columns to exclude the label from feature fitting."""
    return data.loc[:, FEATURE_COLUMNS], data[TARGET_COLUMN]


def train_candidates(splits: DataSplits, names: Sequence[ModelName] = MODEL_NAMES) -> list[ModelResult]:
    if not names:
        raise ValueError("At least one candidate model is required")
    train_x, train_y = features_and_target(splits.train)
    validation_x, validation_y = features_and_target(splits.validation)
    results = []
    for name in names:
        pipeline = build_pipeline(name)
        pipeline.fit(train_x, train_y)
        train_predictions = np.asarray(pipeline.predict(train_x), dtype=float)
        predictions = np.asarray(pipeline.predict(validation_x), dtype=float)
        results.append(ModelResult(
            name=name,
            pipeline=pipeline,
            train_mae=float(mean_absolute_error(train_y, train_predictions)),
            validation_mae=float(mean_absolute_error(validation_y, predictions)),
            validation_rmse=float(root_mean_squared_error(validation_y, predictions)),
        ))
    return results


def best_candidate(results: Sequence[ModelResult]) -> ModelResult:
    if not results:
        raise ValueError("Cannot select a model without evaluation results")
    return min(results, key=lambda result: (result.validation_mae, result.validation_rmse, result.name))
