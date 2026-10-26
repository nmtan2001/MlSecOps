"""Check regressors, preprocessing, and validation-only candidate selection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from happiness_ml.data import FEATURE_COLUMNS, NUMERIC_FEATURES, DataSplits, load_dataset, split_by_year
from happiness_ml.modeling import (
    MODEL_NAMES, SVR_SEARCH_SPACE, ModelResult, best_candidate, build_pipeline, features_and_target,
    forward_year_splits, train_candidates,
)


@pytest.fixture(scope="module")
def real_splits() -> DataSplits:
    root = Path(__file__).resolve().parents[1]
    return split_by_year(load_dataset(root / "data/raw/world_happiness_report_2005_2021.csv"))


def test_all_models_fit_and_predict(real_splits: DataSplits) -> None:
    assert MODEL_NAMES == ("dummy", "ridge", "support_vector", "support_vector_tuned", "random_forest")
    results = train_candidates(real_splits)
    assert [result.name for result in results] == list(MODEL_NAMES)
    for result in results:
        assert np.isfinite([result.train_mae, result.train_rmse, result.validation_mae, result.validation_rmse]).all()
        assert result.train_mae >= 0
        assert result.train_rmse >= 0
        assert result.validation_rmse >= 0
        assert result.parameters
        x, _ = features_and_target(real_splits.test)
        prediction = result.pipeline.predict(x.head(3))
        assert prediction.shape == (3,)
        assert np.isfinite(prediction).all()


def test_unknown_country_and_missing_values(real_splits: DataSplits) -> None:
    result = train_candidates(real_splits, ["ridge"])[0]
    x, _ = features_and_target(real_splits.validation)
    unseen = x.iloc[[0]].copy()
    unseen["Country name"] = "New Country"
    unseen["Social support"] = np.nan
    assert np.isfinite(result.pipeline.predict(unseen)).all()


def test_tuning_uses_only_past_years(real_splits: DataSplits) -> None:
    folds = forward_year_splits(real_splits.train)
    assert len(folds) == 3
    for train_rows, validation_rows in folds:
        assert train_rows.size > validation_rows.size > 0
        train_years = real_splits.train.iloc[train_rows]["Year"]
        validation_years = real_splits.train.iloc[validation_rows]["Year"]
        assert train_years.max() < validation_years.min()
        assert validation_years.nunique() == 1
        assert validation_years.max() <= 2017
    assert len(SVR_SEARCH_SPACE["model__gamma"]) > 1


def test_tuning_needs_enough_distinct_years(real_splits: DataSplits) -> None:
    with pytest.raises(ValueError, match="six distinct"):
        forward_year_splits(real_splits.train[real_splits.train["Year"] <= 2008])


def test_learned_imputer_and_explicit_feature_selection(real_splits: DataSplits) -> None:
    x, y = features_and_target(real_splits.train)
    assert list(x.columns) == list(FEATURE_COLUMNS)
    assert "Life Ladder" not in x.columns
    assert y.name == "Life Ladder"
    result = train_candidates(real_splits, ["ridge"])[0]
    imputer = result.pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.statistics_.shape == (len(NUMERIC_FEATURES) + 1,)
    assert np.isfinite(imputer.statistics_).all()


def test_reproducible_support_vector_model(real_splits: DataSplits) -> None:
    first = train_candidates(real_splits, ["support_vector"])[0]
    second = train_candidates(real_splits, ["support_vector"])[0]
    x, _ = features_and_target(real_splits.validation)
    np.testing.assert_array_equal(first.pipeline.predict(x), second.pipeline.predict(x))


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("unlisted")


def test_no_candidates_rejected(real_splits: DataSplits) -> None:
    with pytest.raises(ValueError, match="At least one"):
        train_candidates(real_splits, [])
    with pytest.raises(ValueError, match="without evaluation"):
        best_candidate([])


def test_selection_uses_validation_and_rmse_tiebreak() -> None:
    model = build_pipeline("dummy")
    results = [
        ModelResult("dummy", model, 0.01, 0.1, 0.3, 0.4),
        ModelResult("ridge", model, 0.9, 0.9, 0.2, 0.4),
        ModelResult("support_vector", model, 0.7, 0.7, 0.2, 0.3),
    ]
    assert best_candidate(results).name == "support_vector"


def test_feature_data_preserves_input(real_splits: DataSplits) -> None:
    frame = real_splits.train.copy()
    original = frame.copy(deep=True)
    features_and_target(frame)
    pd.testing.assert_frame_equal(frame, original)
