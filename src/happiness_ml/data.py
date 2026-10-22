"""Validate and split the World Happiness Report dataset without temporal leakage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


COUNTRY_COLUMN = "Country name"
YEAR_COLUMN = "Year"
TARGET_COLUMN = "Life Ladder"
NUMERIC_FEATURES = (
    "Log GDP per capita",
    "Social support",
    "Healthy life expectancy at birth",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
    "Positive affect",
    "Negative affect",
    "Confidence in national government",
)
FEATURE_COLUMNS = (COUNTRY_COLUMN, YEAR_COLUMN, *NUMERIC_FEATURES)
DATA_COLUMNS = (COUNTRY_COLUMN, YEAR_COLUMN, TARGET_COLUMN, *NUMERIC_FEATURES)
API_FEATURE_MAPPING = {
    "country_name": COUNTRY_COLUMN,
    "year": YEAR_COLUMN,
    "log_gdp_per_capita": NUMERIC_FEATURES[0],
    "social_support": NUMERIC_FEATURES[1],
    "healthy_life_expectancy_at_birth": NUMERIC_FEATURES[2],
    "freedom_to_make_life_choices": NUMERIC_FEATURES[3],
    "generosity": NUMERIC_FEATURES[4],
    "perceptions_of_corruption": NUMERIC_FEATURES[5],
    "positive_affect": NUMERIC_FEATURES[6],
    "negative_affect": NUMERIC_FEATURES[7],
    "confidence_in_national_government": NUMERIC_FEATURES[8],
}
TRAIN_END_YEAR = 2017
VALIDATION_END_YEAR = 2019


@dataclass(frozen=True)
class DataSplits:
    """Chronologically separated observations."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_dataset(path: Path) -> pd.DataFrame:
    """Read, validate and normalize the original country-year observations."""
    data = pd.read_csv(path, encoding="utf-8-sig")
    if set(data.columns) != set(DATA_COLUMNS):
        missing = sorted(set(DATA_COLUMNS) - set(data.columns))
        unexpected = sorted(set(data.columns) - set(DATA_COLUMNS))
        raise ValueError(f"Invalid dataset schema: missing={missing}, unexpected={unexpected}")
    if data.empty:
        raise ValueError("Dataset must contain at least one observation")

    data = data.loc[:, DATA_COLUMNS].copy()
    data[COUNTRY_COLUMN] = data[COUNTRY_COLUMN].astype("string").str.strip()
    if data[COUNTRY_COLUMN].isna().any() or data[COUNTRY_COLUMN].eq("").any():
        raise ValueError("Country name must not be missing or blank")

    numeric_columns = (YEAR_COLUMN, TARGET_COLUMN, *NUMERIC_FEATURES)
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if np.isinf(data[column].to_numpy(dtype=float)).any():
            raise ValueError(f"Column '{column}' contains infinity")

    years = data[YEAR_COLUMN]
    if years.isna().any() or (years < 2005).any() or (years % 1 != 0).any():
        raise ValueError("Year must be an integer >= 2005")
    data[YEAR_COLUMN] = years.astype("int64")

    target = data[TARGET_COLUMN]
    if target.isna().any() or not target.between(0, 10).all():
        raise ValueError("Life Ladder must be a non-null value between 0 and 10")
    if data.duplicated(subset=[COUNTRY_COLUMN, YEAR_COLUMN]).any():
        raise ValueError("Duplicate country-year observations are not supported")

    return data.sort_values([YEAR_COLUMN, COUNTRY_COLUMN], kind="stable").reset_index(drop=True)


def split_by_year(data: pd.DataFrame) -> DataSplits:
    """Reserve later years for model selection and the final holdout set."""
    train = data.loc[data[YEAR_COLUMN] <= TRAIN_END_YEAR].copy()
    validation = data.loc[data[YEAR_COLUMN].between(TRAIN_END_YEAR + 1, VALIDATION_END_YEAR)].copy()
    test = data.loc[data[YEAR_COLUMN] > VALIDATION_END_YEAR].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Dataset must contain train, validation and test years")
    return DataSplits(train=train, validation=validation, test=test)


def save_splits(splits: DataSplits, output_dir: Path) -> None:
    """Write normalized CSV files; imputers are fitted later on training data only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        frame = getattr(splits, name)
        frame.to_csv(output_dir / f"{name}.csv", index=False, float_format="%.10g")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the World Happiness dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    splits = split_by_year(load_dataset(args.input))
    save_splits(splits, args.output_dir)
    print(f"Prepared {len(splits.train)} train, {len(splits.validation)} validation, "
          f"{len(splits.test)} test observations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
