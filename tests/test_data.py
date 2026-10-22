"""Tests for dataset validation and chronological preparation."""

from pathlib import Path

import pandas as pd
import pytest

from happiness_ml.data import DATA_COLUMNS, NUMERIC_FEATURES, load_dataset, main, save_splits, split_by_year


def sample_data() -> pd.DataFrame:
    rows = []
    for year in (2017, 2018, 2020):
        row = {column: 0.5 for column in NUMERIC_FEATURES}
        row.update({"Country name": "Country A", "Year": year, "Life Ladder": 5.5})
        rows.append(row)
    return pd.DataFrame(rows, columns=DATA_COLUMNS)


def write_csv(tmp_path: Path, frame: pd.DataFrame) -> Path:
    path = tmp_path / "raw.csv"
    frame.to_csv(path, index=False)
    return path


def test_load_dataset_normalizes_values(tmp_path: Path) -> None:
    frame = sample_data()
    frame.loc[0, "Country name"] = " Country A "
    frame.loc[1, "Social support"] = None
    result = load_dataset(write_csv(tmp_path, frame))
    assert list(result.columns) == list(DATA_COLUMNS)
    assert result["Country name"].iloc[0] == "Country A"
    assert pd.isna(result["Social support"].iloc[1])
    assert result["Year"].dtype == "int64"


@pytest.mark.parametrize(
    ("modification", "message"),
    [
        (lambda frame: frame.drop(columns=["Social support"]), "Invalid dataset schema"),
        (lambda frame: frame.assign(Unexpected=1), "Invalid dataset schema"),
        (lambda frame: frame.iloc[0:0], "at least one observation"),
        (lambda frame: frame.assign(**{"Country name": "  "}), "Country name"),
        (lambda frame: frame.assign(**{"Country name": None}), "Country name"),
        (lambda frame: frame.assign(Year=2010.5), "Year must be an integer"),
        (lambda frame: frame.assign(Year=2001), "Year must be an integer"),
        (lambda frame: frame.assign(Year=None), "Year must be an integer"),
        (lambda frame: frame.assign(**{"Life Ladder": 15}), "Life Ladder"),
        (lambda frame: frame.assign(**{"Life Ladder": None}), "Life Ladder"),
        (lambda frame: frame.assign(**{"Social support": float("inf")}), "infinity"),
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "Duplicate country-year"),
    ],
)
def test_load_dataset_rejects_invalid_rows(tmp_path: Path, modification, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_dataset(write_csv(tmp_path, modification(sample_data())))


def test_load_dataset_rejects_invalid_numeric(tmp_path: Path) -> None:
    frame = sample_data()
    frame["Generosity"] = frame["Generosity"].astype(object)
    frame.loc[0, "Generosity"] = "not a number"
    with pytest.raises(ValueError, match="Unable to parse string"):
        load_dataset(write_csv(tmp_path, frame))


def test_year_splits_and_csv_output(tmp_path: Path) -> None:
    splits = split_by_year(sample_data())
    assert splits.train["Year"].tolist() == [2017]
    assert splits.validation["Year"].tolist() == [2018]
    assert splits.test["Year"].tolist() == [2020]
    output = tmp_path / "processed"
    save_splits(splits, output)
    assert sorted(file.name for file in output.iterdir()) == ["test.csv", "train.csv", "validation.csv"]
    assert pd.read_csv(output / "validation.csv")["Year"].tolist() == [2018]


def test_missing_split_rejected() -> None:
    with pytest.raises(ValueError, match="must contain train, validation and test"):
        split_by_year(sample_data().query("Year < 2020"))


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = write_csv(tmp_path, sample_data())
    assert main(["--input", str(raw), "--output-dir", str(tmp_path / "output")]) == 0
    assert "Prepared 1 train, 1 validation, 1 test observations" in capsys.readouterr().out


def test_real_dataset_preprocessing() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/raw/world_happiness_report_2005_2021.csv"
    original = load_dataset(raw)
    splits = split_by_year(original)
    assert len(original) == 2089
    assert len(splits.train) == 1568
    assert len(splits.validation) == 286
    assert len(splits.test) == 235
    assert sum(original[column].isna().sum() for column in NUMERIC_FEATURES) == 579
