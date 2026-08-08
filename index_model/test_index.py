"""Verifies the model against the reference levels shipped with the assessment."""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from index_model.index import IndexModel

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data_sources" / "index_level_results_rounded.csv"

START = dt.date(2020, 1, 1)
END = dt.date(2020, 12, 31)


@pytest.fixture(scope="module")
def levels() -> pd.Series:
    model = IndexModel()
    model.calc_index_level(START, END)
    return model.index_levels


@pytest.fixture(scope="module")
def reference() -> pd.Series:
    ref = pd.read_csv(REFERENCE)
    ref["Date"] = pd.to_datetime(ref["Date"], format="%d/%m/%Y")
    return ref.set_index("Date")["index_level"]


def test_matches_reference_levels(levels, reference):
    pd.testing.assert_series_equal(
        levels.round(2), reference, check_names=False, check_freq=False
    )


def test_starts_at_base_level(levels):
    assert levels.iloc[0] == pytest.approx(100.0)


def test_covers_every_weekday_in_2020(levels):
    expected = pd.bdate_range(START, END)
    assert levels.index.equals(pd.DatetimeIndex(expected))


def test_export_round_trips(levels, tmp_path):
    model = IndexModel()
    model.calc_index_level(START, END)
    out = tmp_path / "export.csv"
    model.export_values(str(out))

    written = pd.read_csv(out)
    assert list(written.columns) == ["Date", "index_level"]
    assert len(written) == len(levels)
    assert written["index_level"].iloc[0] == pytest.approx(100.0)


def test_levels_before_calculation_raise():
    with pytest.raises(RuntimeError):
        IndexModel().index_levels
