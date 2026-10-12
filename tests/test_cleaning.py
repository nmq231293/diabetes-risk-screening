"""Tests for BRFSS code decoding and config consistency."""
import numpy as np
import pandas as pd
import pytest

from diabetes_risk.config import load_config
from diabetes_risk.preprocessing.cleaning import clean_frame, load_missing_codes

SPEC = load_missing_codes()


def _clean(col: str, values: list, **extra) -> tuple[list, dict]:
    df = pd.DataFrame({col: values, **extra})
    out, rep = clean_frame(df, {col: SPEC[col]})
    return out[col].tolist(), rep[col]


def test_day_counts_none_is_zero_and_unknown_is_missing():
    vals, rep = _clean("PHYSHLTH", [5, 88, 77, 99, 30, 45, np.nan])
    assert vals[:2] == [5, 0] and vals[4] == 30
    assert all(np.isnan(vals[i]) for i in (2, 3, 5, 6))
    assert rep["n_missing_code"] == 2 and rep["n_unexpected"] == 1 and rep["n_blank"] == 1


def test_weight_pounds_and_kilograms():
    vals, _ = _clean("WEIGHT2", [200, 9080, 7777, 9999])
    assert vals[0] == pytest.approx(90.718, abs=0.01)
    assert vals[1] == 80
    assert np.isnan(vals[2]) and np.isnan(vals[3])


def test_height_feet_inches_centimetres_and_bad_inches():
    vals, rep = _clean("HEIGHT3", [507, 9170, 512, 7777])
    assert vals[0] == pytest.approx(170.18, abs=0.01)
    assert vals[1] == 170
    assert np.isnan(vals[2]) and rep["n_unexpected"] == 1


def test_alcohol_days_to_days_per_month():
    vals, _ = _clean("ALCDAY4", [107, 215, 888, 777])
    assert vals[0] == pytest.approx(30) and vals[1] == 15 and vals[2] == 0
    assert np.isnan(vals[3])


def test_drinks_blank_for_non_drinkers_becomes_zero():
    vals, rep = _clean("AVEDRNK4", [np.nan, np.nan, 3, 88], ALCDAY4=[888, 777, 105, 102])
    assert vals[0] == 0 and np.isnan(vals[1]) and vals[2] == 3 and vals[3] == 0
    assert rep["n_zero_filled_by_skip"] == 1 and rep["n_blank"] == 1


def test_categorical_recode_and_unexpected():
    vals, rep = _clean("RMVTETH4", [8, 1, 3, 7, 5])
    assert vals[:3] == [0, 1, 3] and np.isnan(vals[3]) and np.isnan(vals[4])
    assert rep["n_unexpected"] == 1


def test_config_features_are_covered_and_leak_free():
    f = load_config()["features"]
    assert not set(f["use"]) & set(f["leakage_guard"])
    assert "DIABETE4" not in f["use"]
    assert not set(f["use"]) & set(f["eval_only"])
    assert set(f["use"] + f["crosscheck"] + f["eval_only"]) <= set(SPEC)
