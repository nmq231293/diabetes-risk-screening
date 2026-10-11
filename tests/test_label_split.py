"""Tests for label creation and the stratified split."""
import numpy as np
import pandas as pd
import pytest

from diabetes_risk.preprocessing.labels import make_label
from diabetes_risk.preprocessing.split import stratified_split

CFG = {
    "target": {
        "source": "DIABETE4", "positive": [1], "negative": [3, 4],
        "expected_counts": {1: 2, 2: 1, 3: 3, 4: 1, 7: 1, 9: 1}, "expected_missing": 1,
    }
}


def _frame() -> pd.DataFrame:
    codes = [1, 1, 2, 3, 3, 3, 4, 7, 9, np.nan]
    return pd.DataFrame({"DIABETE4": codes, "x": range(10)})


def test_label_mapping_and_funnel():
    y, funnel = make_label(_frame(), CFG)
    assert y.tolist() == [1, 1, 0, 0, 0, 0]
    assert list(y.index) == [0, 1, 3, 4, 5, 6]
    assert funnel["n_kept"] == 6 and funnel["n_dropped"] == 4
    assert funnel["n_positive"] == 2 and funnel["n_negative"] == 4


def test_label_rejects_counts_that_differ_from_codebook():
    df = _frame()
    df.loc[0, "DIABETE4"] = 3
    with pytest.raises(ValueError):
        make_label(df, CFG)


def test_split_is_stratified_disjoint_and_reproducible():
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(1000) < 0.14).astype("int8"), name="target")
    df = pd.DataFrame({"f": rng.random(1000)})
    a_tr, a_te = stratified_split(df, y, 0.2, 42)
    b_tr, _ = stratified_split(df, y, 0.2, 42)
    assert len(a_te) == 200 and len(a_tr) == 800
    assert set(a_tr["row_id"]).isdisjoint(a_te["row_id"])
    assert abs(a_tr["target"].mean() - a_te["target"].mean()) < 0.01
    assert a_tr["row_id"].tolist() == b_tr["row_id"].tolist()
