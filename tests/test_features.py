"""Tests for plausibility rules, RiskFeatureBuilder, preprocessors and leakage guards (synthetic data only)."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from diabetes_risk.config import REPO_ROOT, load_config
from diabetes_risk.features.builder import RiskFeatureBuilder, output_schema, required_inputs
from diabetes_risk.modeling.pipelines import make_feature_builder, make_model_pipeline

CFG = load_config()
USE = CFG["features"]["use"]
AUDIT = pd.read_csv(REPO_ROOT / "docs" / "variable_audit.csv")
GROUP_C = set(AUDIT.loc[AUDIT["group"] == "C", "variable"])


def synthetic_raw(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Random BRFSS-coded rows (valid, missing and blank codes); never real respondents."""
    rng = np.random.default_rng(seed)
    spec = make_feature_builder(CFG).spec
    df = {}
    for c in USE:
        rule = spec[c]
        if rule["kind"] == "categorical":
            pool = rule["valid"] + list(rule.get("recode", {})) + rule.get("missing", [])
        elif rule["kind"] == "count":
            pool = list(range(rule["range"][0], rule["range"][1] + 1)) + rule["zero"] + rule["missing"]
        elif rule["kind"] == "alcohol_days":
            pool = [101, 103, 107, 205, 230, 888, 777]
        elif rule["kind"] == "weight_kg":
            pool = [120, 150, 180, 220, 9070, 7777]
        elif rule["kind"] == "height_cm":
            pool = [502, 507, 511, 600, 9165, 9999]
        else:
            pool = list(range(rule["range"][0], rule["range"][1] + 1))
        v = rng.choice(np.asarray(pool, dtype="float64"), size=n)
        v[rng.random(n) < 0.05] = np.nan
        df[c] = v
    raw = pd.DataFrame(df)
    raw.loc[raw["ALCDAY4"] == 888, ["AVEDRNK4", "DRNK3GE5"]] = np.nan  # structural skip
    return raw


def _row(**codes) -> pd.DataFrame:
    """One BRFSS-coded row: base respondent overridden by codes."""
    base = synthetic_raw(1, seed=1).iloc[[0]].reset_index(drop=True)
    base[:] = 1.0
    base.loc[0, ["WEIGHT2", "HEIGHT3", "ALCDAY4", "AVEDRNK4", "DRNK3GE5", "_AGE80", "PHYSHLTH", "MENTHLTH"]] = [
        200, 507, 888, np.nan, np.nan, 50, 88, 88]
    for k, v in codes.items():
        base.loc[0, k] = v
    return base


def _features(raw: pd.DataFrame, **kw) -> pd.DataFrame:
    return make_feature_builder(CFG, **kw).fit(raw).transform(raw)


# --- leakage guards -------------------------------------------------------

def test_no_group_c_label_or_eval_only_in_config_features():
    assert len(GROUP_C) == 10
    forbidden = GROUP_C | set(CFG["features"]["leakage_guard"]) | set(CFG["features"]["eval_only"]) | {"DIABETE4"}
    assert not forbidden & set(USE)
    assert not forbidden & set(required_inputs(CFG["feature_types"]))


def test_builder_ignores_group_c_and_label_columns_in_input():
    raw = synthetic_raw()
    leaky = raw.copy()
    rng = np.random.default_rng(3)
    for c in sorted(GROUP_C | {"DIABETE4", "_RACE", "_BMI5"}):
        leaky[c] = rng.integers(1, 3, len(raw)).astype("float64")
    out_clean, out_leaky = _features(raw), _features(leaky)
    assert not (GROUP_C | {"DIABETE4", "_RACE", "_BMI5"}) & set(out_leaky.columns)
    pd.testing.assert_frame_equal(out_clean, out_leaky)


def test_feature_types_cover_use_exactly_once():
    types = CFG["feature_types"]
    listed = [c for k in ("binary", "ordinal", "nominal", "numeric", "bmi_inputs") for c in types[k]]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(USE)


# --- statelessness --------------------------------------------------------

def test_builder_is_stateless():
    a, b, c = synthetic_raw(seed=1), synthetic_raw(seed=2), synthetic_raw(seed=3)
    out_a = make_feature_builder(CFG).fit(a).transform(c)
    out_b = make_feature_builder(CFG).fit(b).transform(c)
    pd.testing.assert_frame_equal(out_a, out_b)


def test_builder_rows_are_independent():
    raw = synthetic_raw(50)
    batch = _features(raw)
    for i in (0, 17, 49):
        single = _features(raw.iloc[[i]])
        pd.testing.assert_frame_equal(single, batch.iloc[[i]])


def test_missing_input_column_raises():
    with pytest.raises(ValueError, match="Missing input columns"):
        make_feature_builder(CFG).fit(synthetic_raw().drop(columns=["HEIGHT3"]))


# --- decoding, plausibility, engineered features --------------------------

def test_bmi_from_pounds_and_feet_inches():
    out = _features(_row(WEIGHT2=200, HEIGHT3=507))  # 90.72 kg, 170.18 cm
    assert out.loc[0, "BMI"] == pytest.approx(31.32, abs=0.01)


@pytest.mark.parametrize("codes", [
    {"HEIGHT3": 9815},                  # 815 cm: valid code, impossible height
    {"WEIGHT2": 50},                    # 22.7 kg, below the 23 kg weight limit
    {"WEIGHT2": 50, "HEIGHT3": 600},    # 22.7 kg at 183 cm -> BMI 6.8
])
def test_implausible_height_weight_give_missing_bmi(codes):
    assert np.isnan(_features(_row(**codes)).loc[0, "BMI"])


def test_drink_rules():
    out = _features(pd.concat([
        _row(ALCDAY4=105, AVEDRNK4=50, DRNK3GE5=2),   # 50 drinks per drinking day
        _row(ALCDAY4=105, AVEDRNK4=88, DRNK3GE5=88),  # drinks on 5 days/week but "none" per day
        _row(ALCDAY4=888),                            # non-drinker, skipped questions
    ], ignore_index=True))
    assert np.isnan(out.loc[0, "AVEDRNK4"]) and out.loc[0, "DRNK3GE5"] == 2
    assert np.isnan(out.loc[1, "AVEDRNK4"]) and np.isnan(out.loc[1, "DRINKS_PER_MONTH"])
    assert out.loc[2, ["ALCDAY4", "AVEDRNK4", "DRNK3GE5", "DRINKS_PER_MONTH"]].tolist() == [0, 0, 0, 0]


def test_binary_recode_and_counts():
    out = _features(_row(CVDINFR4=1, CVDSTRK3=2, CHCKDNY2=7, SEXVAR=2, DECIDE=1, DIFFWALK=2))
    assert out.loc[0, "CVDINFR4"] == 1 and out.loc[0, "CVDSTRK3"] == 0 and np.isnan(out.loc[0, "CHCKDNY2"])
    assert out.loc[0, "SEXVAR"] == 0
    assert out.loc[0, "N_COMORBIDITIES"] == 6  # base row: all yes except stroke (no) and kidney (unknown)


def test_group_b_ablation_and_no_engineered():
    out = _features(synthetic_raw(), exclude=CFG["groups"]["B"])
    assert not set(CFG["groups"]["B"]) & set(out.columns) and "N_COMORBIDITIES" not in out
    out = _features(synthetic_raw(), engineered=False)
    assert {"DRINKS_PER_MONTH", "N_COMORBIDITIES", "N_DIFFICULTIES"}.isdisjoint(out.columns) and "BMI" in out


def test_schema_matches_output_and_every_column_has_one_type():
    builder = make_feature_builder(CFG).fit(synthetic_raw())
    out = builder.transform(synthetic_raw())
    flat = [c for cols in builder.schema_.values() for c in cols]
    assert flat == list(out.columns) == list(builder.get_feature_names_out())
    assert len(flat) == len(set(flat))
    assert (out.dtypes == np.float32).all()


# --- preprocessors and full pipeline --------------------------------------

def _xy(n: int = 600):
    raw = synthetic_raw(n)
    y = pd.Series(np.random.default_rng(9).integers(0, 2, n), name="target")
    return raw, y


@pytest.mark.parametrize("kind", ["linear", "tree"])
def test_preprocessors_keep_every_feature(kind):
    raw, y = _xy()
    pipe = make_model_pipeline(LogisticRegression(max_iter=500), "linear", CFG)
    if kind == "tree":
        from sklearn.ensemble import HistGradientBoostingClassifier
        pipe = make_model_pipeline(HistGradientBoostingClassifier(max_iter=5), "tree", CFG)
    pipe.fit(raw, y)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    feats = pipe.named_steps["features"].get_feature_names_out()
    for f in feats:  # each builder column reaches the model (directly or as one-hot levels)
        assert any(n.split("__", 1)[1] == f or n.split("__", 1)[1].startswith(f + "_") for n in names), f
    Xp = pipe.named_steps["prep"].transform(pipe.named_steps["features"].transform(raw))
    if kind == "linear":
        assert not Xp.isna().any().any()


def test_missing_codes_behave_like_blanks_end_to_end():
    raw, y = _xy()
    pipe = make_model_pipeline(LogisticRegression(max_iter=500), "linear", CFG).fit(raw, y)
    blank, coded = raw.iloc[:5].copy(), raw.iloc[:5].copy()
    blank[["GENHLTH", "INCOME3", "PHYSHLTH"]] = np.nan
    coded[["GENHLTH", "INCOME3", "PHYSHLTH"]] = [7, 99, 77]
    np.testing.assert_allclose(pipe.predict_proba(blank), pipe.predict_proba(coded))


def test_pipeline_pickles_without_config_files(tmp_path):
    raw, y = _xy()
    pipe = make_model_pipeline(LogisticRegression(max_iter=500), "linear", CFG).fit(raw, y)
    path = tmp_path / "dummy_pipeline.joblib"
    joblib.dump(pipe, path)
    again = joblib.load(path)
    np.testing.assert_allclose(again.predict_proba(raw), pipe.predict_proba(raw))
    assert isinstance(again.named_steps["features"], RiskFeatureBuilder)
    assert output_schema(CFG["feature_types"], comorbidities=CFG["groups"]["B"])["numeric"][-4:] == [
        "BMI", "DRINKS_PER_MONTH", "N_COMORBIDITIES", "N_DIFFICULTIES"]
