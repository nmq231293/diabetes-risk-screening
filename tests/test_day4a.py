"""Tests for Day 4a tuning, calibration, thresholds and freezing (synthetic data only, no performance claims)."""
import copy
import json

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from diabetes_risk.config import load_config
from diabetes_risk.evaluation import thresholds as thr
from diabetes_risk.modeling import calibration as cal
from diabetes_risk.modeling import freeze, selection, tuning
from diabetes_risk.modeling.zoo import make_experiment_pipeline
from test_features import synthetic_raw

CFG = load_config()
MODELS = ("lgbm", "xgb", "hgb", "rf")
SMALL = {"lgbm": {"n_estimators": 10}, "xgb": {"n_estimators": 10}, "hgb": {"max_iter": 10}, "rf": {"n_estimators": 5}}


def _xy(n=600, seed=0):
    X = synthetic_raw(n, seed=seed)
    y = pd.Series(np.random.default_rng(seed + 1).random(n) < 0.3, name="target").astype("int8")
    return X, y


def _cfg(**tuning_overrides):
    cfg = copy.deepcopy(CFG)
    cfg["tuning"] |= tuning_overrides
    cfg["model_selection"] |= {"n_jobs": 1, "cv_n_jobs": 1}
    return cfg


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "processed").mkdir(parents=True)
    X, y = _xy(600)
    X.assign(target=y).to_parquet(root / "processed" / "train.parquet")
    monkeypatch.setenv("DR_DATA_ROOT", str(root))
    return tmp_path


# --- search space -----------------------------------------------------------

@pytest.mark.parametrize("name", MODELS)
def test_day3_defaults_lie_inside_the_search_space(name):
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(tuning.DEFAULTS[name])
    study.optimize(lambda t: (tuning.suggest_params(t, name), 0.0)[1], n_trials=1)
    tr = study.trials[0]
    assert tr.params == pytest.approx(tuning.DEFAULTS[name])
    for k, d in tr.distributions.items():
        assert d.low <= tr.params[k] <= d.high


@pytest.mark.parametrize("name", MODELS)
def test_tuned_params_build_a_working_pipeline(name):
    X, y = _xy(400)
    params = tuning.full_params(name, tuning.DEFAULTS[name]) | SMALL[name]
    pipe = make_experiment_pipeline(name, CFG, engineered=False, params=params, n_jobs=1)
    for k, v in tuning.FIXED.get(name, {}).items():
        if k not in SMALL[name]:
            assert pipe.named_steps["model"].get_params()[k] == v
    pipe.fit(X, y)
    assert tuning.total_leaves(pipe[-1]) > 0
    assert "BMI" in pipe.named_steps["features"].feature_names_out_
    assert "N_COMORBIDITIES" not in pipe.named_steps["features"].feature_names_out_  # engineered=False


def test_cv_oof_matches_day3_cross_validate():
    X, y = _xy(600)
    folds, _ = selection.make_folds(y, CFG)
    pipe = make_experiment_pipeline("lr", CFG, n_jobs=1)
    res, oof = tuning.cv_oof(pipe, X, y, folds, n_jobs=1)
    day3 = selection.cv_evaluate(pipe, X, y, folds, n_jobs=1)
    assert res["cv"] == day3["cv"] and res["train"] == day3["train"]
    assert not np.isnan(oof).any() and oof.shape == (len(y),)


# --- candidates and one-SE --------------------------------------------------

def _round2(rf_folds):
    base = [0.417, 0.415, 0.416, 0.417, 0.42]
    res = {m: {"cv": {"pr_auc": {"mean": float(np.mean(f)), "folds": f}}} for m, f in {
        "lgbm": base, "xgb": [v - 0.001 for v in base], "hgb": [v - 0.002 for v in base], "rf": rf_folds}.items()}
    return {"fold_fingerprint": CFG["tuning"]["expected_fold_fingerprint"], "results": res}


def test_rf_included_only_within_noise():
    far = tuning.tuning_candidates(_round2([0.40, 0.401, 0.399, 0.402, 0.403]), CFG)
    assert far["candidates"] == ["lgbm", "xgb", "hgb"] and not far["checks"]["rf"]["within_noise"]
    near = tuning.tuning_candidates(_round2([0.416, 0.414, 0.415, 0.416, 0.418]), CFG)
    assert "rf" in near["candidates"]


def test_candidates_refuse_missing_rf_or_other_folds():
    r2 = _round2([0.4] * 5)
    del r2["results"]["rf"]
    with pytest.raises(ValueError, match="Round 2 completion"):
        tuning.tuning_candidates(r2, CFG)
    r2 = _round2([0.4] * 5) | {"fold_fingerprint": "other"}
    with pytest.raises(ValueError, match="full-train folds"):
        tuning.tuning_candidates(r2, CFG)


def test_one_se_picks_simplest_within_one_se():
    def r(folds, leaves):
        return {"cv": {"pr_auc": {"mean": float(np.mean(folds)), "sd": float(np.std(folds, ddof=1)),
                                  "folds": folds}}, "n_leaves": {"mean": leaves}}
    res = {"a|tuned": r([0.420, 0.416, 0.418, 0.421, 0.415], 30000),   # best, complex
           "b|tuned": r([0.418, 0.415, 0.417, 0.419, 0.414], 5000),    # within 1 SE, simple
           "c|tuned": r([0.400, 0.401, 0.399, 0.402, 0.398], 100)}     # simplest but too weak
    out = tuning.one_se_select(res, 5)
    assert out["best"] == "a|tuned" and out["champion"] == "b|tuned" and "c|tuned" not in out["eligible"]
    assert out["se_corrected"] > out["se_naive"]


# --- end-to-end on synthetic train ------------------------------------------

def test_run_study_resumes_and_writes_json(tmp_root, capsys):
    cfg = _cfg(sample_size=400, n_trials=3, n_startup_trials=2, fold_n_jobs=1, threads_per_model=1)
    s1 = tuning.run_study("hgb", cfg)
    assert s1["n_trials_complete"] == 3 and s1["default_trial"]["trial"] == 0
    assert s1["best"]["full_params"]["early_stopping"] is False
    saved = json.loads((tmp_root / "reports" / "metrics" / "tuning_hgb.json").read_text())
    assert saved["split"] == "train" and len(saved["trials"]) == 3
    assert (tmp_root / "data" / "interim" / "optuna" / "hgb.db").exists()
    assert set(s1["search_space"]) == set(s1["best"]["params"])
    edge = {"best": {"params": {"max_iter": 200, "learning_rate": 0.04}},
            "search_space": {"max_iter": {"low": 200, "high": 1500, "log": True},
                             "learning_rate": {"low": 0.01, "high": 0.15, "log": True}}}
    assert list(tuning.boundary_hits(edge)) == ["max_iter"]
    s2 = tuning.run_study("hgb", cfg)
    assert s2["n_trials_complete"] == 3 and "already complete" in capsys.readouterr().out


def test_evaluate_tuned_oof_one_se_and_ablation(tmp_root, capsys):
    _, y = _xy(600)
    _, fp = selection.make_folds(y, CFG)
    cfg = _cfg(expected_fold_fingerprint=fp)
    cfg["risk_bands"] = [{"name": "low", "min_prob": 0.0, "max_prob": "screening"},  # synthetic scores
                         {"name": "high", "min_prob": "screening", "max_prob": 1.0}]
    best = {"lgbm": tuning.full_params("lgbm", tuning.DEFAULTS["lgbm"]) | SMALL["lgbm"],
            "hgb": tuning.full_params("hgb", tuning.DEFAULTS["hgb"]) | SMALL["hgb"]}
    out = tuning.evaluate_tuned(best, cfg)
    oof = pd.read_parquet(tuning.oof_path(cfg))
    assert list(oof.columns) == ["target", "lgbm|tuned", "hgb|tuned", "lgbm|default", "hgb|default"]
    assert not oof.isna().any().any() and (oof["target"].to_numpy() == y.to_numpy()).all()
    assert out["champion"]["name"] in best and out["one_se"]["champion"] in out["one_se"]["eligible"]
    assert set(out["tuning_gain"]) == set(best)
    tuning.evaluate_tuned(best, cfg)
    assert capsys.readouterr().out.count("[skip]") == 4

    name, params = out["champion"]["name"], out["champion"]["params"]
    abl = tuning.run_group_b_tuned(name, params, cfg)
    base = abl["results"][f"{name}|base"]["cv"]["pr_auc"]["folds"]
    assert base == out["results"][f"{name}|tuned"]["cv"]["pr_auc"]["folds"]  # same config, same folds

    calib, calibrator, probs, folds = freeze.calibrate_champion(f"{name}|tuned", cfg)
    assert calibrator is None and calib["calibrator"] == {"method": "none"}  # config: raw probabilities
    np.testing.assert_array_equal(probs["final"], oof[f"{name}|tuned"].to_numpy())
    assert {"isotonic_crossfit", "sigmoid_crossfit"} <= set(calib["report"])  # alternatives still reported
    assert (tmp_root / "reports" / "figures" / "reliability_champion.png").exists()
    t = freeze.thresholds_and_bands(oof["target"].to_numpy(), probs, folds, cfg)
    assert t["at_threshold"]["screening"]["sensitivity"] >= cfg["thresholds"]["screening_sensitivity"]
    assert t["at_threshold"]["high_specificity"]["specificity"] >= cfg["thresholds"]["high_specificity"]
    assert t["risk_bands"][0]["max_prob"] == t["thresholds"]["screening"]
    frozen = freeze.freeze_day4a(out, abl, calib, t, cfg)
    assert frozen["test_set_used"] is False and freeze.load_frozen(cfg)["content_sha256"] == frozen["content_sha256"]
    again = freeze.refreeze_from_files(cfg)
    assert again["thresholds"] == frozen["thresholds"] and again["content_sha256"] == frozen["content_sha256"]

    path = selection.metrics_path(freeze.FROZEN_FILE, cfg)
    d = json.loads(path.read_text())
    d["thresholds"]["screening"] = 0.5
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="edited"):
        freeze.load_frozen(cfg)


# --- calibration --------------------------------------------------------------

def _miscalibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.beta(1, 5, n)
    y = (rng.random(n) < true).astype(int)
    return np.clip(true ** 0.6, 0, 1), y  # overconfident upwards


def test_isotonic_calibrator_matches_sklearn_and_round_trips():
    p, y = _miscalibrated()
    c = cal.IsotonicCalibrator().fit(p, y)
    ref = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
    grid = np.linspace(-0.1, 1.1, 501)
    np.testing.assert_allclose(c.transform(grid), ref.predict(grid), atol=1e-12)
    c2 = cal.IsotonicCalibrator.from_dict(json.loads(json.dumps(c.to_dict())))
    np.testing.assert_array_equal(c2.transform(grid), c.transform(grid))
    assert np.all(np.diff(c.transform(np.sort(p))) >= 0)  # monotone


def test_crossfit_calibration_improves_brier_without_leaking():
    p, y = _miscalibrated()
    folds, _ = selection.make_folds(pd.Series(y), CFG)
    report, final, probs = cal.evaluate_calibration(p, y, folds, method="isotonic")
    assert isinstance(final, cal.IsotonicCalibrator)
    assert not np.isnan(probs["isotonic_crossfit"]).any()
    assert report["isotonic_crossfit"]["brier"] < report["raw_oof"]["brier"]
    assert report["isotonic_apparent"]["brier"] <= report["isotonic_crossfit"]["brier"]  # apparent is optimistic
    assert abs(report["isotonic_crossfit"]["calibration_in_the_large"]) < 0.01


def test_calibrated_pipeline_is_prefit_and_picklable(tmp_path):
    X, y = _xy(400)
    pipe = make_experiment_pipeline("lgbm", CFG, engineered=False, params=SMALL["lgbm"], n_jobs=1).fit(X, y)
    c = cal.IsotonicCalibrator().fit(pipe.predict_proba(X)[:, 1], y.to_numpy())
    model = cal.CalibratedPipeline(pipe, c)
    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    proba = loaded.predict_proba(X.iloc[:20])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_allclose(proba[:, 1], c.transform(pipe.predict_proba(X.iloc[:20])[:, 1]))
    assert list(loaded.classes_) == [0, 1]
    with pytest.raises(NotImplementedError):
        loaded.fit(X, y)


# --- thresholds and bands -----------------------------------------------------

def test_sensitivity_threshold_is_the_largest_meeting_target():
    p, y = _miscalibrated(5000)
    t = thr.threshold_for_sensitivity(y, p, 0.8)
    assert thr.confusion_at(y, p, t)["sensitivity"] >= 0.8
    higher = np.unique(p[p > t])
    assert thr.confusion_at(y, p, higher[0])["sensitivity"] < 0.8


def test_youden_matches_brute_force():
    p, y = _miscalibrated(3000)
    p = np.round(p, 3)
    best = max(np.unique(p), key=lambda t: (lambda r: r["sensitivity"] + r["specificity"])(thr.confusion_at(y, p, t)))
    t = thr.youden_threshold(y, p)
    j = lambda t_: sum(thr.confusion_at(y, p, t_)[k] for k in ("sensitivity", "specificity"))  # noqa: E731
    assert j(t) == pytest.approx(j(best), abs=1e-9)


def test_band_table_covers_every_row_including_one():
    bands = thr.resolve_bands(CFG["risk_bands"], {"screening": 0.15})
    p = np.array([0.0, 0.049, 0.05, 0.149, 0.15, 0.3, 0.99, 1.0])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    table = thr.risk_band_table(y, p, bands)
    assert sum(r["n"] for r in table) == len(p) and table[-1]["n"] == 3
    assert [thr.band_of(v, bands) for v in (0.0, 0.05, 1.0)] == ["low", "moderate", "very_high"]
    assert thr.check_bands([{"name": "a", "share_of_rows": 0.5, "observed_rate": 0.2},
                            {"name": "b", "share_of_rows": 0.5, "observed_rate": 0.1}])


def test_config_bands_satisfy_the_api_contract():
    from diabetes_risk.api.service import parse_risk_bands
    bands = thr.resolve_bands(CFG["risk_bands"], {"screening": 0.142})
    assert [b.name for b in parse_risk_bands(bands)] == [b["name"] for b in CFG["risk_bands"]]
    assert bands[1]["max_prob"] == bands[2]["min_prob"] == 0.142
    with pytest.raises(ValueError):
        thr.resolve_bands(CFG["risk_bands"], {"screening": 0.40})  # would invert the high band


def test_specificity_threshold_is_the_smallest_meeting_target():
    p, y = _miscalibrated(5000)
    t = thr.threshold_for_specificity(y, p, 0.9)
    assert thr.confusion_at(y, p, t)["specificity"] >= 0.9
    lower = np.unique(p[p < t])
    assert thr.confusion_at(y, p, lower[-1])["specificity"] < 0.9


@pytest.mark.parametrize("name", MODELS)
def test_estimator_params_are_strict_json(name):
    params = tuning.full_params(name, tuning.DEFAULTS[name])
    json.dumps(tuning.estimator_params(name, params, CFG), allow_nan=False)  # XGBoost has missing=nan
