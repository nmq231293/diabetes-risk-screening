"""Tests for the Day 4b bundle build and the one-time test evaluation (synthetic data only, no performance claims)."""
import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from diabetes_risk.config import data_root, load_config
from diabetes_risk.evaluation import test_evaluation as te
from diabetes_risk.evaluation.thresholds import resolve_bands
from diabetes_risk.modeling import bundle, freeze, selection
from test_features import synthetic_raw

CFG = load_config()
PARAMS = {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 3}


def _labelled(n: int, seed: int) -> pd.DataFrame:
    """Synthetic rows whose label depends on GENHLTH and age, plus evaluation-only columns."""
    X = synthetic_raw(n, seed=seed)
    rng = np.random.default_rng(seed + 7)
    g = X["GENHLTH"].where(X["GENHLTH"] <= 5, 3).fillna(3)
    logit = -3.0 + 0.6 * g + 0.02 * X["_AGE80"].fillna(50)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    extra = {"_RACEGR3": rng.choice([1, 2, 3, 4, 5, 9], n).astype(float),
             "_INCOMG1": rng.choice([1, 2, 3, 4, 5, 6, 7, 9], n).astype(float)}
    return X.assign(**extra, target=y)


def _cfg() -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["model_selection"] |= {"n_jobs": 1, "cv_n_jobs": 1}
    cfg["evaluation"] |= {"n_boot": 30, "subgroup_boot": 20, "permutation_rows": 800, "permutation_repeats": 2,
                          "shap_rows": 300}
    return cfg


def _freeze(cfg: dict) -> dict:
    """A frozen config as Day 4a would write it (fabricated selection inputs, real code path)."""
    thresholds = {"screening": 0.2, "high_specificity": 0.45}
    bands = [{"name": "low", "min_prob": 0.0, "max_prob": 0.05}, {"name": "moderate", "min_prob": 0.05,
             "max_prob": "screening"}, {"name": "high", "min_prob": "screening", "max_prob": 0.30},
             {"name": "very_high", "min_prob": 0.30, "max_prob": 1.0}]
    cv = {k: {"mean": 0.5} for k in ("pr_auc", "roc_auc", "brier", "log_loss")}
    tuned = {"champion": {"name": "xgb", "params": PARAMS}, "one_se": {"champion": "xgb|tuned"},
             "results": {"xgb|tuned": {"cv": cv}}, "cv": "synthetic", "fold_fingerprint": "synthetic"}
    thr = {"thresholds": thresholds, "rules": {}, "risk_bands": resolve_bands(bands, thresholds),
           "at_threshold": {k: {"threshold": v} for k, v in thresholds.items()}}
    return freeze.freeze_day4a(tuned, {}, {"calibrator": {"method": "none"}}, thr, cfg)


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "processed").mkdir(parents=True)
    _labelled(1500, 0).to_parquet(root / "processed" / "train.parquet")
    _labelled(1200, 1).to_parquet(root / "processed" / "test.parquet")
    monkeypatch.setenv("DR_DATA_ROOT", str(root))
    monkeypatch.setenv("DR_MODEL_DIR", str(tmp_path / "models"))
    cfg = _cfg()
    _freeze(cfg)
    return tmp_path, cfg


def test_pins_are_parsed_and_checked():
    pins = bundle.pinned_versions()
    assert pins["xgboost"] == "3.4.1" and "scikit-learn" in pins  # xgboost-cpu maps to xgboost
    assert bundle.check_pinned("xgb", pins | {"numpy": "0.0.1"})
    assert any("not pinned" in p for p in bundle.check_pinned("xgb", {}))


def test_build_bundle_writes_api_compatible_bundle(env):
    tmp, cfg = env
    meta = bundle.build_bundle(cfg, allow_unpinned=True)
    mdir = tmp / "models"
    assert meta["model_sha256"] == bundle.file_sha256(mdir / bundle.MODEL_FILE)
    assert meta["thresholds"] == freeze.load_frozen(cfg)["thresholds"]
    assert meta["calibration"].startswith("raw")
    json.loads((mdir / bundle.METADATA_FILE).read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    model = joblib.load(mdir / bundle.MODEL_FILE)
    assert model[-1].get_params()["n_jobs"] == 1

    from diabetes_risk.api.service import ModelService
    svc = ModelService(mdir)
    assert svc.load(), svc.reason
    assert set(svc.thresholds) == {"screening", "high_specificity"}


def test_bundle_refuses_unpinned_environment(env, monkeypatch):
    _, cfg = env
    monkeypatch.setattr(bundle, "check_pinned", lambda name: ["numpy: installed 1, pinned 2"])
    with pytest.raises(RuntimeError, match="pinned"):
        bundle.build_bundle(cfg)


def test_bundle_refuses_edited_frozen_config(env):
    _, cfg = env
    path = selection.metrics_path(freeze.FROZEN_FILE, cfg)
    d = json.loads(path.read_text())
    d["thresholds"]["screening"] = 0.1
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="edited"):
        bundle.build_bundle(cfg, allow_unpinned=True)


def test_baselines_use_only_their_inputs(env):
    _, cfg = env
    pipes = te.baseline_pipelines(cfg)
    X = _labelled(300, 3).drop(columns=["target", "_RACEGR3", "_INCOMG1"])
    y = _labelled(300, 3)["target"]
    lr = pipes["lr_age_bmi_sex"].fit(X, y)
    assert set(lr.named_steps["features"].feature_names_out_) == {"SEXVAR", "_AGE80", "BMI"}
    assert pipes["lr_full"].fit(X, y).predict_proba(X).shape == (300, 2)


def test_subgroup_labels_include_unknown(env):
    _, cfg = env
    _, _, decoded = te.load_test(cfg)
    groups = te.subgroup_labels(decoded, cfg)
    assert set(groups) == set(cfg["evaluation"]["subgroups"])
    assert "Unknown" in set(groups["race_ethnicity"]) and "Hispanic" in set(groups["race_ethnicity"])
    assert set(groups["age"]) <= {"18-34", "35-49", "50-64", "65+", "Unknown"}


def test_bootstrap_is_paired_and_brackets_the_point():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.2).astype(int)
    good = np.clip(0.2 + 0.3 * (y - 0.2) + rng.normal(0, 0.1, 3000), 0.001, 0.999)
    preds = {te.CHAMPION: good, "dummy": np.full(3000, 0.2)}
    out = te.bootstrap_models(y, preds, te.boot_indices(3000, 100, 1))
    m = out["models"][te.CHAMPION]["pr_auc"]
    assert m["ci95"][0] <= m["value"] <= m["ci95"][1]
    d = out["paired_vs_champion"]["dummy"]["pr_auc"]
    assert d["diff"] > 0 and d["ci95"][0] > 0


def test_original_feature_names():
    assert te.original_feature("num__GENHLTH") == "GENHLTH"
    assert te.original_feature("cat___SMOKER3_1.0") == "_SMOKER3"
    assert te.original_feature("cat__ECIGNOW3_nan") == "ECIGNOW3"


def test_evaluate_test_end_to_end_and_guard(env):
    tmp, cfg = env
    bundle.build_bundle(cfg, allow_unpinned=True)
    r = te.evaluate_test(cfg)
    saved = (tmp / "reports" / "metrics" / te.RESULT_FILE).read_text()
    json.loads(saved, parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
    assert r["split"] == "test" and set(r["discrimination"]["models"]) == {"champion", "dummy", "lr_age_bmi_sex",
                                                                          "lr_full"}
    assert set(r["operating_points"]) == {"screening", "high_specificity"}
    assert sum(b["n"] for b in r["risk_bands"]) == r["n_rows"]
    assert r["shap"]["additivity_max_error"] < 1e-3
    assert r["permutation_importance"]["ranking"][0] == "GENHLTH"  # the label was built from it
    assert "BMI (WEIGHT2+HEIGHT3)" in r["permutation_importance"]["groups"]
    for f in ("pr_roc_test", "reliability_test", "permutation_importance_test", "shap_importance_test"):
        assert (tmp / "reports" / "figures" / f"{f}.png").exists()

    r2 = te.evaluate_test(cfg)  # same bundle: allowed, identical numbers, logged
    assert len(r2["runs"]) == 2 and r2["discrimination"] == r["discrimination"]

    PARAMS["n_estimators"] = 31  # a different bundle must not see the test set silently
    try:
        _freeze(cfg)
        bundle.build_bundle(cfg, allow_unpinned=True)
        with pytest.raises(RuntimeError, match="already used"):
            te.evaluate_test(cfg)
        assert len(te.evaluate_test(cfg, allow_new_model=True)["runs"]) == 3
    finally:
        PARAMS["n_estimators"] = 30


def test_evaluate_test_refuses_bundle_from_other_config(env):
    tmp, cfg = env
    bundle.build_bundle(cfg, allow_unpinned=True)
    PARAMS["learning_rate"] = 0.2
    try:
        _freeze(cfg)  # frozen config changed after the bundle was built
        with pytest.raises(ValueError, match="frozen config"):
            te.evaluate_test(cfg)
    finally:
        PARAMS["learning_rate"] = 0.1


def test_clinical_checks_mechanics(env):
    from diabetes_risk.evaluation import clinical_checks as cc
    _, cfg = env
    bundle.build_bundle(cfg, allow_unpinned=True)
    model = joblib.load(bundle.model_dir() / bundle.MODEL_FILE)
    X, _ = selection.load_train(cfg, sample_size=300)
    out = {c["check"]: c for c in cc.run_checks(model, X)}
    assert set(out) == {name for name, _ in cc.CHECKS}
    assert out["general health excellent -> poor"]["passed"]  # synthetic label was built from GENHLTH


@pytest.mark.skipif(
    not (bundle.model_dir() / bundle.MODEL_FILE).is_file() or not (data_root() / CFG["paths"]["train_parquet"]).is_file(),
    reason="needs the real bundle and processed/train.parquet (Day 4b)",
)
def test_real_bundle_passes_clinical_checks():
    from diabetes_risk.evaluation import clinical_checks as cc
    model = joblib.load(bundle.model_dir() / bundle.MODEL_FILE)
    X, _ = selection.load_train(CFG, sample_size=1000)
    failed = [c for c in cc.run_checks(model, X) if not c["passed"]]
    assert not failed, failed


def test_portable_xgb_pickles_model_format_not_memory_snapshot():
    import pickle
    from diabetes_risk.modeling.portable import PortableXGBClassifier
    X, y = _labelled(600, 4).drop(columns=["target", "_RACEGR3", "_INCOMG1"]), _labelled(600, 4)["target"]
    from diabetes_risk.modeling.zoo import make_experiment_pipeline
    pipe = make_experiment_pipeline("xgb", CFG, engineered=False, params=PARAMS, n_jobs=1).fit(X, y)
    assert isinstance(pipe[-1], PortableXGBClassifier)
    blob = pickle.dumps(pipe)
    assert b"_booster_ubj" in blob and hasattr(pipe[-1], "_Booster")  # pickling must not strip the live model
    np.testing.assert_array_equal(pickle.loads(blob).predict_proba(X), pipe.predict_proba(X))


def test_reserialize_old_bundle_keeps_predictions_and_test_guard(env):
    from xgboost import XGBClassifier
    tmp, cfg = env
    bundle.build_bundle(cfg, allow_unpinned=True)
    mdir = tmp / "models"
    model = joblib.load(mdir / bundle.MODEL_FILE)
    old = XGBClassifier(**model[-1].get_params())
    old.__dict__.update(model[-1].__dict__)
    model.steps[-1] = ("model", old)  # what a pre-fix bundle looks like
    joblib.dump(model, mdir / bundle.MODEL_FILE, compress=3)
    meta = json.loads((mdir / bundle.METADATA_FILE).read_text())
    meta["model_sha256"] = bundle.file_sha256(mdir / bundle.MODEL_FILE)
    (mdir / bundle.METADATA_FILE).write_text(json.dumps(meta))
    te.evaluate_test(cfg)

    new_meta = bundle.reserialize_bundle(cfg, n_rows=500)
    assert new_meta["reserialized"]["from_sha256"] == meta["model_sha256"]
    assert new_meta["model_sha256"] == bundle.file_sha256(mdir / bundle.MODEL_FILE) != meta["model_sha256"]
    assert type(joblib.load(mdir / bundle.MODEL_FILE)[-1]).__name__ == "PortableXGBClassifier"
    assert bundle.reserialize_bundle(cfg) == new_meta  # idempotent
    r = te.evaluate_test(cfg)  # same model in a portable file: allowed without --allow-new-model
    assert len(r["runs"]) == 2
