"""Tests for the Day 3 model zoo and selection helpers (synthetic data only, no performance claims)."""
import json

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

from diabetes_risk.config import load_config
from diabetes_risk.modeling import selection
from diabetes_risk.modeling.zoo import IMBALANCE_MODES, MODEL_NAMES, make_experiment_pipeline, model_kind
from test_features import synthetic_raw

CFG = load_config()


def _xy(n: int = 500, seed: int = 0):
    X = synthetic_raw(n, seed=seed)
    y = pd.Series(np.random.default_rng(seed + 1).random(n) < 0.3, name="target").astype("int8")
    return X, y


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    """Data root in tmp with a synthetic train.parquet; reports land in tmp_path/reports."""
    root = tmp_path / "data"
    (root / "processed").mkdir(parents=True)
    X, y = _xy(600)
    X.assign(target=y).to_parquet(root / "processed" / "train.parquet")
    monkeypatch.setenv("DR_DATA_ROOT", str(root))
    return tmp_path


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("imbalance", IMBALANCE_MODES)
def test_every_zoo_pipeline_fits_and_predicts(name, imbalance):
    if name == "dummy" and imbalance != "none":
        pytest.skip("dummy only has the natural-ratio variant")
    X, y = _xy()
    pipe = make_experiment_pipeline(name, CFG, imbalance=imbalance, n_jobs=1, pos_weight=2.0)
    if name in ("rf", "lgbm", "xgb"):
        pipe.set_params(model__n_estimators=10)  # keep the test fast
    proba = pipe.fit(X, y).predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()


def test_dummy_rejects_reweighting():
    with pytest.raises(ValueError):
        make_experiment_pipeline("dummy", CFG, imbalance="smote")


@pytest.mark.parametrize("name", ["lr", "lgbm"])
def test_smote_lives_inside_imblearn_pipeline(name):
    pipe = make_experiment_pipeline(name, CFG, imbalance="smote", n_jobs=1)
    assert isinstance(pipe, ImbPipeline)
    steps = [s for s, _ in pipe.steps]
    assert steps.index("sampler") > steps.index("prep") and steps[-1] == "model"
    assert ("impute" in steps) == (model_kind(name) == "tree")
    assert isinstance(make_experiment_pipeline(name, CFG, n_jobs=1), Pipeline)


def test_smote_does_not_touch_rows_at_predict_time():
    X, y = _xy()
    pipe = make_experiment_pipeline("lr", CFG, imbalance="smote").fit(X, y)
    assert len(pipe.predict_proba(X.iloc[:37])) == 37


def test_xgb_pos_weight_only_with_class_weight():
    on = make_experiment_pipeline("xgb", CFG, imbalance="class_weight", pos_weight=5.9)
    off = make_experiment_pipeline("xgb", CFG, pos_weight=5.9)
    assert on.named_steps["model"].get_params()["scale_pos_weight"] == 5.9
    assert off.named_steps["model"].get_params()["scale_pos_weight"] == 1.0


def test_folds_are_shared_stratified_and_fingerprinted():
    _, y = _xy(1000)
    f1, fp1 = selection.make_folds(y, CFG)
    f2, fp2 = selection.make_folds(y, CFG)
    assert fp1 == fp2 and len(f1) == CFG["model_selection"]["n_splits"]
    for (a_tr, a_te), (b_tr, b_te) in zip(f1, f2):
        np.testing.assert_array_equal(a_te, b_te)
    test_idx = np.concatenate([te for _, te in f1])
    assert sorted(test_idx) == list(range(len(y)))  # each row validated exactly once
    rates = [y.iloc[te].mean() for _, te in f1]
    assert max(rates) - min(rates) < 0.02


def test_paired_difference():
    same = selection.paired_difference([0.4] * 5, [0.4] * 5, 5)
    assert same["mean"] == 0 and "corrected_t" not in same
    d = selection.paired_difference([0.42, 0.41, 0.43, 0.40, 0.42], [0.40] * 5, 5)
    assert d["mean"] == pytest.approx(0.016) and d["n_folds_a_better"] == 4 and 0 < d["p_two_sided"] < 1


def test_loss_comparison_keeps_positive_is_better():
    res = {"ref": {"cv": {"brier": {"folds": [0.12] * 5}}},
           "better": {"cv": {"brier": {"folds": [0.11, 0.10, 0.11, 0.105, 0.11]}}}}
    assert selection.compare_to(res, "ref", "brier")["better"]["mean"] > 0


def test_load_train_never_reads_test(tmp_root, monkeypatch):
    seen = []
    real = pd.read_parquet
    monkeypatch.setattr(selection.pd, "read_parquet", lambda p, **kw: seen.append(str(p)) or real(p, **kw))
    X, y = selection.load_train(CFG, sample_size=300)
    assert len(X) == 300 and list(X.columns) == CFG["features"]["use"]
    assert seen and all(p.endswith(CFG["paths"]["train_parquet"].split("/")[-1]) for p in seen)
    assert not any(p.endswith(CFG["paths"]["test_parquet"].split("/")[-1]) for p in seen)


def test_run_variants_writes_json_and_resumes(tmp_root, capsys):
    variants = {"dummy": {"name": "dummy"}, "lr": {"name": "lr"}}
    out = selection.run_variants(variants, "unit_variants.json", cfg=CFG)
    path = tmp_root / "reports" / "metrics" / "unit_variants.json"
    saved = json.loads(path.read_text())
    assert saved["split"] == "train" and saved["fold_fingerprint"] == out["fold_fingerprint"]
    for r in saved["results"].values():
        assert len(r["cv"]["pr_auc"]["folds"]) == CFG["model_selection"]["n_splits"]
        assert r["cv"]["brier"]["mean"] > 0 and r["cv"]["log_loss"]["mean"] > 0  # stored as positive losses
    selection.run_variants(variants, "unit_variants.json", cfg=CFG)
    assert capsys.readouterr().out.count("[skip]") == 2


def test_learning_curve_outputs(tmp_root, monkeypatch):
    cfg = {**CFG, "model_selection": {**CFG["model_selection"], "learning_curve_sizes": [0.3, 1.0]}}
    out = selection.run_learning_curve("lr", cfg=cfg)
    assert [p["n_train"] for p in out["points"]] == sorted(p["n_train"] for p in out["points"])
    assert (tmp_root / "reports" / "metrics" / "learning_curve_lr.json").exists()
    assert (tmp_root / "reports" / "figures" / "learning_curve_lr.png").exists()


def test_parallel_folds_give_identical_metrics(tmp_root):
    X, y = _xy(600)
    folds, _ = selection.make_folds(y, CFG)
    pipe = make_experiment_pipeline("lr", CFG, n_jobs=1)
    seq = selection.cv_evaluate(pipe, X, y, folds, n_jobs=1)
    par = selection.cv_evaluate(pipe, X, y, folds, n_jobs=2)
    assert seq["cv"] == par["cv"] and seq["train"] == par["train"]
