"""Tests for display facts and the model card generator (synthetic metrics; real files only if present)."""
import copy
import json

import pytest
from fastapi.testclient import TestClient

from diabetes_risk.api.main import create_app
from diabetes_risk.evaluation import model_card as mc
from test_api_service import FEATURES, FRONTEND, fit_dummy_pipeline, write_bundle

SHA = "a" * 64
OP = {"threshold": 0.3, "sensitivity": 0.8, "specificity": 0.7, "ppv": 0.3, "npv": 0.95, "flagged_rate": 0.4}


def fake_eval(sha: str = SHA) -> dict:
    sub = lambda cit, sens: {"mean_pred": 0.1, "prevalence": 0.1 + cit, "calibration_in_the_large": cit,
                             "screening": {"sensitivity": sens, "sensitivity_ci95": [sens - 0.01, sens + 0.01]}}
    return {
        "model_sha256": sha, "n_rows": 100, "prevalence": 0.15,
        "calibration": {"calibration_in_the_large": 0.0, "calibration_slope": 1.0},
        "operating_points": {"screening": {**OP}, "high_specificity": {**OP, "threshold": 0.5}},
        "risk_bands": [{"name": "low", "observed_rate": 0.02, "share_of_rows": 0.5}],
        "reliability": [{"bin": 0, "lo": 0.0, "hi": 0.2, "n": 50, "positives": 1, "mean_pred": 0.1, "observed": 0.02,
                         "ci_low": 0.01, "ci_high": 0.1}],
        "subgroups": {
            "race_ethnicity": {"Black NH": sub(0.04, 0.8), "White NH": sub(-0.01, 0.8), "Hispanic": sub(0.005, 0.8)},
            "age": {"18-34": sub(0.0, 0.1), "65+": sub(0.0, 0.9)},
        },
    }


META = {"model_sha256": SHA, "thresholds": {"screening": 0.3, "high_specificity": 0.5}}


def test_facts_pick_only_groups_above_threshold():
    facts = mc.build_display_facts(META, fake_eval())
    assert [g["group"] for g in facts["limitations"]["under_prediction"]] == ["Black non-Hispanic"]
    assert facts["limitations"]["low_sensitivity"]["group"] == "18-34"
    assert [g["group"] for g in facts["limitations"]["sensitivity_by_age"]] == ["18-34", "65+"]


def test_facts_carry_the_observed_rate_of_each_estimate_group():
    assert mc.build_display_facts(META, fake_eval())["reliability"] == [
        {"lo": 0.0, "hi": 0.2, "n": 50, "mean_pred": 0.1, "observed": 0.02, "ci_low": 0.01, "ci_high": 0.1}]


def test_facts_refuse_other_model():
    with pytest.raises(ValueError, match="different model"):
        mc.build_display_facts(META, fake_eval(sha="b" * 64))


def test_facts_accept_reserialized_sha():
    meta = {**META, "model_sha256": "c" * 64, "reserialized": {"from_sha256": SHA}}
    assert mc.build_display_facts(meta, fake_eval())["model_sha256"] == SHA


def test_metrics_reports_missing_instead_of_guessing(tmp_path):
    m = mc.Metrics(tmp_path, {}, None)
    assert m.get("test_evaluation", "n_rows") == "[MISSING: test_evaluation:n_rows]"
    assert m.pct("metadata", "x") == "[MISSING: metadata:x]"
    assert m.missing == ["test_evaluation:n_rows", "metadata:x"]


def test_card_renders_with_empty_inputs_and_flags_missing(tmp_path):
    text = mc.render_model_card(mc.Metrics(tmp_path, {}, None))
    assert "[MISSING:" in text and "technical demo, not a medical device" in text.lower()


# ---- API serves the facts ----

def _client(tmp_path, facts):
    pipe = fit_dummy_pipeline(FEATURES)
    d = write_bundle(tmp_path, pipe, FEATURES, model_sha256=SHA)
    if facts is not None:
        (d / mc.FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    return TestClient(create_app(model_dir=d, frontend_dir=FRONTEND))


def _facts():
    return mc.build_display_facts({"model_sha256": SHA}, fake_eval())  # dummy bundle thresholds are 0.3 / 0.5


def test_api_serves_facts_when_consistent(tmp_path):
    with _client(tmp_path, _facts()) as c:
        info = c.get("/model-info").json()
        assert info["evaluation_facts"]["test_set"]["n_rows"] == 100
        assert not [w for w in info["warnings"] if mc.FACTS_FILE in w]


def test_api_ignores_facts_with_wrong_threshold(tmp_path):
    bad = copy.deepcopy(_facts())
    bad["operating_points"]["screening"]["threshold"] = 0.31
    with _client(tmp_path, bad) as c:
        info = c.get("/model-info").json()
        assert info["evaluation_facts"] is None and any("threshold" in w for w in info["warnings"])
        assert c.get("/health/ready").status_code == 200  # predictions still work


def test_api_works_without_facts_file(tmp_path):
    with _client(tmp_path, None) as c:
        info = c.get("/model-info").json()
        assert info["evaluation_facts"] is None and any(mc.FACTS_FILE in w for w in info["warnings"])


# ---- real files (skipped on a fresh clone) ----

REAL = mc.REPO_ROOT / "reports" / "metrics" / "test_evaluation.json"


@pytest.mark.skipif(not (REAL.is_file() and (mc.REPO_ROOT / "models" / "metadata.json").is_file()),
                    reason="needs reports/metrics/test_evaluation.json and models/metadata.json")
def test_committed_card_and_facts_are_current_and_complete():
    card, facts, missing = mc.build_all()
    assert missing == []
    assert (mc.REPO_ROOT / "docs" / "model_card.md").read_text(encoding="utf-8") == card
    assert json.loads((mc.REPO_ROOT / "models" / mc.FACTS_FILE).read_text(encoding="utf-8")) == facts
