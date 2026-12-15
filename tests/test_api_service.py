"""Endpoint and model-loading tests with a DUMMY pipeline fitted on SYNTHETIC rows (never BRFSS)."""
import json
import re

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from diabetes_risk.api.main import create_app
from diabetes_risk.api.mapper import to_brfss_row
from diabetes_risk.api.schemas import DISCLAIMER, ScreeningForm
from diabetes_risk.api.service import RiskBand, assign_band
from diabetes_risk.config import REPO_ROOT, load_config
from diabetes_risk.preprocessing.cleaning import clean_frame, load_missing_codes
from test_api_mapper import full_form, make_synthetic_brfss_rows

SPEC = load_missing_codes()
FEATURES = load_config()["features"]["use"]
GROUP_B = ["CVDINFR4", "CVDCRHD4", "CVDSTRK3", "ASTHMA3", "CHCCOPD3", "ADDEPEV3", "CHCKDNY2", "HAVARTH4"]
FRONTEND = REPO_ROOT / "frontend"
# Placeholder thresholds/bands for the dummy bundle only; real values come from Day 4.
DUMMY_META = {
    "model_name": "dummy_logreg_synthetic",
    "version": "0.0.0-dummy",
    "created_at_utc": "2026-10-11T00:00:00Z",
    "calibration": "none (dummy)",
    "thresholds": {"screening": 0.3, "high_specificity": 0.5},
    "risk_bands": [
        {"name": "lower", "min_prob": 0.0, "max_prob": 0.3},
        {"name": "elevated", "min_prob": 0.3, "max_prob": 0.5},
        {"name": "high", "min_prob": 0.5, "max_prob": 1.0},
    ],
    "metrics_file": "reports/metrics/dummy.json",
}


def _dummy_decode(X):
    """Module-level so the dummy pipeline can be pickled."""
    return clean_frame(X, SPEC)[0]


class BrokenModel:
    """Loads fine but fails at prediction time."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        raise RuntimeError("boom")


def fit_dummy_pipeline(features: list[str]) -> Pipeline:
    """Tiny logistic regression on synthetic BRFSS-coded rows with a synthetic label."""
    X = make_synthetic_brfss_rows(300, seed=7)[features]
    rng = np.random.default_rng(7)
    age = X["_AGE80"].to_numpy()
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-(age - 50) / 10))).astype(int)
    pipe = Pipeline([
        ("decode", FunctionTransformer(_dummy_decode)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    return pipe.fit(X, y)


def write_bundle(path, model, model_features, **meta_overrides):
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "champion.joblib")
    meta = {**DUMMY_META, "features": model_features, **meta_overrides}
    (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def dummy_pipeline():
    return fit_dummy_pipeline(FEATURES)


@pytest.fixture()
def client(tmp_path, dummy_pipeline):
    app = create_app(model_dir=write_bundle(tmp_path / "models", dummy_pipeline, FEATURES), frontend_dir=FRONTEND)
    with TestClient(app) as c:
        yield c


def payload(**overrides) -> dict:
    return full_form(**overrides).model_dump(exclude_none=True)


# ---------- not ready ----------

def test_not_ready_without_bundle(tmp_path):
    with TestClient(create_app(model_dir=tmp_path, frontend_dir=FRONTEND)) as c:
        assert c.get("/health/live").status_code == 200
        r = c.get("/health/ready")
        assert r.status_code == 503 and "champion.joblib" in r.json()["reason"]
        assert c.get("/model-info").status_code == 503
        assert c.post("/predict", json=payload()).status_code == 503
        assert c.get("/").status_code == 200  # frontend still served


@pytest.mark.parametrize("override,reason", [
    ({"thresholds": {"high_specificity": 0.5}}, "screening"),
    ({"thresholds": {"screening": 1.5, "high_specificity": 0.5}}, "between 0 and 1"),
    ({"risk_bands": [{"name": "a", "min_prob": 0, "max_prob": 0.4},
                     {"name": "b", "min_prob": 0.5, "max_prob": 1}]}, "gap or overlap"),
    ({"risk_bands": [{"name": "a", "min_prob": 0.1, "max_prob": 1}]}, "start at 0"),
    ({"features": FEATURES + ["DIABETE4"]}, "DIABETE4"),
    ({"model_name": None}, ""),
])
def test_not_ready_when_metadata_breaks_contract(tmp_path, dummy_pipeline, override, reason):
    meta = {k: v for k, v in override.items() if v is not None}
    model_dir = write_bundle(tmp_path, dummy_pipeline, FEATURES, **meta)
    if "model_name" in override:  # drop a required key
        data = json.loads((model_dir / "metadata.json").read_text())
        data.pop("model_name")
        (model_dir / "metadata.json").write_text(json.dumps(data))
    with TestClient(create_app(model_dir=model_dir, frontend_dir=FRONTEND)) as c:
        r = c.get("/health/ready")
        assert r.status_code == 503 and reason in r.json()["reason"]


@pytest.mark.parametrize("model,reason", [({"not": "a model"}, "predict_proba"), (BrokenModel(), "boom")])
def test_not_ready_when_model_is_unusable(tmp_path, model, reason):
    with TestClient(create_app(model_dir=write_bundle(tmp_path, model, FEATURES), frontend_dir=FRONTEND)) as c:
        r = c.get("/health/ready")
        assert r.status_code == 503 and reason in r.json()["reason"]


# ---------- ready ----------

def test_ready_and_model_info(client):
    assert client.get("/health/ready").json()["status"] == "ready"
    info = client.get("/model-info").json()
    assert info["features"] == FEATURES
    assert info["thresholds"] == DUMMY_META["thresholds"]
    assert [b["name"] for b in info["risk_bands"]] == ["lower", "elevated", "high"]
    assert {q["column"] for q in info["questions"]} == set(FEATURES)
    assert info["disclaimer"] == DISCLAIMER


def test_predict_matches_pipeline_on_mapped_row(client, dummy_pipeline):
    body = payload(age=67, weight_unit="lb", weight=230, alcohol_frequency="per_week", alcohol_days=2,
                   drinks_per_occasion=3, binge_occasions=1)
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    expected = dummy_pipeline.predict_proba(to_brfss_row(ScreeningForm(**body), FEATURES))[0, 1]
    assert out["probability"] == pytest.approx(expected, abs=1e-12)
    band = out["risk_band"]
    assert band["min_prob"] <= out["probability"] < band["max_prob"] or out["probability"] == 1.0
    assert out["flagged"] == {k: out["probability"] >= t for k, t in DUMMY_META["thresholds"].items()}
    assert out["model_version"] == "0.0.0-dummy" and out["disclaimer"] == DISCLAIMER


def test_predict_reports_unknown_answers(client):
    out = client.post("/predict", json=payload()).json()
    assert "general_health" in out["unknown_answers"] and "weight_unit" not in out["unknown_answers"]


@pytest.mark.parametrize("override", [
    {"age": 17}, {"sex": "x"}, {"general_health": "great"}, {"extra_field": 1},
    {"physical_unwell_days": 31}, {"weight_unit": "kg", "weight": 500},
    {"weight_unit": "kg", "weight": 23, "height_unit": "cm", "height_cm": 200},  # BMI 5.8
    {"alcohol_frequency": "per_week", "alcohol_days": 2, "drinks_per_occasion": 31, "binge_occasions": 0},
])
def test_predict_rejects_invalid_input(client, override):
    body = {**payload(), **override}
    assert client.post("/predict", json=body).status_code == 422


def test_predict_lists_missing_answers(client):
    body = payload()
    for f in ("stroke", "income"):
        body.pop(f)
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert {d["loc"][-1] for d in r.json()["detail"]} == {"stroke", "income"}


def test_model_without_group_b_does_not_need_comorbidity_answers(tmp_path):
    feats = [f for f in FEATURES if f not in GROUP_B]
    model_dir = write_bundle(tmp_path, fit_dummy_pipeline(feats), feats)
    with TestClient(create_app(model_dir=model_dir, frontend_dir=FRONTEND)) as c:
        body = {k: v for k, v in payload().items()
                if k not in ("heart_attack", "coronary_heart_disease", "stroke", "asthma", "copd",
                             "depression", "kidney_disease", "arthritis")}
        assert c.post("/predict", json=body).status_code == 200
        assert "stroke" not in {q["field"] for q in c.get("/model-info").json()["questions"]}


def test_library_version_mismatch_is_reported(tmp_path, dummy_pipeline):
    model_dir = write_bundle(tmp_path, dummy_pipeline, FEATURES, library_versions={"scikit-learn": "0.0.1"})
    with TestClient(create_app(model_dir=model_dir, frontend_dir=FRONTEND)) as c:
        assert any("scikit-learn trained with 0.0.1" in w for w in c.get("/model-info").json()["warnings"])


def test_assign_band_uses_half_open_intervals():
    bands = [RiskBand("low", 0.0, 0.2), RiskBand("mid", 0.2, 0.6), RiskBand("high", 0.6, 1.0)]
    assert assign_band(0.0, bands).name == "low"
    assert assign_band(0.2, bands).name == "mid"
    assert assign_band(0.5999, bands).name == "mid"
    assert assign_band(1.0, bands).name == "high"


# ---------- frontend ----------

def test_frontend_is_served_with_disclaimer(client):
    html = client.get("/").text
    assert "not a medical device" in html.lower()
    for path in set(re.findall(r'(?:src|href)="([a-z]+\.(?:js|css))"', html)):
        assert client.get(f"/{path}").status_code == 200, path


def test_frontend_layout_cannot_reveal_hidden_questions():
    css = (FRONTEND / "style.css").read_text(encoding="utf-8")  # a display rule once showed feet/inches with cm chosen
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important", css)


def test_frontend_options_match_the_api_schema():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    schema = ScreeningForm.model_json_schema()["properties"]
    for field, prop in schema.items():
        allowed = {v for part in prop.get("anyOf", [prop]) for v in part.get("enum", [])}
        shown = set(re.findall(rf'<input type="radio" name="{field}" value="([a-z0-9_]+)"', html))
        select = re.search(rf'<select id="{field}".*?</select>', html, re.S)
        if select:
            shown |= set(re.findall(r'<option value="([a-z0-9_]+)"', select.group()))
        assert shown == allowed, field


def test_frontend_has_an_input_for_every_form_field():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    names = set(re.findall(r'name="([a-z_]+)"', html))
    assert set(ScreeningForm.model_fields) <= names
