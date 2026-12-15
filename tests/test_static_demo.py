"""The browser engine (static_demo/engine.js) must agree with the Python pipeline. No BRFSS rows are used here."""
import json
import re
import shutil

import pytest

from diabetes_risk import static_demo as sd
from diabetes_risk.api.service import ModelService
from diabetes_risk.modeling.bundle import MODEL_FILE, model_dir

pytestmark = [
    pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js"),
    pytest.mark.skipif(not (model_dir() / MODEL_FILE).is_file(), reason="needs the real bundle"),
]


@pytest.fixture(scope="module")
def service():
    svc = ModelService(model_dir())
    assert svc.load(), svc.reason
    return svc


@pytest.fixture(scope="module")
def model_json(tmp_path_factory):
    return sd.write_model(tmp_path_factory.mktemp("static") / "model.json")


def test_same_estimates_bands_and_flags(service, model_json):
    result = sd.compare(sd.random_forms(1500), model_json, service)
    assert result["n_accepted"] > 1400
    assert sd.is_match(result), result


def test_same_answers_are_rejected(service, model_json):
    result = sd.compare(sd.broken_forms(1500), model_json, service)
    assert result["n_accepted"] < 1500
    assert sd.is_match(result), result


def test_comparison_detects_a_wrong_engine(service, model_json, tmp_path):
    model = json.loads(model_json.read_text(encoding="utf-8"))
    model["trees"]["nodes"] = model["trees"]["nodes"][:-1]  # one tree missing
    broken = tmp_path / "model.json"
    broken.write_text(json.dumps(model), encoding="utf-8")
    assert not sd.is_match(sd.compare(sd.random_forms(200), broken, service))


def test_site_is_self_contained(tmp_path):
    out = sd.build_site(tmp_path / "site")
    html = (out / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="([^"]+)"', html)
    assert scripts.index("engine.js") < scripts.index("app.js")  # the engine must define the backend first
    for path in [*scripts, "style.css", "model.json"]:
        assert (out / path).is_file(), path
    assert not re.search(r'(?:src|href)="(?:https?:)?//', html)  # no third-party requests
    info = json.loads((out / "model.json").read_text(encoding="utf-8"))["info"]
    assert info["evaluation_facts"] and "runtime_versions" not in info


def test_saved_parity_report_is_for_the_current_model(service):
    report = json.loads(sd.REPORT.read_text(encoding="utf-8"))
    assert report["passed"] and report["test_set_used"] is False
    assert report["model_sha256"] == service.metadata["model_sha256"]
