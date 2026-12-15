"""Every text on the page has a Vietnamese and a Chinese version, and the sample people are valid answers."""
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from diabetes_risk import static_demo as sd
from diabetes_risk.api.schemas import DISCLAIMER, ScreeningForm
from diabetes_risk.api.service import ModelService
from diabetes_risk.modeling.bundle import MODEL_FILE, model_dir

FRONTEND = sd.FRONTEND_DIR
LITERAL = r'"((?:[^"\\\n]|\\.)*)"'
SAME_IN_EVERY_LANGUAGE = {"cm", "ft", "in", "Feet"}

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _from_node(expression: str):
    run = subprocess.run([shutil.which("node"), "-e", f"process.stdout.write(JSON.stringify({expression}))"],
                         cwd=FRONTEND, capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(run.stdout)


@pytest.fixture(scope="module")
def texts():
    return _from_node('require("./languages.js").TEXT')


@pytest.fixture(scope="module")
def samples():
    return _from_node('require("./samples.js")')


class _PageText(HTMLParser):
    """Visible text, labels, title and description of index.html, except the language names."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found, self._skip, self._in_langs = set(), False, False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self._skip = tag in ("script", "style") or "data-lang" in attrs
        if attrs.get("aria-label"):
            self.found.add(attrs["aria-label"])
        if attrs.get("name") == "description":
            self.found.add(attrs["content"])

    def handle_endtag(self, tag):
        self._skip = False

    def handle_data(self, data):
        text = " ".join(data.split())
        if text and not self._skip:
            self.found.add(text)


def _page_text() -> set[str]:
    parser = _PageText()
    parser.feed((FRONTEND / "index.html").read_text(encoding="utf-8"))
    return parser.found


def _script_text() -> set[str]:
    """Text in the scripts: arguments of t() and parts(), labels, and any other literal that reads like a sentence."""
    found = set()
    for name in ("app.js", "charts.js", "samples.js"):
        code = (FRONTEND / name).read_text(encoding="utf-8")
        found |= set(re.findall(r"\b(?:t|parts)\(\s*" + LITERAL, code))
        found |= {s for s in re.findall(LITERAL, code) if re.match(r"[A-Z].* ", s)}
        for block in re.findall(r"_LABELS = \{(.*?)\}", code):
            found |= set(re.findall(LITERAL, block))
    engine = (sd.ENGINE_DIR / "engine.js").read_text(encoding="utf-8")
    found |= set(re.findall(r"(?:privacy:|new Error\()\s*" + LITERAL, engine))
    return {json.loads(f'"{s}"') for s in found}


def test_everything_on_the_page_is_translated(texts):
    facts = json.loads((model_dir() / "display_facts.json").read_text(encoding="utf-8"))
    groups = {g["group"] for g in facts["limitations"]["under_prediction"]}
    used = _page_text() | _script_text() | groups | {DISCLAIMER}
    assert len(used) > 200
    assert not used - set(texts), "no translation"
    assert not set(texts) - used, "translation of text that is no longer used"


def test_translations_are_complete(texts):
    placeholders = lambda s: sorted(re.findall(r"\{\w+\}", s))  # noqa: E731
    for english, versions in texts.items():
        assert len(versions) == 2 and all(v.strip() for v in versions), english
        for version in versions:
            assert placeholders(version) == placeholders(english), english
        if english not in SAME_IN_EVERY_LANGUAGE:
            assert english not in versions, english
        assert re.search(r"[一-鿿]|^\{", versions[1]), english


def test_numbers_survive_translation(texts):
    digits = lambda s: set(re.findall(r"\d+", re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", s)))  # noqa: E731
    for english, versions in texts.items():
        for version in versions:
            assert digits(english) <= digits(version), (english, version)


def test_sample_people_are_accepted_and_cover_every_band(samples):
    assert len(samples) == 6
    assert len({s["name"] for s in samples}) == 6
    forms = [ScreeningForm.model_validate(s["answers"]) for s in samples]
    for person, form in zip(samples, forms):
        assert str(form.age) in person["name"]
        assert person["name"].startswith("Woman" if form.sex == "female" else "Man")
    if not (model_dir() / MODEL_FILE).is_file():
        pytest.skip("needs the real bundle")
    service = ModelService(model_dir())
    assert service.load(), service.reason
    assert not any(sd.python_errors(s["answers"], service.features) for s in samples)
    frame = sd.pd.DataFrame([sd.form_to_codes(f) for f in forms], columns=service.features, dtype="float64")
    p = service.pipeline.predict_proba(frame)[:, 1]
    bands = {next(b.name for b in service.bands if b.min_prob <= v < b.max_prob) for v in p}
    assert bands == {b.name for b in service.bands}


def test_page_offers_the_languages_of_the_table():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert set(re.findall(r'data-lang="(\w+)"', html)) == set(_from_node('require("./languages.js").LANGUAGES'))
    order = [html.index(f'src="{name}.js"') for name in ("languages", "charts", "samples", "app")]
    assert order == sorted(order)
