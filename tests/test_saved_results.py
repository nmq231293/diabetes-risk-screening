"""README results and notebook tables come from the saved metric files."""
import json

import pytest

from diabetes_risk.config import REPO_ROOT
from diabetes_risk.evaluation import saved_results as sr

README = REPO_ROOT / "README.md"


def test_readme_results_are_current():
    text = README.read_text(encoding="utf-8")
    assert sr.updated_readme(text) == text, "run: make -f tools.mk model-card"


def test_readme_states_the_model_checksum_and_disclaimer():
    text = README.read_text(encoding="utf-8")
    meta = json.loads((REPO_ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["model_sha256"] in text and "not a medical device" in text


def test_readme_block_needs_both_markers():
    with pytest.raises(ValueError, match="marker"):
        sr.updated_readme("no markers here")


@pytest.mark.parametrize("table", [sr.performance_table, sr.selection_table, sr.operating_table, sr.band_table,
                                   sr.importance_table, sr.decision_table,
                                   lambda: sr.subgroup_table("age"), lambda: sr.subgroup_table("race_ethnicity")])
def test_tables_are_complete(table):
    df = table()
    assert len(df) >= 2 and not df.isna().any().any()


def test_every_notebook_is_valid_and_has_no_errors():
    for path in sorted((REPO_ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        outputs = [o for c in nb["cells"] for o in c.get("outputs", [])]
        assert nb["cells"] and not [o for o in outputs if o["output_type"] == "error"], path.name
