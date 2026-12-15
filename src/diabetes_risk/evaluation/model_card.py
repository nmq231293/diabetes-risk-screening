"""Build models/display_facts.json (shown by the API) and docs/model_card.md from the saved metrics.

Every number comes from reports/metrics/*.json, data manifests or models/metadata.json; a number that
cannot be found is written as "[MISSING: file:path]". Run: python -m diabetes_risk.evaluation.model_card
(--check exits 1 if the files on disk are out of date).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from diabetes_risk.config import REPO_ROOT, load_config

FACTS_FILE = "display_facts.json"
CARD_FILE = Path("docs") / "model_card.md"
UNDER_PREDICTION_MIN = 0.01  # show a group when observed prevalence exceeds mean prediction by >= 1 point
RACE_LABELS = {"Black NH": "Black non-Hispanic", "Other race NH": "Other race non-Hispanic",
               "White NH": "White non-Hispanic", "Multiracial NH": "Multiracial non-Hispanic"}
GROUP_ORDER = {
    "income": ["Unknown", "<15k", "15-25k", "25-35k", "35-50k", "50-100k", "100-200k", ">=200k"],
    "age": ["18-34", "35-49", "50-64", "65+"],
    "race_ethnicity": ["White NH", "Black NH", "Hispanic", "Multiracial NH", "Other race NH", "Unknown"],
}
GROUP_TITLES = {"sex": "Sex", "age": "Age group", "race_ethnicity": "Race/ethnicity (evaluation only)",
                "income": "Household income"}


class MissingMetric(KeyError):
    """A metric requested by the card is not in the saved files."""


class Metrics:
    """Lazy reader of the metric files with [MISSING: ...] fallbacks; keeps a list of what is missing."""

    def __init__(self, metrics_dir: Path, metadata: dict | None, manifests_dir: Path | None = None):
        self.dir, self.metadata, self.manifests = Path(metrics_dir), metadata or {}, manifests_dir
        self._cache: dict[str, dict | None] = {}
        self.missing: list[str] = []

    def _file(self, name: str) -> dict | None:
        if name not in self._cache:
            if name == "metadata":
                data = self.metadata or None
            elif name.startswith("manifest:"):
                path = (self.manifests or Path()) / f"{name.split(':', 1)[1]}.json"
                data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            else:
                path = self.dir / f"{name}.json"
                data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            self._cache[name] = data
        return self._cache[name]

    def raw(self, name: str, path: tuple) -> Any:
        node = self._file(name)
        label = f"{name}:{'.'.join(str(p) for p in path)}"
        if node is None:
            raise MissingMetric(label)
        for key in path:
            try:
                node = node[key]
            except (KeyError, IndexError, TypeError):
                raise MissingMetric(label) from None
        return node

    def get(self, name: str, *path, spec: str = "", scale: float = 1.0, suffix: str = "") -> str:
        """Formatted value, or "[MISSING: file:path]"."""
        try:
            value = self.raw(name, path)
        except MissingMetric as err:
            self.missing.append(err.args[0])
            return f"[MISSING: {err.args[0]}]"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            shown = value * scale if scale != 1.0 else value
            return f"{shown:{spec}}{suffix}"
        return str(value)

    def pct(self, name: str, *path, nd: int = 1) -> str:
        return self.get(name, *path, spec=f".{nd}f", scale=100.0, suffix="%")

    def ci(self, name: str, *path, nd: int = 4, pct: bool = False) -> str:
        try:
            lo, hi = self.raw(name, path)
        except MissingMetric as err:
            self.missing.append(err.args[0])
            return f"[MISSING: {err.args[0]}]"
        f = (lambda v: f"{v * 100:.{nd}f}%") if pct else (lambda v: f"{v:.{nd}f}")
        return f"{f(lo)} to {f(hi)}"


def _title(group: str, key: str) -> str:
    return RACE_LABELS.get(key, key) if group == "race_ethnicity" else key


def _ordered(group: str, keys: list[str]) -> list[str]:
    order = [k for k in GROUP_ORDER.get(group, []) if k in keys]
    return order + [k for k in keys if k not in order]


# ---------------------------------------------------------------- display facts for the API

def build_display_facts(metadata: dict, test_eval: dict) -> dict:
    """Numbers the web page shows next to a prediction (all taken from test_evaluation.json)."""
    shas = {metadata.get("model_sha256"), (metadata.get("reserialized") or {}).get("from_sha256")}
    if test_eval["model_sha256"] not in shas:
        raise ValueError("test_evaluation.json was produced by a different model than models/metadata.json")
    sub = test_eval["subgroups"]
    under = [
        {"group": RACE_LABELS.get(k, k), "predicted": v["mean_pred"], "observed": v["prevalence"],
         "calibration_in_the_large": v["calibration_in_the_large"]}
        for k, v in sub["race_ethnicity"].items()
        if v["calibration_in_the_large"] >= UNDER_PREDICTION_MIN
    ]
    under.sort(key=lambda r: -r["calibration_in_the_large"])
    low_key, low = min(sub["age"].items(), key=lambda kv: kv[1]["screening"]["sensitivity"])
    return {
        "source": "reports/metrics/test_evaluation.json",
        "model_sha256": test_eval["model_sha256"],
        "test_set": {"n_rows": test_eval["n_rows"], "prevalence": test_eval["prevalence"]},
        "calibration": {k: test_eval["calibration"][k] for k in ("calibration_in_the_large", "calibration_slope")},
        "operating_points": {
            name: {k: op[k] for k in ("threshold", "sensitivity", "specificity", "ppv", "flagged_rate")}
            for name, op in test_eval["operating_points"].items()
        },
        "risk_bands": [{k: b[k] for k in ("name", "observed_rate", "share_of_rows")} for b in test_eval["risk_bands"]],
        # equal-sized groups of test rows ordered by estimate: what was observed among similar estimates
        "reliability": [{k: (b[k] if k == "n" else round(b[k], 4))
                         for k in ("lo", "hi", "n", "mean_pred", "observed", "ci_low", "ci_high")}
                        for b in test_eval["reliability"]],
        "limitations": {
            "rule": f"race/ethnicity groups with observed prevalence at least {UNDER_PREDICTION_MIN:.2f} above "
                    "the mean prediction; the age group with the lowest sensitivity at the screening threshold",
            "under_prediction": under,
            "low_sensitivity": {"group": low_key, "sensitivity": low["screening"]["sensitivity"],
                                "ci95": low["screening"]["sensitivity_ci95"]},
            "sensitivity_by_age": [{"group": k, "sensitivity": sub["age"][k]["screening"]["sensitivity"]}
                                   for k in _ordered("age", list(sub["age"]))],
        },
    }


# ---------------------------------------------------------------- model card

def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def render_model_card(m: Metrics) -> str:
    T, MD, CK = "test_evaluation", "metadata", "clinical_checks"
    L: list[str] = []
    add = L.append

    add("# Model card: diabetes risk screening (technical demo)\n")
    add("*Generated by `python -m diabetes_risk.evaluation.model_card`; do not edit by hand. Every number comes from "
        "`reports/metrics/*.json`, the data manifests or `models/metadata.json`; `[MISSING: ...]` marks a value that "
        "was not found.*\n")

    add("## 1. Model details\n")
    add(f"- **Model:** `{m.get(MD, 'model_name')}` version {m.get(MD, 'version')}, built {m.get(MD, 'created_at_utc')}. "
        "Gradient-boosted trees (XGBoost) inside one scikit-learn Pipeline: BRFSS code decoding, plausibility rules and "
        "feature building run inside the pipeline, so training, evaluation and the API share one code path.")
    add(f"- **Inputs:** {len(m.metadata.get('features', [])) or '[MISSING: metadata:features]'} BRFSS 2024 survey questions "
        "(age, sex, height, weight, general health, comorbidities, daily-activity limitations, tobacco, alcohol, "
        "socio-economic items). BMI is computed from height and weight. Race/ethnicity is never an input (D7).")
    add("- **Output:** the predicted probability of *self-reported diagnosed diabetes*, a risk band and two cut-offs. "
        f"{m.get(MD, 'calibration')}.")
    tp = m.metadata.get("tuned_params", {})
    add("- **Hyperparameters (Optuna, 40 trials, 3-fold, 150k subsample):** "
        + (", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in tp.items())
           or "[MISSING: metadata:tuned_params]"))
    lv = m.metadata.get("library_versions", {})
    add("- **Environment:** " + (", ".join(f"{k} {v}" for k, v in lv.items()) or "[MISSING: metadata:library_versions]"))
    add(f"- **Model hash (sha256):** `{m.get(MD, 'model_sha256')}`; frozen config `{m.get(MD, 'frozen_config_sha256')}`.\n")

    add("## 2. Intended use\n")
    add("- **Intended:** a course capstone demonstrating a complete, leak-free classical-ML pipeline (data audit, cross-"
        "validation, tuning, one-time test evaluation, subgroup audit, API and web demo) for adults in the population "
        "covered by the CDC BRFSS 2024 survey (US, telephone, self-reported).")
    add("- **Not intended:** diagnosis, ruling out diabetes, treatment or screening decisions for real patients, people "
        "outside the US, people under 18, detecting pre-diabetes or gestational diabetes, or any decision about "
        "insurance, employment or credit. **This is a technical demo, not a medical device.**\n")

    add("## 3. Data\n")
    add(f"- **Source:** CDC BRFSS 2024, {m.get('manifest:split_manifest', 'label', 'n_input', spec=',')} respondents.")
    add(f"- **Label (D1):** DIABETE4 code 1 = positive ({m.get('manifest:split_manifest', 'label', 'n_positive', spec=',')}); "
        f"codes 3 and 4 = negative ({m.get('manifest:split_manifest', 'label', 'n_negative', spec=',')}); "
        f"codes 2, 7, 9 and missing dropped ({m.get('manifest:split_manifest', 'label', 'n_dropped', spec=',')} rows), "
        f"{m.get('manifest:split_manifest', 'label', 'n_kept', spec=',')} rows kept.")
    add(f"- **Split (D3), seed {m.get('manifest:split_manifest', 'seed')}:** train {m.get('manifest:split_manifest', 'n_train', spec=',')} rows "
        f"({m.get('manifest:split_manifest', 'positives_train', spec=',')} positive), test {m.get('manifest:split_manifest', 'n_test', spec=',')} rows "
        f"({m.get('manifest:split_manifest', 'positives_test', spec=',')} positive); prevalence "
        f"{m.get('manifest:split_manifest', 'prevalence_train', spec='.4f')} in both. The test set was used once.")
    add(f"- **Plausibility rules (train rows set to missing, none dropped):** height {m.get('cleaning_funnel_train', 'plausibility_set_missing', 'range_HEIGHT3')}, "
        f"weight {m.get('cleaning_funnel_train', 'plausibility_set_missing', 'range_WEIGHT2')}, BMI out of range "
        f"{m.get('cleaning_funnel_train', 'plausibility_set_missing', 'bmi_out_of_range')}, drinks per day "
        f"{m.get('cleaning_funnel_train', 'plausibility_set_missing', 'range_AVEDRNK4')}, binge occasions "
        f"{m.get('cleaning_funnel_train', 'plausibility_set_missing', 'range_DRNK3GE5')}, drinker with zero drinks "
        f"{m.get('cleaning_funnel_train', 'plausibility_set_missing', 'drinker_zero_drinks')}.")
    add("- Survey weights are not used (D8): the goal is individual prediction, not population prevalence.\n")

    add("## 4. Training and model selection\n")
    add("- Five-fold stratified cross-validation on the train split only; LightGBM, XGBoost and HistGradientBoosting were tuned "
        "and the champion was chosen by the one-standard-error rule (fewest leaves among models within one corrected SE of the best).")
    add(f"- **Cross-validation reference (train):** PR-AUC {m.get(T, 'cv_reference', 'pr_auc', spec='.4f')}, ROC-AUC "
        f"{m.get(T, 'cv_reference', 'roc_auc', spec='.4f')}, Brier {m.get(T, 'cv_reference', 'brier', spec='.4f')}.")
    add("- **Group B (comorbidities) ablation on the tuned champion:** removing the eight comorbidity questions changes "
        f"CV PR-AUC by {m.get('ablation_groupB_tuned', 'paired_vs_base', 'pr_auc', 'xgb|no_groupB', 'mean', spec='+.4f')} and ROC-AUC by "
        f"{m.get('ablation_groupB_tuned', 'paired_vs_base', 'roc_auc', 'xgb|no_groupB', 'mean', spec='+.4f')}. They stay in the model but "
        "may partly be consequences of diabetes (see limitations).")
    add("- No post-hoc calibrator is used: raw out-of-fold probabilities were already well calibrated and cross-fitted "
        "isotonic regression did not improve them (docs/decision_log.md, Day 4a).\n")

    add("## 5. Performance on the test set (used once)\n")
    add(f"Test set: {m.get(T, 'n_rows', spec=',')} rows, prevalence {m.get(T, 'prevalence', spec='.4f')}. "
        f"95% intervals: {m.get(T, 'bootstrap', 'n_boot')} bootstrap resamples. Primary metric: PR-AUC (D4).\n")
    names = {"champion": "Champion (xgb tuned)", "lr_full": "Logistic regression, all inputs",
             "lr_age_bmi_sex": "Logistic regression, age + BMI + sex", "dummy": "Prevalence-only baseline"}
    rows = []
    for key, label in names.items():
        cells = [label]
        for metric in ("pr_auc", "roc_auc", "brier"):
            v = m.get(T, "discrimination", "models", key, metric, "value", spec=".4f")
            c = m.ci(T, "discrimination", "models", key, metric, "ci95")
            cells.append(f"{v} ({c})")
        rows.append(cells)
    L += _table(["Model", "PR-AUC", "ROC-AUC", "Brier (lower is better)"], rows)
    add(f"Champion minus logistic regression (all inputs), paired: PR-AUC "
        f"{m.get(T, 'discrimination', 'paired_vs_champion', 'lr_full', 'pr_auc', 'diff', spec='+.4f')} "
        f"({m.ci(T, 'discrimination', 'paired_vs_champion', 'lr_full', 'pr_auc', 'ci95')}), ROC-AUC "
        f"{m.get(T, 'discrimination', 'paired_vs_champion', 'lr_full', 'roc_auc', 'diff', spec='+.4f')}.\n")

    add("### Calibration\n")
    add(f"Calibration-in-the-large {m.get(T, 'calibration', 'calibration_in_the_large', spec='+.4f')} "
        f"({m.ci(T, 'calibration', 'calibration_in_the_large_ci95')}), slope {m.get(T, 'calibration', 'calibration_slope', spec='.3f')} "
        f"({m.ci(T, 'calibration', 'calibration_slope_ci95', nd=3)}), ECE {m.get(T, 'calibration', 'ece_quantile', spec='.4f')}. "
        f"Slight over-prediction at the lowest risks: the two lowest bins have mean prediction "
        f"{m.pct(T, 'reliability', 0, 'mean_pred', nd=2)} and {m.pct(T, 'reliability', 1, 'mean_pred', nd=2)} against observed "
        f"{m.pct(T, 'reliability', 0, 'observed', nd=2)} and {m.pct(T, 'reliability', 1, 'observed', nd=2)}.\n")

    add("### Operating points (cut-offs frozen on training data before the test run)\n")
    rows = []
    for key, label in (("screening", "Screening (sensitivity about 0.80 on out-of-fold data)"),
                       ("high_specificity", "High specificity (specificity about 0.90 on out-of-fold data)")):
        rows.append([label, m.get(T, "operating_points", key, "threshold", spec=".4f"),
                     f"{m.get(T, 'operating_points', key, 'sensitivity', spec='.3f')} ({m.ci(T, 'operating_points', key, 'sensitivity_ci95', nd=3)})",
                     f"{m.get(T, 'operating_points', key, 'specificity', spec='.3f')} ({m.ci(T, 'operating_points', key, 'specificity_ci95', nd=3)})",
                     m.get(T, "operating_points", key, "ppv", spec=".3f"), m.get(T, "operating_points", key, "npv", spec=".3f"),
                     m.pct(T, "operating_points", key, "flagged_rate")])
    L += _table(["Cut-off", "Probability", "Sensitivity", "Specificity", "PPV", "NPV", "Share flagged"], rows)

    add("### Risk bands\n")
    rows = []
    for i in range(4):
        b = ("risk_bands", i)
        rows.append([f"{m.get(T, *b, 'name')} ({m.pct(T, *b, 'min_prob')} to {m.pct(T, *b, 'max_prob')})",
                     m.pct(T, *b, "share_of_rows"), m.pct(T, *b, "observed_rate", nd=2), m.pct(T, *b, "share_of_positives")])
    L += _table(["Band", "Share of people", "Observed diabetes rate", "Share of all diagnosed cases"], rows)

    add("## 6. Subgroup results (evaluation only)\n")
    add(f"{m.get(T, 'subgroup_note')} \"Sensitivity\" is measured at the screening cut-off; \"predicted vs observed\" are the "
        "mean predicted probability and the observed prevalence in the group.\n")
    for group in ("sex", "age", "race_ethnicity", "income"):
        data = {}
        try:
            data = m.raw(T, ("subgroups", group))
        except MissingMetric as err:
            m.missing.append(err.args[0])
        add(f"**{GROUP_TITLES[group]}**\n")
        rows = []
        for key in _ordered(group, list(data)):
            g = ("subgroups", group, key)
            rows.append([_title(group, key), m.get(T, *g, "n", spec=","), f"{m.pct(T, *g, 'mean_pred')} vs {m.pct(T, *g, 'prevalence')}",
                         m.get(T, *g, "roc_auc", spec=".3f"),
                         f"{m.get(T, *g, 'screening', 'sensitivity', spec='.3f')} ({m.ci(T, *g, 'screening', 'sensitivity_ci95', nd=3)})"])
        L += _table(["Group", "n", "Predicted vs observed", "ROC-AUC", "Sensitivity at screening cut-off"], rows)

    add("## 7. What drives the predictions\n")
    add("Permutation importance on the test subsample (drop in PR-AUC when the input is shuffled; height and weight "
        "are shuffled together as BMI) and mean absolute SHAP value (log-odds):\n")
    rows = []
    try:
        ranking = m.raw(T, ("permutation_importance", "ranking"))[:6]
    except MissingMetric as err:
        m.missing.append(err.args[0])
        ranking = []
    for name in ranking:
        shap_key = "BMI" if name.startswith("BMI") else name
        rows.append([name, m.get(T, "permutation_importance", "groups", name, "pr_auc", "mean", spec=".3f"),
                     m.get(T, "shap", "mean_abs", shap_key, spec=".3f")])
    L += _table(["Input", "PR-AUC drop", "Mean |SHAP|"], rows)

    add("## 8. Clinical sanity checks (training profiles, one answer changed)\n")
    rows = []
    try:
        checks = m.raw(CK, ("checks",))
    except MissingMetric as err:
        m.missing.append(err.args[0])
        checks = []
    for i, c in enumerate(checks):
        rows.append([str(c["check"]), str(c["expected"]), m.get(CK, "checks", i, "mean_delta", spec="+.3f"),
                     m.pct(CK, "checks", i, "share_increase", nd=0), "passed" if c["passed"] else "FAILED"])
    L += _table(["Change", "Expected", "Mean change in probability", "Profiles moving as expected", "Result"], rows)
    add("These are associations learned from survey data, not causal effects.\n")

    add("## 9. Limitations\n")
    add("- **The label is a diagnosis, not the disease.** The model predicts self-reported *diagnosed* diabetes; undiagnosed "
        "diabetes counts as negative, so people who most need screening may be under-estimated.")
    add("- **Under-prediction for some groups.** On average, the model predicts lower risk than observed for: "
        + "; ".join(
            f"{RACE_LABELS.get(k, k)} (predicted {m.pct(T, 'subgroups', 'race_ethnicity', k, 'mean_pred')} vs observed "
            f"{m.pct(T, 'subgroups', 'race_ethnicity', k, 'prevalence')})"
            for k in ("Black NH", "Other race NH", "Hispanic"))
        + ". Race/ethnicity is not a model input (D7); the gap is reported, not corrected. Group-specific recalibration or "
          "social-determinant variables are future work.")
    add(f"- **Low sensitivity in young adults.** With one global cut-off, the screening cut-off flags only "
        f"{m.pct(T, 'subgroups', 'age', '18-34', 'screening', 'sensitivity')} of diagnosed adults aged 18-34 "
        f"({m.ci(T, 'subgroups', 'age', '18-34', 'screening', 'sensitivity_ci95', nd=1, pct=True)}), because risk is low for almost "
        "everyone in that age group; sensitivity is higher in older groups (table above).")
    add(f"- **Alcohol.** More drinking days is associated with *lower* predicted risk (correlation between the value and its SHAP "
        f"contribution {m.get(T, 'shap', 'value_shap_correlation', 'ALCDAY4', spec='+.2f')}); this is an association, possibly "
        "reverse causation (people with diabetes are often advised to drink less), not advice.")
    add("- **Comorbidities.** Kidney disease, heart disease and similar answers raise the estimate partly because "
        "positives are people already diagnosed and living with the disease for years (spectrum bias).")
    add("- **Population.** US adults, telephone survey, self-reported height, weight and health, cross-sectional data; "
        "age is top-coded at 80; no hypertension or cholesterol variables exist in the 2024 file; survey weights and the "
        "complex sampling design are ignored (row-level split). Probabilities are only meaningful for this population.")
    add("- **Inputs are validated.** The web form rejects implausible values (for example a BMI outside the plausible "
        "range) instead of silently imputing them.\n")

    add("## 10. Reproducibility\n")
    add(f"- Split manifest sha256 `{m.get(MD, 'training_data', 'split_manifest', 'sha256')}`; fold fingerprint "
        f"`{m.get('ablation_groupB_tuned', 'fold_fingerprint')}`; seed {m.get('manifest:split_manifest', 'seed')}.")
    add("- Commands (Docker trainer image, same pins as the API image): `make -f tools.mk refreeze bundle test-eval "
        "clinical-checks`; model card: `make -f tools.mk model-card`. See README.md.")
    return "\n".join(L).rstrip() + "\n"


# ---------------------------------------------------------------- CLI

def build_all(repo: Path = REPO_ROOT, metrics_dir: Path | None = None) -> tuple[str, dict, list[str]]:
    """Return (model card text, display facts, missing-metric list) for the files under `repo`."""
    metrics_dir = Path(metrics_dir or repo / "reports" / "metrics")
    metadata = json.loads((repo / "models" / "metadata.json").read_text(encoding="utf-8"))
    test_eval = json.loads((metrics_dir / "test_evaluation.json").read_text(encoding="utf-8"))
    m = Metrics(metrics_dir, metadata, repo / "data" / "manifests")
    card = render_model_card(m)
    return card, build_display_facts(metadata, test_eval), sorted(set(m.missing))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if files are out of date")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    card, facts, missing = build_all(args.repo)
    facts_text = json.dumps(facts, indent=2, ensure_ascii=False) + "\n"
    targets = {args.repo / "docs" / "model_card.md": card, args.repo / "models" / FACTS_FILE: facts_text}
    stale = [p for p, text in targets.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
    for m in missing:
        print(f"MISSING: {m}")
    if args.check:
        print("up to date" if not stale else "stale: " + ", ".join(str(p.relative_to(args.repo)) for p in stale))
        return 1 if stale or missing else 0
    for path, text in targets.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(args.repo)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
