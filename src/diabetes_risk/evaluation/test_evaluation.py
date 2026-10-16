"""Day 4b: the one-time evaluation of the frozen bundle on the sealed TEST set.

Baselines, bootstrap CIs, calibration, operating points, risk bands, subgroups, permutation importance
and SHAP all come from one run. A second run is refused if the bundle changed (see `guard`).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from diabetes_risk.config import data_root, load_config
from diabetes_risk.evaluation.thresholds import confusion_at, risk_band_table
from diabetes_risk.modeling.bundle import METADATA_FILE, MODEL_FILE, file_sha256, installed_versions, model_dir
from diabetes_risk.modeling.calibration import calibration_metrics, plot_reliability, reliability_table
from diabetes_risk.modeling.freeze import load_frozen
from diabetes_risk.modeling.selection import _write, load_train, metrics_path
from diabetes_risk.modeling.zoo import make_experiment_pipeline
from diabetes_risk.preprocessing.cleaning import clean_frame, load_missing_codes

RESULT_FILE = "test_evaluation.json"
CHAMPION = "champion"
EPS = 1e-15


# --- data -------------------------------------------------------------------

def load_test(cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Model inputs, target and decoded subgroup columns from the sealed test split."""
    use = cfg["features"]["use"]
    sub_cols = [g["column"] for g in cfg["evaluation"]["subgroups"].values()]
    cols = list(dict.fromkeys(use + sub_cols + ["target"]))
    df = pd.read_parquet(data_root() / cfg["paths"]["test_parquet"], columns=cols).reset_index(drop=True)
    spec = load_missing_codes(cfg)
    decoded, _ = clean_frame(df[sub_cols], {c: spec[c] for c in sub_cols})
    return df[use], df["target"].astype("int8"), decoded


def subgroup_labels(decoded: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    """One labelled Series per subgroup variable; missing codes become 'Unknown'."""
    out = {}
    for name, g in cfg["evaluation"]["subgroups"].items():
        s = decoded[g["column"]]
        if "bins" in g:
            lab = pd.cut(s, bins=g["bins"], labels=g["labels"], right=False).astype(object)
        else:
            lab = s.map({float(k): v for k, v in g["labels"].items()})
        out[name] = lab.where(lab.notna(), "Unknown").astype(str)
    return out


# --- baselines ----------------------------------------------------------------

def baseline_pipelines(cfg: dict) -> dict:
    """Dummy (prevalence), LR on age + BMI + sex, LR on all model inputs; fitted on TRAIN only."""
    ft = cfg["feature_types"]
    keep = {"_AGE80", "SEXVAR"}  # BMI is derived from WEIGHT2/HEIGHT3 and stays
    others = [c for t in ("binary", "ordinal", "nominal", "numeric") for c in ft[t] if c not in keep]
    return {
        "dummy": make_experiment_pipeline("dummy", cfg),
        "lr_age_bmi_sex": make_experiment_pipeline("lr", cfg, engineered=False, exclude=others),
        "lr_full": make_experiment_pipeline("lr", cfg, engineered=False),
    }


# --- metrics + bootstrap ------------------------------------------------------

def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])}


def _ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return [float("nan"), float("nan")]
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_models(y: np.ndarray, preds: dict[str, np.ndarray], idx: np.ndarray,
                     reference: str = CHAMPION) -> dict:
    """Point estimate + 95% CI per model, and paired reference - other differences on the same resamples."""
    names = list(preds)
    point = {m: _scores(y, preds[m]) for m in names}
    boot = {m: {k: np.empty(len(idx)) for k in point[m]} for m in names}
    for b, ix in enumerate(idx):
        yb = y[ix]
        if yb.min() == yb.max():
            for m in names:
                for k in boot[m]:
                    boot[m][k][b] = np.nan
            continue
        for m in names:
            for k, v in _scores(yb, preds[m][ix]).items():
                boot[m][k][b] = v
    out = {"models": {m: {k: {"value": round(float(v), 4), "ci95": _ci(boot[m][k])} for k, v in point[m].items()}
                      for m in names}, "paired_vs_" + reference: {}}
    for m in names:
        if m == reference:
            continue
        out["paired_vs_" + reference][m] = {
            k: {"diff": round(float(point[reference][k] - point[m][k]), 4),
                "ci95": _ci(boot[reference][k] - boot[m][k])}
            for k in ("pr_auc", "roc_auc", "brier")}
    return out


def operating_points(y: np.ndarray, p: np.ndarray, thresholds: dict[str, float], idx: np.ndarray) -> dict:
    """Sensitivity, specificity, PPV, NPV, flagged rate at each frozen threshold, with bootstrap CIs."""
    keys = ("sensitivity", "specificity", "ppv", "npv", "flagged_rate")
    out = {}
    for name, t in thresholds.items():
        point = confusion_at(y, p, t)
        flag = p >= t
        boot = {k: [] for k in keys}
        for ix in idx:
            yb, fb = y[ix].astype(bool), flag[ix]
            tp, fp = np.sum(fb & yb), np.sum(fb & ~yb)
            fn, tn = np.sum(~fb & yb), np.sum(~fb & ~yb)
            for k, (a, d) in zip(keys, ((tp, tp + fn), (tn, tn + fp), (tp, tp + fp), (tn, tn + fn), (tp + fp, len(yb)))):
                boot[k].append(a / d if d else np.nan)
        out[name] = point | {f"{k}_ci95": _ci(np.array(v)) for k, v in boot.items()}
    return out


def calibration_with_ci(y: np.ndarray, p: np.ndarray, idx: np.ndarray, n_bins: int) -> dict:
    """Calibration summary on test; CI for calibration-in-the-large and slope."""
    out = calibration_metrics(y, p, n_bins)
    from sklearn.linear_model import LogisticRegression
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    citl, slope = [], []
    for ix in idx:
        citl.append(y[ix].mean() - p[ix].mean())
        slope.append(LogisticRegression(C=np.inf).fit(lg[ix, None], y[ix]).coef_[0, 0])
    out["calibration_in_the_large_ci95"] = _ci(np.array(citl))
    out["calibration_slope_ci95"] = _ci(np.array(slope))
    return out


def subgroup_audit(y: np.ndarray, p: np.ndarray, groups: dict[str, pd.Series], t_screen: float,
                   n_boot: int, seed: int, min_class: int = 20) -> dict:
    """Per subgroup: size, prevalence, calibration-in-the-large, ROC-AUC, PR-AUC, sensitivity/PPV at screening."""
    out = {}
    for gname, lab in groups.items():
        rows = {}
        for level in sorted(lab.unique(), key=lambda v: (v == "Unknown", v)):
            m = (lab == level).to_numpy()
            yg, pg = y[m], p[m]
            npos, n = int(yg.sum()), int(m.sum())
            r = {"n": n, "positives": npos, "prevalence": round(float(yg.mean()), 4),
                 "mean_pred": round(float(pg.mean()), 4),
                 "calibration_in_the_large": round(float(yg.mean() - pg.mean()), 4)}
            if npos < min_class or n - npos < min_class:
                r["note"] = f"fewer than {min_class} positives or negatives: metrics not estimated"
                rows[level] = r
                continue
            op = confusion_at(yg, pg, t_screen)
            r |= {"roc_auc": round(float(roc_auc_score(yg, pg)), 4), "pr_auc": round(float(average_precision_score(yg, pg)), 4),
                  "brier": round(float(brier_score_loss(yg, pg)), 5),
                  "screening": {k: op[k] for k in ("sensitivity", "specificity", "ppv", "flagged_rate")}}
            bidx = boot_indices(n, n_boot, seed)
            auc, sens = [], []
            for ix in bidx:
                yb = yg[ix]
                if yb.min() == yb.max():
                    continue
                auc.append(roc_auc_score(yb, pg[ix]))
                sens.append(np.mean(pg[ix][yb == 1] >= t_screen))
            r["roc_auc_ci95"], r["screening"]["sensitivity_ci95"] = _ci(np.array(auc)), _ci(np.array(sens))
            rows[level] = r
        out[gname] = rows
    return out


# --- explanations -------------------------------------------------------------

def base_pipeline(model):
    return getattr(model, "pipeline", model)


def importance_groups(features: list[str]) -> dict[str, list[str]]:
    """Raw input columns permuted together; height and weight only matter through BMI."""
    groups = {c: [c] for c in features if c not in ("WEIGHT2", "HEIGHT3")}
    groups["BMI (WEIGHT2+HEIGHT3)"] = ["WEIGHT2", "HEIGHT3"]
    return groups


def permutation_importance_grouped(model, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]],
                                   n_repeats: int, seed: int) -> dict:
    """Drop in PR-AUC / ROC-AUC when a group of raw columns is shuffled (same permutation within a group)."""
    pos = list(model.classes_).index(1)
    p0 = model.predict_proba(X)[:, pos]
    base = {"pr_auc": average_precision_score(y, p0), "roc_auc": roc_auc_score(y, p0)}
    rng = np.random.default_rng(seed)
    out = {}
    for g, cols in groups.items():
        drops = {"pr_auc": [], "roc_auc": []}
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            pp = model.predict_proba(Xp)[:, pos]
            drops["pr_auc"].append(base["pr_auc"] - average_precision_score(y, pp))
            drops["roc_auc"].append(base["roc_auc"] - roc_auc_score(y, pp))
        out[g] = {k: {"mean": round(float(np.mean(v)), 5), "sd": round(float(np.std(v, ddof=1)), 5)}
                  for k, v in drops.items()}
    ranked = sorted(out, key=lambda g: out[g]["pr_auc"]["mean"], reverse=True)
    return {"baseline": {k: round(float(v), 4) for k, v in base.items()}, "n_rows": int(len(X)),
            "n_repeats": n_repeats, "ranking": ranked, "groups": out}


def original_feature(col: str) -> str:
    """'num__GENHLTH' -> 'GENHLTH'; 'cat__MARITAL_1.0' -> 'MARITAL' (one-hot level stripped)."""
    kind, _, name = col.partition("__")
    return name.rsplit("_", 1)[0] if kind == "cat" else name


def tree_shap(model, X: pd.DataFrame) -> dict:
    """Exact TreeSHAP from the booster itself (log-odds scale), summed back to the original features."""
    pipe = base_pipeline(model)
    Xt = pipe[:-1].transform(X)
    est = pipe[-1]
    kind = type(est).__name__
    if kind.endswith("XGBClassifier"):
        import xgboost
        contrib = est.get_booster().predict(xgboost.DMatrix(Xt, missing=np.nan), pred_contribs=True)
    elif kind == "LGBMClassifier":
        contrib = est.predict(Xt, pred_contrib=True)
    else:
        raise NotImplementedError(f"native SHAP not available for {kind}")
    vals = pd.DataFrame(contrib[:, :-1], columns=Xt.columns, index=Xt.index)
    by_feat = vals.T.groupby([original_feature(c) for c in Xt.columns]).sum().T  # additivity of SHAP values
    mean_abs = by_feat.abs().mean().sort_values(ascending=False)
    # direction: correlation between a numeric/ordinal input value and its SHAP value
    direction = {}
    for f in by_feat.columns:
        if f"num__{f}" in Xt.columns:
            v = Xt[f"num__{f}"].astype(float)
            ok = v.notna() & (v.nunique() > 1)
            if ok.sum() > 10 and by_feat.loc[ok, f].std() > 0:  # unused feature: SHAP is constant 0
                direction[f] = round(float(np.corrcoef(v[ok], by_feat.loc[ok, f])[0, 1]), 3)
    return {"scale": "log-odds", "n_rows": int(len(X)), "expected_value": round(float(contrib[0, -1]), 4),
            "mean_abs": {f: round(float(v), 5) for f, v in mean_abs.items()},
            "value_shap_correlation": direction,
            "additivity_max_error": float(np.max(np.abs(contrib.sum(axis=1) - _logit(pipe.predict_proba(X)[:, 1]))))}


def strict_json(obj):
    """Non-finite floats -> None, so the JSON file is valid for any reader."""
    if isinstance(obj, dict):
        return {k: strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


# --- plots --------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(y: np.ndarray, preds: dict[str, np.ndarray], path: Path) -> None:
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for m, p in preds.items():
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(rec, prec, lw=1.3, label=f"{m} (AP {average_precision_score(y, p):.3f})")
        a2.plot(fpr, tpr, lw=1.3, label=f"{m} (AUC {roc_auc_score(y, p):.3f})")
    a1.axhline(y.mean(), ls="--", c="grey", lw=1)
    a2.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    a1.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision-recall (test)")
    a2.set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC (test)")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(values: dict[str, float], path: Path, title: str, xlabel: str,
              errors: dict[str, float] | None = None, top: int = 20) -> None:
    plt = _plt()
    names = list(values)[:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(names) + 1.2))
    ax.barh(names, [values[n] for n in names], xerr=[errors[n] for n in names] if errors else None,
            color="#4C72B0", capsize=2)
    ax.set(title=title, xlabel=xlabel)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- orchestration --------------------------------------------------------------

def guard(path: Path, meta: dict, allow_new_model: bool) -> list[dict]:
    """Earlier runs; refuse a run with a different model unless explicitly allowed (and logged).

    A bundle that was only re-serialized (identical predictions, see bundle.reserialize_bundle) is the same model.
    """
    if not path.exists():
        return []
    old = json.loads(path.read_text(encoding="utf-8"))
    runs = old.get("runs", [])
    same = {meta.get("model_sha256"), (meta.get("reserialized") or {}).get("from_sha256")}
    if old.get("model_sha256") not in same and not allow_new_model:
        raise RuntimeError("test set was already used with a different bundle; re-running would turn the test "
                           "set into a validation set. Use --allow-new-model only with a decision-log entry.")
    return runs


def evaluate_test(cfg: dict | None = None, mdir: Path | None = None, allow_new_model: bool = False) -> dict:
    """The one-time test evaluation of the frozen bundle (see module docstring)."""
    cfg = cfg or load_config()
    ev, seed = cfg["evaluation"], cfg["seed"]
    mdir = Path(mdir or model_dir())
    frozen = load_frozen(cfg)
    meta = json.loads((mdir / METADATA_FILE).read_text(encoding="utf-8"))
    model_sha = file_sha256(mdir / MODEL_FILE)
    if meta.get("model_sha256") != model_sha:
        raise ValueError("champion.joblib does not match metadata.json")
    if meta.get("frozen_config_sha256") != frozen["content_sha256"] or meta["thresholds"] != frozen["thresholds"]:
        raise ValueError("bundle was not built from the current frozen config")
    out_path = metrics_path(RESULT_FILE, cfg)
    runs = guard(out_path, meta, allow_new_model)
    t0 = time.perf_counter()

    model = joblib.load(mdir / MODEL_FILE)
    X, y_s, decoded = load_test(cfg)
    y = y_s.to_numpy().astype(int)
    pos = list(model.classes_).index(1)
    preds = {CHAMPION: model.predict_proba(X)[:, pos]}

    Xtr, ytr = load_train(cfg)  # baselines are fitted on train only
    for name, pipe in baseline_pipelines(cfg).items():
        preds[name] = pipe.fit(Xtr, ytr).predict_proba(X)[:, 1]
    del Xtr, ytr

    idx = boot_indices(len(y), ev["n_boot"], seed)
    p = preds[CHAMPION]
    thresholds = meta["thresholds"]
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "test", "n_rows": int(len(y)), "positives": int(y.sum()), "prevalence": round(float(y.mean()), 4),
        "model_name": meta["model_name"], "model_sha256": model_sha, "frozen_config_sha256": frozen["content_sha256"],
        "bootstrap": {"n_boot": ev["n_boot"], "seed": seed, "ci": "percentile 95%, rows resampled with replacement"},
        "discrimination": bootstrap_models(y, preds, idx),
        "cv_reference": {k: frozen["cv_metrics"][k]["mean"] for k in ("pr_auc", "roc_auc", "brier", "log_loss")},
        "calibration": calibration_with_ci(y, p, idx, cfg["calibration"]["reliability_bins"]),
        "reliability": reliability_table(y, p, cfg["calibration"]["reliability_bins"]),
        "thresholds": thresholds,
        "operating_points": operating_points(y, p, thresholds, idx),
        "oof_operating_points": frozen.get("oof_operating_points"),
        "risk_bands": risk_band_table(y, p, meta["risk_bands"]),
    }
    groups = subgroup_labels(decoded, cfg)
    result["subgroups"] = subgroup_audit(y, p, groups, thresholds["screening"], ev["subgroup_boot"], seed)
    result["subgroup_note"] = ("PR-AUC depends on subgroup prevalence and is not comparable across groups; "
                               "compare ROC-AUC, calibration-in-the-large and sensitivity at the screening threshold.")

    Xs, _, ys, _ = train_test_split(X, y, train_size=min(ev["permutation_rows"], len(y) - 1), stratify=y,
                                    random_state=seed) if ev["permutation_rows"] < len(y) else (X, None, y, None)
    result["permutation_importance"] = permutation_importance_grouped(
        model, Xs.reset_index(drop=True), np.asarray(ys), importance_groups(meta["features"]),
        ev["permutation_repeats"], seed)
    Xshap = X.sample(n=min(ev["shap_rows"], len(X)), random_state=seed)
    try:
        result["shap"] = tree_shap(model, Xshap)
    except NotImplementedError as exc:
        result["shap"] = {"skipped": str(exc)}

    result["library_versions"] = installed_versions()
    result["runtime_s"] = round(time.perf_counter() - t0, 1)
    result["runs"] = runs + [{"at_utc": result["created_at_utc"], "model_sha256": model_sha,
                              "allow_new_model": allow_new_model}]
    result = strict_json(result)
    _write(out_path, result)

    figs = (data_root() / cfg["paths"]["figures_dir"]).resolve()
    plot_curves(y, preds, figs / "pr_roc_test.png")
    rel = {"reliability": {"raw_oof": result["reliability"]}, "raw_oof": {"brier": result["calibration"]["brier"]}}
    plot_reliability(rel, {"raw_oof": p}, figs / "reliability_test.png", "none", title="Reliability (test set)")
    pi = result["permutation_importance"]
    plot_bars({g: pi["groups"][g]["pr_auc"]["mean"] for g in pi["ranking"]}, figs / "permutation_importance_test.png",
              "Permutation importance (test)", "Drop in PR-AUC",
              errors={g: pi["groups"][g]["pr_auc"]["sd"] for g in pi["ranking"]})
    if "mean_abs" in result["shap"]:
        plot_bars(result["shap"]["mean_abs"], figs / "shap_importance_test.png", "Mean |SHAP| (test sample)",
                  "Mean |SHAP value| (log-odds)")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="One-time evaluation of the frozen bundle on the test set.")
    ap.add_argument("--allow-new-model", action="store_true",
                    help="re-evaluate after the bundle changed (must be justified in docs/decision_log.md)")
    args = ap.parse_args()
    r = evaluate_test(allow_new_model=args.allow_new_model)
    d = r["discrimination"]["models"]
    print(json.dumps({"n_rows": r["n_rows"], "runtime_s": r["runtime_s"],
                      "pr_auc": {m: v["pr_auc"] for m, v in d.items()},
                      "operating_points": {k: {m: v[m] for m in ("sensitivity", "specificity", "ppv")}
                                           for k, v in r["operating_points"].items()}}, indent=2))


if __name__ == "__main__":
    main()
