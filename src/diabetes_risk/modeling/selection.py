"""Day 3 model selection on TRAIN only: shared CV folds, model zoo rounds, ablations, learning curves."""
from __future__ import annotations

import gc
import hashlib
import json
import platform
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve, train_test_split

from diabetes_risk.config import data_root, load_config
from diabetes_risk.modeling.zoo import MODEL_NAMES, make_experiment_pipeline

SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc",
           "log_loss": "neg_log_loss", "brier": "neg_brier_score"}
LOSSES = ("log_loss", "brier")  # sklearn returns these negated; stored positive (lower = better)
PACKAGES = ("scikit-learn", "lightgbm", "xgboost", "imbalanced-learn", "optuna", "pandas", "numpy", "scipy")


# --- data and folds ---------------------------------------------------------

def load_train(cfg: dict | None = None, sample_size: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Raw `features.use` columns + target from TRAIN; optional stratified subsample. Never reads test."""
    cfg = cfg or load_config()
    use = cfg["features"]["use"]
    df = pd.read_parquet(data_root() / cfg["paths"]["train_parquet"], columns=use + ["target"])
    if sample_size and sample_size < len(df):
        df, _ = train_test_split(df, train_size=sample_size, stratify=df["target"], random_state=cfg["seed"])
    df = df.reset_index(drop=True)
    return df[use], df["target"].astype("int8")


def make_folds(
    y: pd.Series, cfg: dict | None = None, n_splits: int | None = None
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Materialised StratifiedKFold indices (identical for every model) + a fingerprint to prove it."""
    cfg = cfg or load_config()
    k = n_splits or cfg["model_selection"]["n_splits"]
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=cfg["seed"])
    folds = list(cv.split(np.zeros(len(y)), y))
    h = hashlib.sha256()
    for _, te in folds:
        h.update(np.asarray(te, dtype=np.int64).tobytes())
    return folds, h.hexdigest()[:16]


# --- evaluation -------------------------------------------------------------

def _summary(values: np.ndarray) -> dict:
    return {"mean": round(float(np.mean(values)), 4), "sd": round(float(np.std(values, ddof=1)), 4),
            "folds": [round(float(v), 4) for v in values]}


def cv_evaluate(pipe, X: pd.DataFrame, y: pd.Series, folds: list, n_jobs: int = 1) -> dict:
    """CV and train metrics per fold (mean, SD, fold values) for one pipeline; n_jobs = folds in parallel."""
    res = cross_validate(pipe, X, y, cv=folds, scoring=SCORING, return_train_score=True,
                         n_jobs=n_jobs, error_score="raise")
    out = {"cv": {}, "train": {}}
    for k in SCORING:
        sign = -1.0 if k in LOSSES else 1.0
        out["cv"][k] = _summary(sign * res[f"test_{k}"])
        out["train"][k] = _summary(sign * res[f"train_{k}"])
    out["train_minus_cv"] = {k: round(out["train"][k]["mean"] - out["cv"][k]["mean"], 4) for k in SCORING}
    out["fit_time_s"] = round(float(res["fit_time"].mean()), 1)
    return out


def paired_difference(a: Sequence[float], b: Sequence[float], n_splits: int) -> dict:
    """Fold-wise a - b with the Nadeau-Bengio corrected t-test (folds share training rows)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    out = {"mean": round(float(d.mean()), 4), "sd": round(float(np.sqrt(var)), 4),
           "n_folds_a_better": int((d > 0).sum())}
    if var > 0:
        se = np.sqrt((1 / k + 1 / (n_splits - 1)) * var)  # test/train ratio = 1/(k-1) for k-fold
        t = d.mean() / se
        out["corrected_t"] = round(float(t), 3)
        out["p_two_sided"] = round(float(2 * stats.t.sf(abs(t), df=k - 1)), 4)
    return out


def compare_to(results: dict, reference: str, metric: str = "pr_auc", n_splits: int = 5) -> dict:
    """Paired CV difference of every variant vs the reference variant (positive = better than reference)."""
    ref = results[reference]["cv"][metric]["folds"]
    out = {}
    for name, r in results.items():
        if name == reference:
            continue
        a = r["cv"][metric]["folds"]
        # losses: lower is better, so flip the order to keep "positive = better"
        out[name] = paired_difference(ref, a, n_splits) if metric in LOSSES else paired_difference(a, ref, n_splits)
    return out


def rank_by(results: dict, metric: str = "pr_auc", exclude: Sequence[str] = ("dummy",)) -> list[str]:
    """Variant names sorted best-first by mean CV metric."""
    names = [n for n in results if n not in exclude]
    reverse = metric not in LOSSES
    return sorted(names, key=lambda n: results[n]["cv"][metric]["mean"], reverse=reverse)


# --- bookkeeping ------------------------------------------------------------

def metrics_path(filename: str, cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return (data_root() / cfg["paths"]["metrics_dir"] / filename).resolve()


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _header(cfg: dict, X: pd.DataFrame, y: pd.Series, fingerprint: str, sample_size: int | None) -> dict:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train",
        "cv": f"StratifiedKFold(n_splits={cfg['model_selection']['n_splits']}, shuffle=True, "
              f"random_state={cfg['seed']})",
        "fold_fingerprint": fingerprint,
        "n_rows": int(len(y)),
        "sample_size": sample_size,
        "prevalence": round(float(y.mean()), 4),
        "n_raw_inputs": int(X.shape[1]),
        "n_jobs": cfg["model_selection"]["n_jobs"],
        "cv_n_jobs": cfg["model_selection"].get("cv_n_jobs", 1),
        "library_versions": _versions(),
    }


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: a Colab disconnect never leaves half a file


def run_variants(
    variants: dict[str, dict],
    filename: str,
    sample_size: int | None = None,
    cfg: dict | None = None,
    extra: dict | None = None,
    resume: bool = True,
) -> dict:
    """Cross-validate each variant (kwargs of make_experiment_pipeline) on the shared folds; checkpoint to JSON."""
    cfg = cfg or load_config()
    X, y = load_train(cfg, sample_size)
    folds, fp = make_folds(y, cfg)
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    path = metrics_path(filename, cfg)

    done: dict = {}
    if resume and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("fold_fingerprint") == fp:  # same data and folds -> reuse finished variants
            done = {k: v for k, v in old.get("results", {}).items()
                    if old.get("variants", {}).get(k) == variants.get(k)}

    payload = _header(cfg, X, y, fp, sample_size) | (extra or {}) | {"variants": variants, "results": done}
    for name, kw in variants.items():
        if name in done:
            print(f"[skip] {name} (already in {path.name})")
            continue
        t0 = time.perf_counter()
        pipe = make_experiment_pipeline(cfg=cfg, pos_weight=pos_weight, **kw)
        res = cv_evaluate(pipe, X, y, folds, cfg["model_selection"].get("cv_n_jobs", 1))
        res["wall_time_s"] = round(time.perf_counter() - t0, 1)
        payload["results"][name] = res
        _write(path, payload)
        print(f"[done] {name}: CV PR-AUC {res['cv']['pr_auc']['mean']:.4f} ± {res['cv']['pr_auc']['sd']:.4f} "
              f"({res['wall_time_s']} s)")
        del pipe
        gc.collect()

    payload["results"] = {k: payload["results"][k] for k in variants}  # config order
    return payload


def _finish(payload: dict, filename: str, reference: str, cfg: dict) -> dict:
    """Add ranking and paired comparisons, then write the final JSON."""
    k = cfg["model_selection"]["n_splits"]
    res = payload["results"]
    payload["ranking_pr_auc"] = rank_by(res, "pr_auc")
    payload["reference"] = reference
    payload["paired_vs_reference"] = {m: compare_to(res, reference, m, k) for m in ("pr_auc", "roc_auc", "brier")}
    _write(metrics_path(filename, cfg), payload)
    return payload


# --- Day 3 experiments ------------------------------------------------------

def run_zoo_round(round_no: int, models: Sequence[str] | None = None, cfg: dict | None = None) -> dict:
    """Round 1: every model on the stratified subsample. Round 2: the given models on full train."""
    cfg = cfg or load_config()
    if round_no == 1:
        models, sample = list(models or MODEL_NAMES), cfg["model_selection"]["round1_sample"]
    elif round_no == 2:
        if not models:
            raise ValueError("round 2 needs the promoted models (see select_top_k)")
        models, sample = list(models), None
        if "dummy" not in models:
            models = ["dummy"] + models  # floor on the same rows
    else:
        raise ValueError("round_no must be 1 or 2")
    filename = f"model_zoo_round{round_no}.json"
    variants = {m: {"name": m} for m in models}
    payload = run_variants(variants, filename, sample, cfg, extra={"experiment": f"model_zoo_round{round_no}"})
    best = rank_by(payload["results"], "pr_auc")[0]
    return _finish(payload, filename, best, cfg)


def select_top_k(round1: dict, k: int | None = None, cfg: dict | None = None) -> list[str]:
    """Top-k models by mean CV PR-AUC (dummy excluded)."""
    cfg = cfg or load_config()
    return round1["ranking_pr_auc"][: k or cfg["model_selection"]["top_k"]]


def run_feature_ablation(models: Sequence[str] = ("lr", "lgbm"), sample_size: int | None = None,
                         cfg: dict | None = None) -> dict:
    """2x2 ablation per model: engineered features on/off x group B (comorbidities) on/off."""
    cfg = cfg or load_config()
    group_b = list(cfg["groups"]["B"])
    variants = {}
    for m in models:
        variants[f"{m}|base"] = {"name": m}
        variants[f"{m}|no_engineered"] = {"name": m, "engineered": False}
        variants[f"{m}|no_groupB"] = {"name": m, "exclude": group_b}
        variants[f"{m}|no_engineered_no_groupB"] = {"name": m, "engineered": False, "exclude": group_b}
    filename = "ablation_features.json"
    payload = run_variants(variants, filename, sample_size, cfg, extra={"experiment": "feature_ablation"})
    k = cfg["model_selection"]["n_splits"]
    payload["paired_vs_base"] = {
        m: {metric: compare_to({n: r for n, r in payload["results"].items() if n.startswith(f"{m}|")},
                               f"{m}|base", metric, k) for metric in ("pr_auc", "roc_auc", "brier")}
        for m in models
    }
    _write(metrics_path(filename, cfg), payload)
    return payload


def run_imbalance_ablation(models: Sequence[str] = ("lr", "lgbm"), sample_size: int | None = None,
                           cfg: dict | None = None) -> dict:
    """Natural ratio vs class_weight vs SMOTE (inside an imblearn Pipeline) per model."""
    cfg = cfg or load_config()
    variants = {f"{m}|{mode}": {"name": m, "imbalance": mode}
                for m in models for mode in ("none", "class_weight", "smote")}
    filename = "ablation_imbalance.json"
    payload = run_variants(variants, filename, sample_size, cfg, extra={
        "experiment": "imbalance_ablation",
        "note": "SMOTE 1:1 on the training fold only; tree-family pipelines add median imputation + "
                "missing indicators before SMOTE (SMOTE cannot use NaN), so their 'smote' variant also "
                "changes missing-value handling.",
    })
    k = cfg["model_selection"]["n_splits"]
    payload["paired_vs_none"] = {
        m: {metric: compare_to({n: r for n, r in payload["results"].items() if n.startswith(f"{m}|")},
                               f"{m}|none", metric, k) for metric in ("pr_auc", "roc_auc", "brier", "log_loss")}
        for m in models
    }
    _write(metrics_path(filename, cfg), payload)
    return payload


def run_learning_curve(model: str, sample_size: int | None = None, cfg: dict | None = None,
                       plot: bool = True, n_jobs: int | None = None) -> dict:
    """PR-AUC vs number of training rows on the shared folds; JSON + optional PNG.

    n_jobs = (size, fold) fits in parallel; defaults to model_selection.cv_n_jobs.
    """
    cfg = cfg or load_config()
    n_jobs = n_jobs or cfg["model_selection"].get("cv_n_jobs", 1)
    X, y = load_train(cfg, sample_size)
    folds, fp = make_folds(y, cfg)
    pipe = make_experiment_pipeline(model, cfg)
    t0 = time.perf_counter()
    sizes, tr, te, fit_t, _ = learning_curve(
        pipe, X, y, cv=folds, train_sizes=cfg["model_selection"]["learning_curve_sizes"],
        scoring="average_precision", shuffle=True, random_state=cfg["seed"], n_jobs=n_jobs, return_times=True,
    )
    payload = _header(cfg, X, y, fp, sample_size) | {
        "experiment": "learning_curve",
        "model": model,
        "metric": "pr_auc",
        "points": [
            {"n_train": int(n), "train": _summary(tr[i]), "cv": _summary(te[i]),
             "gap": round(float(tr[i].mean() - te[i].mean()), 4), "fit_time_s": round(float(fit_t[i].mean()), 1)}
            for i, n in enumerate(sizes)
        ],
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    _write(metrics_path(f"learning_curve_{model}.json", cfg), payload)
    if plot:
        fig_path = (data_root() / cfg["paths"]["figures_dir"] / f"learning_curve_{model}.png").resolve()
        plot_learning_curve(payload, fig_path)
    return payload


def plot_learning_curve(payload: dict, path: Path) -> None:
    """Train vs CV PR-AUC (mean ± SD over folds) against training-set size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = payload["points"]
    n = [p["n_train"] for p in pts]
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in (("train", "Train"), ("cv", "CV")):
        m = np.array([p[key]["mean"] for p in pts])
        s = np.array([p[key]["sd"] for p in pts])
        ax.plot(n, m, marker="o", label=label)
        ax.fill_between(n, m - s, m + s, alpha=0.2)
    ax.axhline(payload["prevalence"], ls="--", c="grey", lw=1, label="Prevalence (no-skill PR-AUC)")
    ax.set_xscale("log")
    ax.set_xlabel("Training rows")
    ax.set_ylabel("PR-AUC (average precision)")
    ax.set_title(f"Learning curve: {payload['model']}")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_table(payload: dict) -> pd.DataFrame:
    """One row per variant: CV mean ± SD, train-CV gap and fit time (for display only)."""
    rows = []
    for name, r in payload["results"].items():
        row = {"variant": name}
        for k in SCORING:
            row[k] = f"{r['cv'][k]['mean']:.4f} ± {r['cv'][k]['sd']:.4f}"
        row["pr_auc_train_minus_cv"] = r["train_minus_cv"]["pr_auc"]
        row["fit_time_s"] = r["fit_time_s"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")
