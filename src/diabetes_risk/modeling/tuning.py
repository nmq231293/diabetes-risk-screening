"""Day 4a tuning and champion selection on TRAIN only: Optuna search, 5-fold re-evaluation, one-SE rule."""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from diabetes_risk.config import data_root, load_config
from diabetes_risk.modeling.selection import (
    _header, _summary, _write, compare_to, load_train, make_folds, metrics_path, paired_difference, rank_by,
    run_variants,
)
from diabetes_risk.modeling.zoo import make_estimator, make_experiment_pipeline

METRICS = ("pr_auc", "roc_auc", "log_loss", "brier")

# Day 3 configs expressed in each search space (enqueued as trial 0). HGB/RF are approximations:
# Day 3 HGB used early stopping, RF used max_features="sqrt" and 200 trees.
DEFAULTS = {
    "lgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
             "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.001},
    "xgb": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5.0,
            "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.001},
    "hgb": {"max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50,
            "l2_regularization": 1.0, "max_features": 1.0},
    "rf": {"min_samples_leaf": 20, "max_features": 0.15, "max_samples": 0.5},
}
FIXED = {  # not searched; applied to every trial and to the frozen config
    "hgb": {"early_stopping": False},  # tree count is tuned directly: no hidden holdout, same model at refit
    "rf": {"n_estimators": 300},       # more trees only lowers variance; not worth search budget
}


def suggest_params(trial, name: str) -> dict:
    """Search space per model (log scale for scale-type parameters)."""
    if name == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    if name == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 200.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        }
    if name == "hgb":
        return {
            "max_iter": trial.suggest_int("max_iter", 200, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 256, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 1000, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 30.0, log=True),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if name == "rf":
        return {
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
            "max_features": trial.suggest_float("max_features", 0.05, 0.8),
            "max_samples": trial.suggest_float("max_samples", 0.2, 1.0),
        }
    raise ValueError(f"no search space for {name!r}")


def full_params(name: str, tuned: dict) -> dict:
    """Searched values + fixed values = the estimator overrides used everywhere downstream."""
    return {**FIXED.get(name, {}), **tuned}


# --- fold evaluation (shared by the search and the 5-fold re-evaluation) ----

def total_leaves(model) -> int | None:
    """Total number of leaves over all trees: the complexity measure for the one-SE rule."""
    kind = type(model).__name__
    try:
        if kind == "LGBMClassifier":
            return int(sum(t["num_leaves"] for t in model.booster_.dump_model()["tree_info"]))
        if kind.endswith("XGBClassifier"):
            return int(sum(d.count("leaf=") for d in model.get_booster().get_dump()))
        if kind == "HistGradientBoostingClassifier":
            return int(sum(p.get_n_leaf_nodes() for it in model._predictors for p in it))  # private, stable since 0.21
        if hasattr(model, "estimators_"):
            return int(sum(e.get_n_leaves() for e in model.estimators_))
        if hasattr(model, "get_n_leaves"):
            return int(model.get_n_leaves())
    except Exception:  # complexity is informative only; never break a CV run
        return None
    return None


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def _fit_fold(pipe, X: pd.DataFrame, y: pd.Series, tr: np.ndarray, te: np.ndarray, train_metrics: bool) -> dict:
    t0 = time.perf_counter()
    est = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
    fit_s = time.perf_counter() - t0
    p_te = est.predict_proba(X.iloc[te])[:, 1]
    out = {"proba": p_te, "val": _metrics(y.iloc[te].to_numpy(), p_te), "fit_time_s": fit_s,
           "n_leaves": total_leaves(est[-1])}
    if train_metrics:
        out["train"] = _metrics(y.iloc[tr].to_numpy(), est.predict_proba(X.iloc[tr])[:, 1])
    return out


def cv_oof(pipe, X: pd.DataFrame, y: pd.Series, folds: list, n_jobs: int = 1,
           train_metrics: bool = True) -> tuple[dict, np.ndarray]:
    """Fold metrics in the Day 3 format (+ n_leaves) and the out-of-fold probabilities."""
    outs = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(pipe, X, y, tr, te, train_metrics) for tr, te in folds)
    oof = np.full(len(y), np.nan)
    for (_, te), o in zip(folds, outs):
        oof[te] = o["proba"]
    res = {"cv": {k: _summary(np.array([o["val"][k] for o in outs])) for k in METRICS}}
    if train_metrics:
        res["train"] = {k: _summary(np.array([o["train"][k] for o in outs])) for k in METRICS}
        res["train_minus_cv"] = {k: round(res["train"][k]["mean"] - res["cv"][k]["mean"], 4) for k in METRICS}
    leaves = [o["n_leaves"] for o in outs]
    res["n_leaves"] = {"mean": float(np.mean(leaves)), "folds": leaves} if None not in leaves else None
    res["fit_time_s"] = round(float(np.mean([o["fit_time_s"] for o in outs])), 1)
    return res, oof


# --- step 0: candidates -----------------------------------------------------

def tuning_candidates(round2: dict, cfg: dict | None = None) -> dict:
    """Base models (Day 3 decision) + optional models that are within noise of the round-2 best."""
    cfg = cfg or load_config()
    t = cfg["tuning"]
    if round2.get("fold_fingerprint") != t["expected_fold_fingerprint"]:
        raise ValueError("model_zoo_round2.json was not produced on the Day 3 full-train folds")
    res, k = round2["results"], cfg["model_selection"]["n_splits"]
    best = rank_by(res, "pr_auc")[0]
    missing = [m for m in list(t["base_models"]) + list(t["optional_models"]) if m not in res]
    if missing:
        raise ValueError(f"{missing} not in model_zoo_round2.json: run the 'Round 2 completion' cell first")
    checks = {}
    for m in list(t["base_models"]) + list(t["optional_models"]):
        d = paired_difference(res[m]["cv"]["pr_auc"]["folds"], res[best]["cv"]["pr_auc"]["folds"], k)
        gap = round(res[best]["cv"]["pr_auc"]["mean"] - res[m]["cv"]["pr_auc"]["mean"], 4)
        p = d.get("p_two_sided", 1.0)
        checks[m] = {"cv_pr_auc": res[m]["cv"]["pr_auc"]["mean"], "gap_to_best": gap, "paired_vs_best": d,
                     "within_noise": bool(m == best or gap <= t["noise_margin"] or p >= t["noise_alpha"])}
    chosen = list(t["base_models"]) + [m for m in t["optional_models"] if checks[m]["within_noise"]]
    return {"round2_best": best, "rule": f"gap <= {t['noise_margin']} or corrected p >= {t['noise_alpha']}",
            "checks": checks, "candidates": chosen}


# --- step 1: Optuna search --------------------------------------------------

def _data_fingerprint(X: pd.DataFrame, y: pd.Series, folds: list) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(X.assign(_y=y.to_numpy()), index=False).to_numpy().tobytes())
    for _, te in folds:
        h.update(np.asarray(te, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def _sync(src: Path, dst: Path) -> None:
    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def run_study(name: str, cfg: dict | None = None, work_dir: str | Path | None = None,
              data: tuple | None = None) -> dict:
    """Optuna TPE search for one model on the stratified subsample (3-fold); resumable; JSON summary.

    work_dir: fast local folder for the SQLite file (e.g. /content/optuna on Colab); it is copied to
    paths.optuna_dir (Drive) after every trial, and restored from there on resume.
    """
    import optuna

    cfg = cfg or load_config()
    t = cfg["tuning"]
    X, y = data or load_train(cfg, t["sample_size"])
    folds, _ = make_folds(y, cfg, n_splits=t["n_splits"])
    fp = _data_fingerprint(X, y, folds)

    persist = (data_root() / cfg["paths"]["optuna_dir"] / f"{name}.db").resolve()
    local = Path(work_dir) / f"{name}.db" if work_dir else persist
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists() and persist.exists():
        _sync(persist, local)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)  # multivariate TPE
        sampler = optuna.samplers.TPESampler(seed=cfg["seed"], n_startup_trials=t["n_startup_trials"],
                                             multivariate=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=f"day4a_{name}_{fp}", storage=f"sqlite:///{local}",
                                direction="maximize", sampler=sampler, load_if_exists=True)
    complete = [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]
    if not study.trials:
        study.enqueue_trial(DEFAULTS[name], user_attrs={"source": "day3_default"})

    def objective(trial) -> float:
        params = full_params(name, suggest_params(trial, name))
        pipe = make_experiment_pipeline(name, cfg, engineered=t["engineered"], params=params,
                                        n_jobs=t["threads_per_model"])
        res, _ = cv_oof(pipe, X, y, folds, n_jobs=t["fold_n_jobs"], train_metrics=False)
        trial.set_user_attr("pr_auc_folds", res["cv"]["pr_auc"]["folds"])
        trial.set_user_attr("brier", res["cv"]["brier"]["mean"])
        trial.set_user_attr("n_leaves", res["n_leaves"]["mean"] if res["n_leaves"] else None)
        trial.set_user_attr("fit_time_s", res["fit_time_s"])
        gc.collect()
        return float(np.mean(res["cv"]["pr_auc"]["folds"]))  # unrounded mean for the sampler

    def log(study_, trial) -> None:
        _sync(local, persist)
        print(f"[{name}] trial {trial.number:>2}: PR-AUC {trial.value:.4f} | best {study_.best_value:.4f} "
              f"(#{study_.best_trial.number}) | {trial.duration.total_seconds():.0f} s")

    remaining = t["n_trials"] - len(complete)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[log], gc_after_trial=True)
    else:
        print(f"[{name}] {len(complete)} trials already complete")
    _sync(local, persist)

    summary = study_summary(study, name, cfg, fp, len(y))
    _write(metrics_path(f"tuning_{name}.json", cfg), summary)
    return summary


def study_summary(study, name: str, cfg: dict, fingerprint: str, n_rows: int) -> dict:
    """Best config + every completed trial (for the report's tuning appendix)."""
    import optuna

    done = [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    default = next((tr for tr in done if tr.user_attrs.get("source") == "day3_default"), None)
    ranked = sorted(done, key=lambda tr: tr.value, reverse=True)
    return {
        "experiment": "optuna_search", "model": name, "split": "train",
        "sample_size": n_rows, "n_splits": cfg["tuning"]["n_splits"], "data_fingerprint": fingerprint,
        "sampler": f"TPESampler(seed={cfg['seed']}, n_startup_trials={cfg['tuning']['n_startup_trials']}, "
                   f"multivariate=True)",
        "objective": "mean PR-AUC over folds (higher is better)",
        "n_trials_complete": len(done),
        "search_space": {k: {"low": d.low, "high": d.high, "log": bool(getattr(d, "log", False))}
                         for k, d in best.distributions.items()},
        "fixed_params": FIXED.get(name, {}),
        "best": {"trial": best.number, "value": round(best.value, 4), "params": best.params,
                 "full_params": full_params(name, best.params), **best.user_attrs},
        "default_trial": None if default is None else {"trial": default.number, "value": round(default.value, 4)},
        "top5_values": [round(tr.value, 4) for tr in ranked[:5]],
        "trials": [{"number": tr.number, "value": round(tr.value, 4), "params": tr.params,
                    "duration_s": round(tr.duration.total_seconds(), 1), **tr.user_attrs} for tr in done],
    }


# --- step 2: 5-fold full-train re-evaluation + one-SE rule ------------------

def oof_path(cfg: dict) -> Path:
    return (data_root() / cfg["paths"]["oof_dir"] / "oof_train_5fold.parquet").resolve()


def evaluate_tuned(best_params: dict[str, dict], cfg: dict | None = None, include_defaults: bool = True,
                   resume: bool = True) -> dict:
    """Tuned (and default) configs on the Day 3 5-fold full-train folds; OOF saved; one-SE champion."""
    cfg = cfg or load_config()
    t, k = cfg["tuning"], cfg["model_selection"]["n_splits"]
    X, y = load_train(cfg)
    folds, fp = make_folds(y, cfg)
    if fp != t["expected_fold_fingerprint"]:
        raise ValueError(f"fold fingerprint {fp} != Day 3 {t['expected_fold_fingerprint']}")

    variants = {f"{m}|tuned": {"name": m, "params": p} for m, p in best_params.items()}
    if include_defaults:
        variants |= {f"{m}|default": {"name": m} for m in best_params}
    path, opath = metrics_path("tuned_cv5_full.json", cfg), oof_path(cfg)

    done, oof = {}, pd.DataFrame({"target": y.to_numpy()})
    if resume and path.exists() and opath.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        prev = pd.read_parquet(opath)
        if old.get("fold_fingerprint") == fp and len(prev) == len(y):
            done = {v: r for v, r in old["results"].items()
                    if old["variants"].get(v) == variants.get(v) and v in prev.columns}
            oof = prev[["target"] + list(done)]

    payload = _header(cfg, X, y, fp, None) | {"experiment": "tuned_cv5_full", "engineered": t["engineered"],
                                               "variants": variants, "results": done}
    for v, kw in variants.items():
        if v in done:
            print(f"[skip] {v}")
            continue
        pipe = make_experiment_pipeline(kw["name"], cfg, engineered=t["engineered"], params=kw.get("params"))
        t0 = time.perf_counter()
        res, p = cv_oof(pipe, X, y, folds, n_jobs=cfg["model_selection"].get("cv_n_jobs", 1))
        res["wall_time_s"] = round(time.perf_counter() - t0, 1)
        payload["results"][v], oof[v] = res, p
        opath.parent.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(opath, index=False)
        _write(path, payload)
        print(f"[done] {v}: CV PR-AUC {res['cv']['pr_auc']['mean']:.4f} ± {res['cv']['pr_auc']['sd']:.4f} "
              f"| leaves {res['n_leaves']['mean'] if res['n_leaves'] else 'n/a'} ({res['wall_time_s']} s)")
        gc.collect()

    payload["results"] = {v: payload["results"][v] for v in variants}
    tuned = {v: r for v, r in payload["results"].items() if v.endswith("|tuned")}
    payload["one_se"] = one_se_select(tuned, k, t["one_se"])
    best = payload["one_se"]["best"]
    payload["paired_vs_best_tuned"] = {m: compare_to(payload["results"], best, m, k)
                                       for m in ("pr_auc", "roc_auc", "brier")}
    if include_defaults:
        payload["tuning_gain"] = {m: paired_difference(payload["results"][f"{m}|tuned"]["cv"]["pr_auc"]["folds"],
                                                       payload["results"][f"{m}|default"]["cv"]["pr_auc"]["folds"], k)
                                  for m in best_params}
    payload["champion"] = {"name": payload["one_se"]["champion"].split("|")[0],
                           "params": variants[payload["one_se"]["champion"]]["params"]}
    _write(path, payload)
    return payload


def one_se_select(results: dict, n_splits: int, mode: str = "corrected") -> dict:
    """Simplest config (fewest total leaves) whose mean CV PR-AUC is within one SE of the best."""
    means = {v: r["cv"]["pr_auc"]["mean"] for v, r in results.items()}
    best = max(means, key=means.get)
    sd = results[best]["cv"]["pr_auc"]["sd"]
    se_naive = sd / np.sqrt(n_splits)
    se_corr = sd * np.sqrt(1 / n_splits + 1 / (n_splits - 1))  # Nadeau-Bengio: folds share training rows
    se = se_corr if mode == "corrected" else se_naive
    cutoff = means[best] - se
    eligible = [v for v in results if means[v] >= cutoff]

    def leaves(v: str) -> float:
        nl = results[v].get("n_leaves")
        return nl["mean"] if nl else float("inf")

    champion = min(eligible, key=lambda v: (leaves(v), -means[v]))
    return {"best": best, "best_mean": means[best], "se_mode": mode, "se": round(float(se), 5),
            "se_naive": round(float(se_naive), 5), "se_corrected": round(float(se_corr), 5),
            "cutoff": round(float(cutoff), 5), "eligible": eligible,
            "complexity": {v: leaves(v) for v in results}, "champion": champion,
            "rule": "max mean CV PR-AUC -> eligible if mean >= best - SE(best) -> fewest total leaves"}


# --- step 3: group B ablation on the tuned champion -------------------------

def run_group_b_tuned(name: str, params: dict, cfg: dict | None = None) -> dict:
    """With vs without group B (comorbidities) for the tuned champion, Day 3 folds."""
    cfg = cfg or load_config()
    eng = cfg["tuning"]["engineered"]
    group_b = list(cfg["groups"]["B"])
    variants = {f"{name}|base": {"name": name, "engineered": eng, "params": params},
                f"{name}|no_groupB": {"name": name, "engineered": eng, "params": params, "exclude": group_b}}
    filename = "ablation_groupB_tuned.json"
    payload = run_variants(variants, filename, cfg=cfg, extra={"experiment": "groupB_ablation_tuned"})
    k = cfg["model_selection"]["n_splits"]
    payload["paired_vs_base"] = {m: compare_to(payload["results"], f"{name}|base", m, k)
                                 for m in ("pr_auc", "roc_auc", "brier", "log_loss")}
    _write(metrics_path(filename, cfg), payload)
    return payload


def estimator_params(name: str, params: dict, cfg: dict | None = None) -> dict:
    """Full JSON-safe estimator parameters (defaults + overrides) for the frozen config."""
    cfg = cfg or load_config()
    est = make_estimator(name, cfg["seed"], 1).set_params(**params)
    out = {}
    for k, v in est.get_params().items():
        if k == "n_jobs" or not isinstance(v, (int, float, str, bool, type(None))):
            continue
        out[k] = str(v) if isinstance(v, float) and not np.isfinite(v) else v  # e.g. XGBoost missing=nan
    return out


def boundary_hits(summary: dict, tol: float = 0.02) -> dict[str, float]:
    """Best-trial parameters within tol of a search-range edge (position 0..1, log-aware): range may be too narrow."""
    out = {}
    for k, v in summary["best"]["params"].items():
        s = summary["search_space"][k]
        lo, hi, x = (np.log(s["low"]), np.log(s["high"]), np.log(v)) if s["log"] else (s["low"], s["high"], v)
        pos = (x - lo) / (hi - lo)
        if pos < tol or pos > 1 - tol:
            out[k] = round(float(pos), 3)
    return out


def tuning_table(summaries: Sequence[dict]) -> pd.DataFrame:
    """Best vs default trial per model (display only)."""
    rows = [{"model": s["model"], "best_trial": s["best"]["trial"], "best_pr_auc_3fold": s["best"]["value"],
             "default_pr_auc_3fold": (s["default_trial"] or {}).get("value"),
             "n_trials": s["n_trials_complete"], "at_range_edge": list(boundary_hits(s))} for s in summaries]
    return pd.DataFrame(rows).set_index("model")
