"""Logistic Regression sanity check on TRAIN (5-fold CV): too-good AUC means suspect leakage."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from diabetes_risk.config import data_root, load_config
from diabetes_risk.modeling.pipelines import make_model_pipeline

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "log_loss": "neg_log_loss", "brier": "neg_brier_score"}


def _summary(values: np.ndarray, negate: bool) -> dict:
    v = -values if negate else values
    return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
            "folds": [round(float(x), 4) for x in v]}


def univariate_auc(features: pd.DataFrame, y: pd.Series) -> dict:
    """Direction-free AUC of each feature (non-missing rows) and of its missingness indicator."""
    out = {}
    for c in features.columns:
        x = features[c]
        ok = x.notna()
        auc_val = roc_auc_score(y[ok], x[ok]) if ok.sum() and y[ok].nunique() == 2 and x[ok].nunique() > 1 else 0.5
        miss = x.isna().astype("int8")
        auc_miss = roc_auc_score(y, miss) if miss.nunique() > 1 else 0.5
        out[c] = {"auc": round(max(auc_val, 1 - auc_val), 4), "auc_missingness": round(max(auc_miss, 1 - auc_miss), 4)}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["auc"]))


def run_lr_sanity_check(n_splits: int = 5, sample_size: int | None = None) -> dict:
    """Cross-validate a plain LR on train only; write lr_sanity_train_cv.json and return it."""
    cfg = load_config()
    root = data_root()
    use = cfg["features"]["use"]
    train = pd.read_parquet(root / cfg["paths"]["train_parquet"], columns=use + ["target"])
    if sample_size and sample_size < len(train):
        train = train.sample(n=sample_size, random_state=cfg["seed"])  # random rows, keeps prevalence on average
    X, y = train[use], train["target"].astype("int8")
    del train

    model = LogisticRegression(C=1.0, max_iter=2000)  # natural class ratio (D5), default L2
    pipe = make_model_pipeline(model, "linear", cfg)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=1)

    cv_metrics = {k: _summary(res[f"test_{k}"], k in ("log_loss", "brier")) for k in SCORING}
    train_metrics = {k: _summary(res[f"train_{k}"], k in ("log_loss", "brier")) for k in SCORING}

    # full-train fit only for coefficient signs (clinical sanity), not for evaluation
    pipe.fit(X, y)
    coef = pd.Series(pipe.named_steps["model"].coef_[0], index=pipe.named_steps["prep"].get_feature_names_out())
    top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(25)

    feats = pipe.named_steps["features"].transform(X)
    uni = univariate_auc(feats, y)

    s = cfg["lr_sanity"]
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train",
        "cv": f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={cfg['seed']})",
        "n_rows": int(len(y)),
        "sample_size": sample_size,
        "prevalence": round(float(y.mean()), 4),
        "model": "LogisticRegression(C=1.0, penalty=l2, lbfgs, no class_weight)",
        "n_model_inputs": int(len(coef)),
        "cv_metrics": cv_metrics,
        "train_metrics": train_metrics,
        "fit_time_s_mean": round(float(res["fit_time"].mean()), 1),
        "flags": {
            "auc_leak_threshold": s["auc_leak_threshold"],
            "suspect_leakage": bool(cv_metrics["roc_auc"]["mean"] > s["auc_leak_threshold"]),
            "univariate_auc_flag": s["univariate_auc_flag"],
            "univariate_suspects": [c for c, v in uni.items()
                                    if max(v["auc"], v["auc_missingness"]) > s["univariate_auc_flag"]],
            "train_minus_cv_roc_auc": round(train_metrics["roc_auc"]["mean"] - cv_metrics["roc_auc"]["mean"], 4),
        },
        "top_coefficients": {k: round(float(v), 4) for k, v in top.items()},
        "univariate_auc": uni,
    }
    path = (root / cfg["paths"]["lr_sanity"]).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
