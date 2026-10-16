"""Model zoo: Day 3 fixed defaults; Day 4 tuned configs are passed as `params` overrides."""
from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from diabetes_risk.config import load_config
from diabetes_risk.modeling.pipelines import make_model_pipeline

MODEL_NAMES = ("dummy", "lr", "tree", "rf", "hgb", "lgbm", "xgb")
LINEAR_MODELS = {"lr"}  # use the linear preprocessor (impute + scale + one-hot); the rest use the tree one
IMBALANCE_MODES = ("none", "class_weight", "smote")


def model_kind(name: str) -> str:
    """Preprocessor family for a zoo model."""
    return "linear" if name in LINEAR_MODELS else "tree"


def make_estimator(
    name: str, seed: int = 42, n_jobs: int = 2, class_weight: bool = False, pos_weight: float = 1.0
) -> BaseEstimator:
    """One zoo estimator; class_weight=True reweights positives (XGBoost uses pos_weight = n_neg / n_pos)."""
    cw = "balanced" if class_weight else None
    if name == "dummy":
        return DummyClassifier(strategy="prior")  # predicts the training prevalence for everyone
    if name == "lr":
        return LogisticRegression(C=1.0, max_iter=2000, class_weight=cw)
    if name == "tree":
        return DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, class_weight=cw, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, max_features="sqrt", max_samples=0.5,
            class_weight=cw, n_jobs=n_jobs, random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,  # holdout taken from the training fold
            class_weight=cw, random_state=seed,
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            class_weight=cw, n_jobs=n_jobs, random_state=seed, verbose=-1,
        )
    if name == "xgb":
        from diabetes_risk.modeling.portable import PortableXGBClassifier

        return PortableXGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
            scale_pos_weight=pos_weight if class_weight else 1.0,
            eval_metric="logloss", n_jobs=n_jobs, random_state=seed,
        )
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def make_experiment_pipeline(
    name: str,
    cfg: dict | None = None,
    imbalance: str = "none",
    engineered: bool = True,
    exclude: Sequence[str] = (),
    n_jobs: int | None = None,
    pos_weight: float = 1.0,
    params: dict | None = None,
):
    """Full pipeline (raw codes -> model) for one zoo model and one experiment setting.

    params: estimator hyperparameters that override the Day 3 defaults (tuned configs, Day 4).
    """
    cfg = cfg or load_config()
    if imbalance not in IMBALANCE_MODES:
        raise ValueError(f"imbalance must be one of {IMBALANCE_MODES}")
    if name == "dummy" and imbalance != "none":
        raise ValueError("dummy only supports imbalance='none'")
    seed = cfg["seed"]
    n_jobs = n_jobs if n_jobs is not None else cfg["model_selection"]["n_jobs"]
    est = make_estimator(name, seed, n_jobs, class_weight=imbalance == "class_weight", pos_weight=pos_weight)
    if params:
        est.set_params(**params)
    sampler = None
    if imbalance == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=seed)  # 1:1 inside each training fold
    return make_model_pipeline(est, model_kind(name), cfg, engineered, exclude, sampler=sampler)
