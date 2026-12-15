"""Decision curve (net benefit) on TRAIN out-of-fold probabilities; protocol in docs/decision_log.md, 2026-12-15.

Run: python -m diabetes_risk.evaluation.decision_curve
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict

from diabetes_risk.config import data_root, load_config
from diabetes_risk.evaluation.test_evaluation import baseline_pipelines
from diabetes_risk.modeling.freeze import load_frozen
from diabetes_risk.modeling.selection import _write, load_train, make_folds, metrics_path
from diabetes_risk.modeling.tuning import oof_path

RESULT_FILE = "decision_curve_oof.json"
FIGURE_FILE = "decision_curve_oof.png"
CHAMPION = "champion"
BASELINES = ("lr_age_bmi_sex", "lr_full")
GRID = np.round(np.arange(0.01, 0.501, 0.01), 2)
FIXED_POINTS = (0.05, 0.10, 0.20)  # plus the two frozen cut-offs
LABELS = {CHAMPION: "Model (XGBoost)", "lr_full": "Logistic regression, all inputs",
          "lr_age_bmi_sex": "Logistic regression, age + BMI + sex", "test_all": "Test everyone", "test_none": "Test nobody"}


def net_benefit(y: np.ndarray, flag: np.ndarray, t: float) -> float:
    """Found cases per person minus needless tests per person, weighted by the odds of the cut-off."""
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    return float((np.sum(flag & y) - np.sum(flag & ~y) * t / (1 - t)) / len(y))


def needless_tests_avoided(nb: float, nb_all: float, t: float) -> float:
    """Fewer false positives per 100 people than testing everyone, at the same number of cases found."""
    return (nb - nb_all) * (1 - t) / t * 100


def curves(y: np.ndarray, preds: dict[str, np.ndarray], grid: np.ndarray = GRID) -> dict[str, list[float]]:
    """Net benefit of every model, of testing everyone and of testing nobody, at each cut-off."""
    out = {m: [round(net_benefit(y, p >= t, t), 5) for t in grid] for m, p in preds.items()}
    out["test_all"] = [round(net_benefit(y, np.ones(len(y)), t), 5) for t in grid]
    out["test_none"] = [0.0] * len(grid)
    return out


def paired_bootstrap(y: np.ndarray, flag_a: np.ndarray, flag_b: np.ndarray, t: float, n_boot: int, seed: int) -> list[float]:
    """95% interval of NB(a) - NB(b), resampling people (as counts of the 8 outcome patterns)."""
    cell = np.asarray(y).astype(int) * 4 + np.asarray(flag_a).astype(int) * 2 + np.asarray(flag_b).astype(int)
    n, w = len(cell), t / (1 - t)
    draws = np.random.default_rng(seed).multinomial(n, np.bincount(cell, minlength=8) / n, size=n_boot)
    value = np.array([((c >> 1 & 1) - (c & 1)) * (1.0 if c & 4 else -w) for c in range(8)])
    return [round(float(v), 5) for v in np.percentile(draws @ value / n, [2.5, 97.5])]


def oof_predictions(cfg: dict) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
    """Champion OOF from Day 4a and cross-validated baselines on the same folds."""
    frozen = load_frozen(cfg)
    X, y = load_train(cfg)
    folds, fingerprint = make_folds(y, cfg)
    if fingerprint != frozen["folds"]["fold_fingerprint"]:
        raise ValueError("folds differ from the ones the champion was cross-validated on")
    oof = pd.read_parquet(oof_path(cfg), columns=["target", f"{frozen['champion']['name']}|tuned"])
    if not np.array_equal(oof["target"].to_numpy(), y.to_numpy()):
        raise ValueError("saved out-of-fold rows are not aligned with train")
    preds = {CHAMPION: oof.iloc[:, 1].to_numpy()}
    pipes = baseline_pipelines(cfg)
    for name in BASELINES:
        preds[name] = cross_val_predict(pipes[name], X, y, cv=folds, method="predict_proba", n_jobs=1)[:, 1]
    return y.to_numpy().astype(int), preds, fingerprint


def summarise(y: np.ndarray, preds: dict[str, np.ndarray], points: dict[str, float], n_boot: int, seed: int) -> list[dict]:
    """Champion against each alternative at the pre-registered cut-offs."""
    rows = []
    for name, t in points.items():
        flags = {m: p >= t for m, p in preds.items()} | {"test_all": np.ones(len(y)), "test_none": np.zeros(len(y))}
        nb = {m: net_benefit(y, f, t) for m, f in flags.items()}
        rows.append({
            "cutoff": name, "probability": t, "needless_tests_per_found_case": round((1 - t) / t, 1),
            "flagged_rate": round(float(flags[CHAMPION].mean()), 4),
            "net_benefit": {m: round(v, 5) for m, v in nb.items()},
            "needless_tests_avoided_per_100_vs_test_all": round(needless_tests_avoided(nb[CHAMPION], nb["test_all"], t), 1),
            "champion_minus": {m: {"diff": round(nb[CHAMPION] - nb[m], 5),
                                   "ci95": paired_bootstrap(y, flags[CHAMPION], flags[m], t, n_boot, seed)}
                               for m in nb if m != CHAMPION},
        })
    return rows


def plot(result: dict, path: Path) -> None:
    """Net benefit against the cut-off, with the two frozen cut-offs marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {CHAMPION: ("#2f55d4", 2.2), "lr_full": ("#00a888", 1.6), "lr_age_bmi_sex": ("#e8623f", 1.6),
             "test_all": ("#666666", 1.4), "test_none": ("#191919", 1.0)}
    grid = np.array(result["grid"]) * 100
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, (color, lw) in style.items():
        ax.plot(grid, result["curves"][m], color=color, lw=lw, label=LABELS[m])
    top = max(result["curves"][CHAMPION])
    ax.set(xlim=(1, 50), ylim=(-0.012, top * 1.08), xlabel="Cut-off: offer a test at or above this probability (%)",
           ylabel="Net benefit (found cases per person)", title="Decision curve, training data (out-of-fold)")
    for row in result["at_cutoffs"]:
        if row["cutoff"] in ("screening", "high_specificity"):
            x = row["probability"] * 100
            ax.axvline(x, color="#666666", ls="--", lw=1)
            ax.text(x + 0.5, top * 1.02, f"{row['cutoff'].replace('_', ' ')} {x:.1f}%", fontsize=8.5, color="#444444")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    y, preds, fingerprint = oof_predictions(cfg)
    points = {f"{t:.0%}": t for t in FIXED_POINTS} | load_frozen(cfg)["thresholds"]
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train (out-of-fold)", "test_set_used": False, "fold_fingerprint": fingerprint,
        "n_rows": int(len(y)), "prevalence": round(float(y.mean()), 4), "n_boot": cfg["evaluation"]["n_boot"],
        "pr_auc_pooled_oof": {m: round(float(average_precision_score(y, p)), 4) for m, p in preds.items()},
        "at_cutoffs": summarise(y, preds, dict(sorted(points.items(), key=lambda kv: kv[1])), cfg["evaluation"]["n_boot"], cfg["seed"]),
        "grid": [float(t) for t in GRID], "curves": curves(y, preds),
    }
    _write(metrics_path(RESULT_FILE, cfg), result)
    plot(result, (data_root() / cfg["paths"]["figures_dir"]).resolve() / FIGURE_FILE)
    return result


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ("n_rows", "prevalence", "pr_auc_pooled_oof", "at_cutoffs")}, indent=2))
