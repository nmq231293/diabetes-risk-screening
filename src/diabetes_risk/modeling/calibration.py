"""Probability calibration on out-of-fold predictions (TRAIN only) and the calibrated bundle wrapper."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


class IsotonicCalibrator:
    """Monotone map raw probability -> calibrated probability, stored as breakpoints (JSON-serialisable)."""

    def __init__(self, x: np.ndarray | None = None, y: np.ndarray | None = None) -> None:
        self.x_ = None if x is None else np.asarray(x, dtype=float)
        self.y_ = None if y is None else np.asarray(y, dtype=float)

    def fit(self, p: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        self.x_, self.y_ = iso.X_thresholds_.astype(float), iso.y_thresholds_.astype(float)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        """Linear interpolation between breakpoints, clipped at the ends (= IsotonicRegression.predict)."""
        return np.interp(np.asarray(p, dtype=float), self.x_, self.y_)

    def to_dict(self) -> dict:
        return {"method": "isotonic", "x": self.x_.tolist(), "y": self.y_.tolist(), "n_breakpoints": len(self.x_)}

    @classmethod
    def from_dict(cls, d: dict) -> IsotonicCalibrator:
        return cls(d["x"], d["y"])


class PlattCalibrator:
    """Logistic recalibration on logit(p); used only as a comparison."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self.lr_ = LogisticRegression(C=np.inf).fit(_logit(p)[:, None], y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.lr_.predict_proba(_logit(p)[:, None])[:, 1]


class CalibratedPipeline:
    """Fitted pipeline + frozen calibrator; the deployable model (predict_proba returns calibrated risk)."""

    def __init__(self, pipeline, calibrator: IsotonicCalibrator) -> None:
        self.pipeline = pipeline
        self.calibrator = calibrator

    @property
    def classes_(self) -> np.ndarray:
        return self.pipeline.classes_

    def fit(self, X, y=None):
        raise NotImplementedError("prefit only: fit the pipeline and the calibrator separately (Day 4)")

    def predict_proba(self, X) -> np.ndarray:
        pos = list(self.pipeline.classes_).index(1)
        p1 = self.calibrator.transform(self.pipeline.predict_proba(X)[:, pos])
        out = np.empty((len(p1), 2))
        out[:, pos], out[:, 1 - pos] = p1, 1.0 - p1
        return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


CALIBRATORS = {"isotonic": IsotonicCalibrator, "sigmoid": PlattCalibrator}


# --- evaluation -------------------------------------------------------------

def calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict:
    """Discrimination + calibration summary for one probability vector."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    lr = LogisticRegression(C=np.inf).fit(_logit(p)[:, None], y)  # calibration slope/intercept
    rel = reliability_table(y, p, n_bins)
    w = np.array([b["n"] for b in rel]) / len(y)
    ece = float(np.sum(w * np.abs([b["mean_pred"] - b["observed"] for b in rel])))
    return {
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])), 5),
        "mean_pred": round(float(p.mean()), 4), "prevalence": round(float(y.mean()), 4),
        "calibration_in_the_large": round(float(y.mean() - p.mean()), 4),
        "calibration_slope": round(float(lr.coef_[0, 0]), 4),
        "calibration_intercept": round(float(lr.intercept_[0]), 4),
        "ece_quantile": round(ece, 5),
        "n_distinct_values": int(len(np.unique(p))),
    }


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Quantile bins: mean predicted vs observed rate with a Wilson 95% CI."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    z = stats.norm.ppf(0.975)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        k, ph = int(y[m].sum()), float(y[m].mean())
        centre = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        out.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": n, "positives": k,
                    "mean_pred": float(p[m].mean()), "observed": ph,
                    "ci_low": float(centre - half), "ci_high": float(centre + half)})
    return out


def crossfit_calibrated(p: np.ndarray, y: np.ndarray, folds: list, method: str = "isotonic") -> np.ndarray:
    """Honest calibrated OOF: the calibrator for fold k is fitted on the other folds' OOF predictions."""
    out = np.full(len(p), np.nan)
    for tr, te in folds:
        out[te] = CALIBRATORS[method]().fit(p[tr], y[tr]).transform(p[te])
    return out


def evaluate_calibration(p_oof: np.ndarray, y: np.ndarray, folds: list, n_bins: int = 15,
                         method: str = "none", compare: tuple[str, ...] = ("isotonic", "sigmoid"),
                         ) -> tuple[dict, object | None, dict[str, np.ndarray]]:
    """Raw vs calibrated OOF metrics; returns (report, final calibrator or None, probability vectors).

    "{m}_apparent" is fitted and scored on the same OOF (optimistic); "{m}_crossfit" is the honest estimate.
    """
    y = np.asarray(y)
    probs = {"raw_oof": p_oof}
    for m in dict.fromkeys(list(compare) + ([method] if method != "none" else [])):
        probs[f"{m}_apparent"] = CALIBRATORS[m]().fit(p_oof, y).transform(p_oof)
        probs[f"{m}_crossfit"] = crossfit_calibrated(p_oof, y, folds, m)
    final = None if method == "none" else CALIBRATORS[method]().fit(p_oof, y)
    report = {name: calibration_metrics(y, pv, n_bins) for name, pv in probs.items()}
    report["per_fold_brier"] = {
        name: [round(float(brier_score_loss(y[te], pv[te])), 5) for _, te in folds]
        for name, pv in probs.items() if not name.endswith("_apparent")
    }
    report["reliability"] = {name: reliability_table(y, pv, n_bins)
                             for name, pv in probs.items() if not name.endswith("_apparent")}
    return report, final, probs


def plot_reliability(report: dict, probs: dict[str, np.ndarray], path: Path, method: str = "isotonic",
                     title: str = "Reliability (5-fold OOF, train only)") -> None:
    """Reliability curve (raw vs one cross-fitted calibrator, or raw only) with a histogram of predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    styles = {"raw_oof": ("Model probability", "o")}
    if f"{method}_crossfit" in report["reliability"]:
        styles[f"{method}_crossfit"] = (f"{method.capitalize()} (cross-fitted)", "s")
    bins = np.linspace(0, max(float(np.max(probs[n])) for n in styles), 51)
    for name, (label, marker) in styles.items():
        rel = report["reliability"][name]
        x = np.array([b["mean_pred"] for b in rel])
        obs = np.array([b["observed"] for b in rel])
        err = np.array([[b["observed"] - b["ci_low"], b["ci_high"] - b["observed"]] for b in rel]).T
        ax.errorbar(x, obs, yerr=err, marker=marker, ms=4, capsize=2, lw=1,
                    label=f"{label}, Brier {report[name]['brier']:.4f}")
        axh.hist(probs[name], bins=bins, histtype="step", lw=1.2, label=label)
    lim = bins[-1]
    ax.plot([0, lim], [0, lim], ls="--", c="grey", lw=1, label="Perfect calibration")
    ax.set_ylabel("Observed diabetes rate")
    ax.set_title(title)
    ax.legend(fontsize=8)
    axh.set_xlabel("Predicted probability")
    axh.set_ylabel("Rows")
    axh.set_yscale("log")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
