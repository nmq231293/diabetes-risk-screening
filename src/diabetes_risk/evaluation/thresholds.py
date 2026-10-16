"""Decision thresholds and risk bands chosen on calibrated OOF predictions (TRAIN only)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve


def confusion_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """Screening metrics when 'flag' means p >= t."""
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= t
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
    div = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"threshold": float(t), "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn), "flagged_rate": div(tp + fp, len(y)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Largest threshold whose sensitivity is >= target (ties in p can push it above target)."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    k = math.ceil(target * len(pos))  # positives that must be flagged
    return float(pos[k - 1])


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[1:][np.argmax(j[1:])])  # thr[0] is +inf (flag nobody)


def f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (reported for reference only; depends on prevalence)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def per_fold(y: np.ndarray, p: np.ndarray, t: float, folds: list) -> dict:
    """Fold-to-fold spread of the metrics at a fixed threshold (how stable the operating point is)."""
    rows = [confusion_at(np.asarray(y)[te], np.asarray(p)[te], t) for _, te in folds]
    out = {}
    for k in ("sensitivity", "specificity", "ppv", "flagged_rate"):
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
                  "folds": [round(float(x), 4) for x in v]}
    return out


def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Smallest threshold whose specificity is >= target (flag = p >= t, so t sits just above a negative)."""
    p = np.asarray(p, dtype=float)
    neg = np.sort(p[np.asarray(y) == 0])
    k = math.ceil(target * len(neg))  # negatives that must stay below t
    above = p[p > neg[k - 1]]
    return float(above.min()) if len(above) else float(np.nextafter(neg[k - 1], np.inf))


def choose_thresholds(y: np.ndarray, p: np.ndarray, folds: list, cfg: dict) -> dict:
    """Screening (target sensitivity) and high-specificity thresholds on OOF probabilities, with fold spread."""
    tc = cfg["thresholds"]
    chosen = {"screening": threshold_for_sensitivity(y, p, tc["screening_sensitivity"]),
              "high_specificity": threshold_for_specificity(y, p, tc["high_specificity"])}
    if not chosen["screening"] < chosen["high_specificity"]:
        raise ValueError(f"expected screening < high_specificity, got {chosen}")
    ref = {"youden": youden_threshold(y, p), "f1_max": f1_threshold(y, p), "prevalence": float(np.mean(y))}
    return {
        "rules": {"screening": f"largest threshold with OOF sensitivity >= {tc['screening_sensitivity']}",
                  "high_specificity": f"smallest threshold with OOF specificity >= {tc['high_specificity']}",
                  "flag": "p >= threshold"},
        "thresholds": chosen,  # exact values: rounding could move a threshold past a score
        "at_threshold": {k: confusion_at(y, p, v) for k, v in (chosen | ref).items()},
        "per_fold": {k: per_fold(y, p, v, folds) for k, v in chosen.items()},
    }


def resolve_bands(bands: list[dict], thresholds: dict[str, float]) -> list[dict]:
    """Replace threshold names (e.g. "screening") in band edges with their values; check the result."""
    out = [{"name": b["name"],
            "min_prob": float(thresholds.get(b["min_prob"], b["min_prob"])),
            "max_prob": float(thresholds.get(b["max_prob"], b["max_prob"]))} for b in bands]
    for prev, nxt in zip(out, out[1:]):
        if prev["max_prob"] != nxt["min_prob"] or prev["min_prob"] >= prev["max_prob"]:
            raise ValueError(f"bands not contiguous/increasing after resolving: {out}")
    if out[0]["min_prob"] != 0.0 or out[-1]["max_prob"] != 1.0 or out[-1]["min_prob"] >= 1.0:
        raise ValueError("bands must cover [0, 1]")
    return out


def risk_band_table(y: np.ndarray, p_cal: np.ndarray, bands: list[dict]) -> list[dict]:
    """Rows, observed rate (Wilson 95% CI) and share of all positives per band; [min, max), 1.0 in the last."""
    y, p = np.asarray(y), np.asarray(p_cal)
    z, n_pos, out = stats.norm.ppf(0.975), int(y.sum()), []
    for i, b in enumerate(bands):
        last = i == len(bands) - 1
        m = (p >= b["min_prob"]) & ((p <= b["max_prob"]) if last else (p < b["max_prob"]))
        n, k = int(m.sum()), int(y[m].sum())
        row = {"name": b["name"], "min_prob": b["min_prob"], "max_prob": b["max_prob"], "n": n,
               "share_of_rows": round(n / len(y), 4), "positives": k,
               "share_of_positives": round(k / n_pos, 4) if n_pos else None}
        if n:
            ph = k / n
            c = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
            h = z * math.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
            row |= {"observed_rate": round(ph, 4), "ci_low": round(c - h, 4), "ci_high": round(c + h, 4),
                    "mean_pred": round(float(p[m].mean()), 4)}
        out.append(row)
    return out


def band_of(p: float, bands: list[dict]) -> str:
    """Name of the band containing p ([min, max), 1.0 in the last band)."""
    for i, b in enumerate(bands):
        if b["min_prob"] <= p < b["max_prob"] or (i == len(bands) - 1 and p <= b["max_prob"]):
            return b["name"]
    raise ValueError(f"{p} is outside every band")


def check_bands(table: list[dict], min_share: float = 0.01) -> list[str]:
    """Warnings: empty/tiny bands or observed rates that do not increase across bands."""
    notes = [f"band '{r['name']}' holds {r['share_of_rows']:.2%} of rows" for r in table
             if r["share_of_rows"] < min_share]
    rates = [r.get("observed_rate") for r in table if r.get("observed_rate") is not None]
    if any(b <= a for a, b in zip(rates, rates[1:])):
        notes.append("observed rate is not strictly increasing across bands")
    return notes
