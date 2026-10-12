"""EDA on the TRAIN split only: JSON metrics for the report plus a few figures."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from diabetes_risk.config import data_root, load_config  # noqa: E402
from diabetes_risk.preprocessing.cleaning import clean_frame, load_missing_codes  # noqa: E402

# reference palette: slot 1 / slot 2, light surface
NEG, POS = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
AGE_BANDS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
             "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
GENHLTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]
MISSING_GAP_FLAG = 0.05  # missing-rate gap between labels worth a look (possible leakage)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (mid - half, mid + half)


def _categorical(x: pd.Series, y: pd.Series) -> list[dict]:
    """Count and positive rate (with 95% CI) per value, missing as its own row."""
    key = x.astype("object").where(x.notna(), "missing")
    rows = []
    for val, grp in y.groupby(key, sort=False):
        n, k = int(len(grp)), int(grp.sum())
        lo, hi = _wilson(k, n)
        rows.append({"value": val if val == "missing" else float(val), "n": n,
                     "positive_rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]})
    return sorted(rows, key=lambda r: (r["value"] == "missing", r["value"] if r["value"] != "missing" else 0))


def _numeric(x: pd.Series, y: pd.Series) -> dict:
    """Quartiles and mean per label for non-missing values."""
    out = {}
    for lab in (0, 1):
        v = x[(y == lab) & x.notna()]
        out[str(lab)] = {"n": int(len(v)), "mean": round(float(v.mean()), 3),
                         "q1": round(float(v.quantile(0.25)), 3), "median": round(float(v.median()), 3),
                         "q3": round(float(v.quantile(0.75)), 3)}
    return out


def _style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _rate_bars(rows: list[dict], labels: list[str], title: str, path: Path) -> None:
    rows = [r for r in rows if r["value"] != "missing"]
    rate = np.array([r["positive_rate"] for r in rows]) * 100
    ci = np.array([r["ci95"] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor=SURFACE)
    ax.bar(labels[: len(rows)], rate, color=NEG, width=0.7)
    ax.errorbar(labels[: len(rows)], rate, yerr=[rate - ci[:, 0], ci[:, 1] - rate],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    _style(ax, title, "Diabetes (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _figures(clean: pd.DataFrame, y: pd.Series, bmi: pd.Series, metrics: dict, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    p = out_dir / "eda_prevalence_by_age.png"
    _rate_bars(metrics["categorical"]["_AGEG5YR"], AGE_BANDS, "Diabetes by age band (train, 95% CI)", p)
    paths.append(p)

    p = out_dir / "eda_prevalence_by_genhlth.png"
    _rate_bars(metrics["categorical"]["GENHLTH"], GENHLTH, "Diabetes by self-rated health (train, 95% CI)", p)
    paths.append(p)

    p = out_dir / "eda_bmi_by_label.png"
    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor=SURFACE)
    bins = np.arange(12, 61, 1)
    for lab, color, name in ((0, NEG, "No diabetes"), (1, POS, "Diabetes")):
        ax.hist(bmi[(y == lab)].clip(12, 60).dropna(), bins=bins, density=True,
                histtype="step", linewidth=2, color=color, label=name)
    _style(ax, "BMI distribution by label (train, computed from height/weight)", "Density")
    ax.set_xlabel("BMI (kg/m², clipped to 12-60)", color=INK2, fontsize=9)
    handles = [Line2D([0], [0], color=c, lw=2, label=n) for c, n in ((NEG, "No diabetes"), (POS, "Diabetes"))]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    p = out_dir / "eda_missing_rate.png"
    miss = pd.Series(metrics["missing_rate"]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(miss) + 1), facecolor=SURFACE)
    ax.barh(miss.index, miss.values * 100, color=NEG, height=0.7)
    _style(ax, "Missing after decoding, model features (train)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Missing (%)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    return [str(x) for x in paths]


def run_eda() -> dict:
    """Read train only, decode codes, write eda_train.json and figures; return metrics."""
    cfg = load_config()
    spec = load_missing_codes(cfg)
    root = data_root()
    f = cfg["features"]
    cols = list(dict.fromkeys(f["use"] + f["crosscheck"] + f["eval_only"]))
    train = pd.read_parquet(root / cfg["paths"]["train_parquet"], columns=cols + ["target"])
    y = train["target"].astype("int8")
    clean, report = clean_frame(train[cols], spec)
    del train

    bmi = clean["WEIGHT2"] / (clean["HEIGHT3"] / 100) ** 2
    both = bmi.notna() & clean["_BMI5"].notna()
    diff = (bmi[both] - clean["_BMI5"][both]).abs()

    use = f["use"]
    missing_rate = {c: round(float(clean[c].isna().mean()), 4) for c in use}
    by_label = {c: {str(l): round(float(clean.loc[y == l, c].isna().mean()), 4) for l in (0, 1)} for c in use}
    numeric_cols = [c for c in cols if spec[c]["kind"] != "categorical"]
    categorical_cols = [c for c in cols if spec[c]["kind"] == "categorical"]

    metrics = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train",
        "n_train": int(len(y)),
        "n_positive": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "decoding": report,
        "missing_rate": missing_rate,
        "missing_rate_by_label": by_label,
        "categorical": {c: _categorical(clean[c], y) for c in categorical_cols},
        "numeric": {c: _numeric(clean[c], y) for c in numeric_cols} | {"BMI_computed": _numeric(bmi, y)},
        "bmi_crosscheck": {
            "n_both": int(both.sum()),
            "share_abs_diff_le_0_5": round(float((diff <= 0.5).mean()), 4),
            "median_abs_diff": round(float(diff.median()), 4),
        },
        "flags": {
            "unexpected_codes": {c: r["n_unexpected"] for c, r in report.items() if r["n_unexpected"]},
            "missing_gap_by_label": {c: v for c, v in by_label.items()
                                     if abs(v["1"] - v["0"]) > MISSING_GAP_FLAG},
        },
    }
    metrics["figures"] = _figures(clean, y, bmi, metrics, (root / cfg["paths"]["figures_dir"]).resolve())

    path = (root / cfg["paths"]["eda_metrics"]).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
