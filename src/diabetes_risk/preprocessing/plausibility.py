"""Physiological plausibility rules applied to decoded values (stateless, no label)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_plausibility(clean: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict]:
    """Set implausible decoded values to NaN; return the frame and counts per rule."""
    out = clean.copy()
    report: dict[str, int] = {}
    for col, (lo, hi) in rules.get("ranges", {}).items():
        if col not in out:
            continue
        bad = out[col].notna() & ~out[col].between(lo, hi)
        out.loc[bad, col] = np.nan
        report[f"range_{col}"] = int(bad.sum())
    if rules.get("drinker_zero_drinks") and {"ALCDAY4", "AVEDRNK4"} <= set(out.columns):
        bad = (out["ALCDAY4"] > 0) & (out["AVEDRNK4"] == 0)  # drinks on some days but 0 per drinking day
        out.loc[bad, "AVEDRNK4"] = np.nan
        report["drinker_zero_drinks"] = int(bad.sum())
    return out, report


def compute_bmi(weight_kg: pd.Series, height_cm: pd.Series, bmi_range: list | None) -> tuple[pd.Series, int]:
    """BMI in kg/m2; values outside [low, high) become NaN. Returns (bmi, n_out_of_range)."""
    bmi = weight_kg.astype("float64") / (height_cm.astype("float64") / 100) ** 2
    if not bmi_range:
        return bmi, 0
    lo, hi = bmi_range
    bad = bmi.notna() & ~bmi.between(lo, hi, inclusive="left")
    bmi[bad] = np.nan
    return bmi, int(bad.sum())
