"""Decode BRFSS answer codes into clean values, one rule per variable (stateless)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from diabetes_risk.config import REPO_ROOT, load_config

LB_TO_KG = 0.45359237


def load_missing_codes(cfg: dict | None = None) -> dict:
    """Load the per-variable decoding spec referenced by the main config."""
    cfg = cfg or load_config()
    return load_config(REPO_ROOT / cfg["paths"]["missing_codes"])


def _decode(s: pd.Series, rule: dict) -> tuple[pd.Series, pd.Series]:
    """Return (decoded values, mask of values that are not valid, zero or missing codes)."""
    v = s.astype("float64")
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    known = v.isna() | v.isin(rule.get("missing", []))
    kind = rule["kind"]

    if kind == "categorical":
        valid = v.isin(rule["valid"])
        out[valid] = v[valid]
        for src, dst in rule.get("recode", {}).items():
            hit = v == float(src)
            out[hit] = float(dst)
            valid |= hit
    elif kind in ("count", "numeric", "scaled"):
        lo, hi = rule["range"]
        valid = v.between(lo, hi)
        out[valid] = v[valid] / rule.get("divisor", 1)
        zero = v.isin(rule.get("zero", []))
        out[zero] = 0.0
        valid |= zero
    elif kind == "alcohol_days":
        week = v.between(101, 107)  # days per week -> days per 30
        month = v.between(201, 230)
        zero = v.isin(rule.get("zero", []))
        out[week] = (v[week] - 100) * 30 / 7
        out[month] = v[month] - 200
        out[zero] = 0.0
        valid = week | month | zero
    elif kind == "weight_kg":
        lb = v.between(50, 776)
        kg = v.between(9023, 9352)
        out[lb] = v[lb] * LB_TO_KG
        out[kg] = v[kg] - 9000
        valid = lb | kg
    elif kind == "height_cm":
        ft, inch = v // 100, v % 100
        imp = v.between(200, 711) & (inch < 12)
        cm = v.between(9061, 9998)
        out[imp] = ft[imp] * 30.48 + inch[imp] * 2.54
        out[cm] = v[cm] - 9000
        valid = imp | cm
    else:
        raise ValueError(f"Unknown kind {kind!r}")

    return out, ~(valid | known)


def clean_frame(df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    """Decode every spec column present in df; return cleaned frame and per-column counts."""
    cols = [c for c in spec if c in df.columns]
    out = pd.DataFrame(index=df.index)
    report = {}
    for c in cols:
        rule = spec[c]
        raw = df[c].astype("float64")
        clean, unexpected = _decode(raw, rule)
        filled = pd.Series(False, index=df.index)
        for src, codes in rule.get("zero_if", {}).items():
            hit = clean.isna() & raw.isna() & df[src].isin(codes)  # skipped by design
            clean[hit] = 0.0
            filled |= hit
        out[c] = clean.astype("float32")
        report[c] = {
            "n_valid": int(clean.notna().sum() - filled.sum()),
            "n_zero_filled_by_skip": int(filled.sum()),
            "n_missing_code": int(raw.isin(rule.get("missing", [])).sum()),
            "n_blank": int((raw.isna() & ~filled).sum()),
            "n_unexpected": int(unexpected.sum()),
        }
    return out, report
