"""Clinical sanity checks: does the model move in the direction known from EDA/epidemiology?

Each check changes one answer on many real TRAIN profiles (no labels used) and records the mean change
in predicted risk. These are plausibility checks of the model, not causal effects.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from diabetes_risk.config import load_config
from diabetes_risk.modeling.bundle import MODEL_FILE, model_dir
from diabetes_risk.modeling.selection import _write, load_train, metrics_path

# (name, column(s) -> (lower-risk code, higher-risk code)); codes are raw BRFSS codes
CHECKS = [
    ("age 30 -> 65", {"_AGE80": (30, 65)}),
    ("general health excellent -> poor", {"GENHLTH": (1, 5)}),
    ("BMI 22 -> 40 (height 170 cm)", {"HEIGHT3": (9170, 9170), "WEIGHT2": (9064, 9116)}),
    ("kidney disease no -> yes", {"CHCKDNY2": (2, 1)}),
    ("heart attack no -> yes", {"CVDINFR4": (2, 1)}),
    ("exercise yes -> no", {"EXERANY2": (1, 2)}),
    ("difficulty walking no -> yes", {"DIFFWALK": (2, 1)}),
]


def run_checks(model, base: pd.DataFrame) -> list[dict]:
    """Mean and share of profiles whose risk rises when one answer moves to the higher-risk code."""
    pos = list(model.classes_).index(1)
    out = []
    for name, change in CHECKS:
        lo, hi = base.copy(), base.copy()
        for col, (a, b) in change.items():
            lo[col], hi[col] = float(a), float(b)
        d = model.predict_proba(hi)[:, pos] - model.predict_proba(lo)[:, pos]
        out.append({"check": name, "expected": "risk increases", "n_profiles": int(len(d)),
                    "mean_delta": round(float(d.mean()), 4), "median_delta": round(float(np.median(d)), 4),
                    "share_increase": round(float((d > 0).mean()), 3), "passed": bool(d.mean() > 0)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=2000, help="train profiles used as starting points")
    args = ap.parse_args()
    cfg = load_config()
    model = joblib.load(model_dir() / MODEL_FILE)
    X, _ = load_train(cfg, sample_size=args.n)  # labels are not used
    checks = run_checks(model, X)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "split": "train",
               "note": "one answer changed per check on real profiles; association, not causation",
               "checks": checks, "all_passed": all(c["passed"] for c in checks)}
    _write(metrics_path("clinical_checks.json", cfg), payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
