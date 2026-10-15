"""Cleaning funnel on the TRAIN split: what decoding and plausibility rules did to each column."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from diabetes_risk.config import data_root, load_config
from diabetes_risk.features.builder import build_features, required_inputs
from diabetes_risk.preprocessing.cleaning import load_missing_codes


def run_cleaning_funnel() -> dict:
    """Read train inputs only (no label), build features, write cleaning_funnel_train.json."""
    cfg = load_config()
    root = data_root()
    types = cfg["feature_types"]
    cols = required_inputs(types)
    raw = pd.read_parquet(root / cfg["paths"]["train_parquet"], columns=cols)
    feats, report = build_features(raw, load_missing_codes(cfg), types, cfg["plausibility"],
                                   engineered=True, comorbidities=cfg["groups"]["B"])
    n = len(raw)
    del raw

    funnel = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train",
        "n_rows": n,
        "rows_dropped": 0,  # cleaning never drops rows; unknown values become NaN and are handled in the model
        "label_funnel_ref": cfg["paths"]["split_manifest"],
        "plausibility_rules": cfg["plausibility"],
        "decoding": report["decoding"],
        "plausibility_set_missing": report["plausibility"],
        "features_out": {
            "n_columns": feats.shape[1],
            "columns": list(feats.columns),
            "missing_rate": {c: round(float(feats[c].isna().mean()), 4) for c in feats.columns},
        },
        "rows_complete_case": int(feats.notna().all(axis=1).sum()),
        "rows_with_bmi": int(feats["BMI"].notna().sum()),
    }
    path = (root / cfg["paths"]["cleaning_funnel"]).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    return funnel
