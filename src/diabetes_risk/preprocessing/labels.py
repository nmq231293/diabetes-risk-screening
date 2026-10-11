"""Create the binary diabetes label from DIABETE4 (decision D1)."""
from __future__ import annotations

import pandas as pd


def make_label(df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, dict]:
    """Return the 0/1 label for kept rows (index = df index) and a funnel dict."""
    t = cfg["target"]
    codes = df[t["source"]]

    # raw code counts must match the codebook, otherwise the read or the file is wrong
    counts = {int(k): int(v) for k, v in codes.value_counts().items()}
    expected = {int(k): int(v) for k, v in t["expected_counts"].items()}
    n_missing = int(codes.isna().sum())
    if counts != expected or n_missing != t["expected_missing"]:
        raise ValueError(
            f"{t['source']} counts differ from codebook: got {counts} + {n_missing} missing, "
            f"expected {expected} + {t['expected_missing']} missing"
        )

    mapping = {float(c): 1 for c in t["positive"]} | {float(c): 0 for c in t["negative"]}
    y = codes.map(mapping)
    keep = y.notna()
    y = y[keep].astype("int8").rename("target")

    funnel = {
        "n_input": int(len(df)),
        "raw_code_counts": {str(k): v for k, v in sorted(counts.items())},
        "n_missing": n_missing,
        "n_kept": int(keep.sum()),
        "n_dropped": int((~keep).sum()),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
    }
    return y, funnel
