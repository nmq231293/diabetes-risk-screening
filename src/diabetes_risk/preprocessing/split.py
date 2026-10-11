"""Stratified 80/20 train/test split and its manifest (decision D3)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from diabetes_risk.config import data_root, load_config
from diabetes_risk.preprocessing.labels import make_label


def stratified_split(
    df: pd.DataFrame, y: pd.Series, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labelled rows into train/test, stratified on y; add row_id and target."""
    train_idx, test_idx = train_test_split(
        y.index.to_numpy(), test_size=test_size, stratify=y.to_numpy(),
        shuffle=True, random_state=seed,
    )
    parts = []
    for idx in (np.sort(train_idx), np.sort(test_idx)):
        part = df.loc[idx].copy()
        part.insert(0, "row_id", idx.astype("int32"))  # position in the interim parquet
        part["target"] = y.loc[idx].to_numpy()
        parts.append(part.reset_index(drop=True))
    return parts[0], parts[1]


def run_label_and_split() -> dict:
    """Build the label, split, write train/test Parquet and the split manifest."""
    cfg = load_config()
    root = data_root()
    src = root / cfg["paths"]["interim_parquet"]
    df = pd.read_parquet(src)
    key = cfg["id_columns"]
    if df.duplicated(subset=key).any():
        raise ValueError(f"{key} does not identify rows uniquely")

    y, funnel = make_label(df, cfg)
    train, test = stratified_split(df, y, cfg["split"]["test_size"], cfg["seed"])
    del df

    if not set(train["row_id"]).isdisjoint(test["row_id"]):
        raise ValueError("Train and test share rows")
    prev_tr, prev_te = float(train["target"].mean()), float(test["target"].mean())
    if abs(prev_tr - prev_te) > 1e-3:
        raise ValueError(f"Prevalence differs between splits: {prev_tr:.4f} vs {prev_te:.4f}")

    for name, part in (("train_parquet", train), ("test_parquet", test)):
        out = root / cfg["paths"][name]
        out.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(out, engine="pyarrow", compression="zstd", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_parquet": src.name,
        "seed": cfg["seed"],
        "test_size": cfg["split"]["test_size"],
        "label": funnel,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "positives_train": int(train["target"].sum()),
        "positives_test": int(test["target"].sum()),
        "prevalence_train": round(prev_tr, 5),
        "prevalence_test": round(prev_te, 5),
    }
    path = root / cfg["paths"]["split_manifest"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
