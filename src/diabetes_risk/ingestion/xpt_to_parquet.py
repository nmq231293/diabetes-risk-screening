"""Convert the raw BRFSS XPT file to Parquet and write an ingestion manifest."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow

from diabetes_risk.config import data_root, load_config


def sha256_file(path: Path, chunk_bytes: int = 1 << 24) -> str:
    """Stream the file in chunks and return its SHA-256 hex digest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def run_ingestion() -> dict:
    """Read raw XPT, validate shape, write Parquet and manifest; return manifest."""
    cfg = load_config()
    root = data_root()
    raw = root / cfg["paths"]["raw_xpt"]
    out = root / cfg["paths"]["interim_parquet"]
    manifest_path = root / cfg["paths"]["manifest"]

    sha = sha256_file(raw)
    # latin-1 never fails on stray bytes; keep float64 so raw values are untouched
    df = pd.read_sas(raw, format="xport", encoding="latin-1")

    n_rows, n_cols = df.shape
    if n_rows != cfg["expected_rows"]:
        raise ValueError(f"Unexpected row count {n_rows}, expected {cfg['expected_rows']}")
    missing = [c for c in cfg["required_columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, engine="pyarrow", compression="zstd", index=False)

    manifest = {
        "source_file": raw.name,
        "size_bytes": raw.stat().st_size,
        "sha256": sha,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "parquet_file": out.name,
        "parquet_size_bytes": out.stat().st_size,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest