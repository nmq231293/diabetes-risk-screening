"""Project paths and config loading."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load the YAML config."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_root() -> Path:
    """Data root; override with DR_DATA_ROOT (e.g. Google Drive on Colab)."""
    return Path(os.environ.get("DR_DATA_ROOT", REPO_ROOT / "data"))