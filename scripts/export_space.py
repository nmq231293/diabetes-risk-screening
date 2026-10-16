"""Assemble a self-contained Hugging Face Docker Space folder (code + frozen model bundle, no Git LFS).

Usage: python scripts/export_space.py [--out build/space]
The bundle is ~0.4 MB, far below the 10 MB limit that needs LFS, so it is committed as a normal file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_FILES = ("champion.joblib", "metadata.json", "display_facts.json")
COPY_DIRS = ("configs", "src", "frontend")
COPY_FILES = ("Dockerfile", "requirements-api.txt")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root: Path, out: Path) -> Path:
    """Copy the files a Space needs into `out` (recreated); raise if the bundle is missing or inconsistent."""
    models = root / "models"
    missing = [f for f in BUNDLE_FILES if not (models / f).is_file()]
    if missing:
        raise FileNotFoundError(f"bundle files missing in {models}: {missing}")
    meta = json.loads((models / "metadata.json").read_text(encoding="utf-8"))
    if sha256(models / "champion.joblib") != meta["model_sha256"]:
        raise ValueError("champion.joblib does not match model_sha256 in metadata.json")
    template = root / "docs" / "space_README.md"
    if not template.is_file():
        raise FileNotFoundError(template)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in COPY_FILES:
        shutil.copy2(root / name, out / name)
    for name in COPY_DIRS:
        shutil.copytree(root / name, out / name, ignore=IGNORE)
    (out / "models").mkdir()
    for name in BUNDLE_FILES:
        shutil.copy2(models / name, out / "models" / name)
    shutil.copy2(template, out / "README.md")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "space")
    args = parser.parse_args(argv)
    try:
        out = export(ROOT, args.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Space folder ready: {out} ({size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
