"""Clone the committed repo into a temp dir and run the test suite there (no data, no model bundle).

Usage: python scripts/fresh_clone_check.py [--source .]
Passes when pytest exits 0 with no failures; tests that need data or the bundle must skip. Commit first:
only committed files are cloned.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="fresh_clone_") as tmp:
        dest = Path(tmp) / "repo"
        subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(args.source), str(dest)], check=True)
        leaked = [p for p in ("data/raw", "data/processed", "models/champion.joblib") if (dest / p).exists()]
        if leaked:
            print(f"clone is not clean, contains: {leaked}", file=sys.stderr)
            return 1
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs"],
                             cwd=dest, capture_output=True, text=True)
    print(run.stdout[-2500:])
    summary = re.findall(r"(\d+) (passed|skipped|failed|error)", run.stdout.splitlines()[-1] if run.stdout else "")
    print("fresh clone:", ", ".join(f"{n} {k}" for n, k in summary) or "no summary", "| exit", run.returncode)
    return run.returncode


if __name__ == "__main__":
    sys.exit(main())
