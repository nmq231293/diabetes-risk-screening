"""Load the model bundle exactly as the API does and report problems (exit code 1 if not clean)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from diabetes_risk.api.service import ModelService
from diabetes_risk.config import REPO_ROOT


def main() -> int:
    svc = ModelService(Path(os.environ.get("DR_MODEL_DIR", REPO_ROOT / "models")))
    ok = svc.load()
    report = {"ready": ok, "reason": svc.reason, "warnings": svc.warnings,
              "model": svc.metadata.get("model_name"), "version": svc.metadata.get("version"),
              "thresholds": svc.thresholds, "bands": [b.name for b in svc.bands]}
    print(json.dumps(report, indent=2))
    return 0 if ok and not svc.warnings else 1


if __name__ == "__main__":
    sys.exit(main())
