"""Day 5 round-trip: test rows -> form -> API == pipeline.predict_proba on the raw rows.

Skipped until the real bundle (models/champion.joblib) and processed/test.parquet exist.
Reads feature columns only (no label), after the one-time test evaluation of Day 4.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from diabetes_risk.api.main import create_app
from diabetes_risk.api.mapper import NotRepresentableError, form_from_brfss_row
from diabetes_risk.api.schemas import ScreeningForm
from diabetes_risk.config import REPO_ROOT, data_root, load_config

MODEL_DIR = Path(os.environ.get("DR_MODEL_DIR", REPO_ROOT / "models"))
TEST_PARQUET = data_root() / load_config()["paths"]["test_parquet"]
N_ROWS = 50

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "champion.joblib").is_file() or not TEST_PARQUET.is_file(),
    reason="needs the real champion bundle and processed/test.parquet (Day 5)",
)


def test_test_rows_through_api_match_pipeline():
    with TestClient(create_app(model_dir=MODEL_DIR)) as client:
        service = client.app.state.service
        assert service.ready, service.reason
        raw = pd.read_parquet(TEST_PARQUET, columns=service.features).sample(n=500, random_state=42)

        rows, via_api, skipped = [], [], 0
        for rec in raw.to_dict("records"):
            try:
                form = ScreeningForm.model_validate(form_from_brfss_row(rec))
            except (NotRepresentableError, ValidationError):
                skipped += 1  # valid BRFSS value outside the form's ranges
                continue
            r = client.post("/predict", json=form.model_dump(exclude_none=True))
            assert r.status_code == 200, r.text
            rows.append(rec)
            via_api.append(r.json()["probability"])
            if len(rows) == N_ROWS:
                break

        assert len(rows) == N_ROWS, f"only {len(rows)} representable rows ({skipped} skipped)"
        pos = list(service.pipeline.classes_).index(1)
        # One row at a time, like the API: batched float32 math can differ in the last digits.
        direct = [service.pipeline.predict_proba(pd.DataFrame([rec], columns=service.features))[0, pos]
                  for rec in rows]
        np.testing.assert_allclose(via_api, direct, rtol=0, atol=1e-12)
