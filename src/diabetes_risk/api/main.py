"""FastAPI app: health checks, model info, prediction, and the static frontend."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from diabetes_risk.api.mapper import MissingAnswersError
from diabetes_risk.api.schemas import ModelInfo, PredictionResponse, RiskBandOut, ScreeningForm
from diabetes_risk.api.service import ModelService, runtime_versions
from diabetes_risk.config import REPO_ROOT

API_VERSION = "0.1.0"


def create_app(model_dir: Path | None = None, frontend_dir: Path | None = None) -> FastAPI:
    """Build the app; paths default to DR_MODEL_DIR / DR_FRONTEND_DIR or the repo folders."""
    model_dir = Path(model_dir or os.environ.get("DR_MODEL_DIR", REPO_ROOT / "models"))
    frontend_dir = Path(frontend_dir or os.environ.get("DR_FRONTEND_DIR", REPO_ROOT / "frontend"))
    service = ModelService(model_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.load()
        yield

    app = FastAPI(title="Diabetes risk screening (technical demo)", version=API_VERSION, lifespan=lifespan)
    app.state.service = service

    def require_ready() -> ModelService:
        if not service.ready:
            raise HTTPException(status_code=503, detail=f"model not ready: {service.reason}")
        return service

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if service.ready:
            return {"status": "ready", "warnings": service.warnings}
        return JSONResponse(status_code=503, content={"status": "not_ready", "reason": service.reason})

    @app.get("/model-info", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        svc = require_ready()
        meta = svc.metadata
        return ModelInfo(
            model_name=meta["model_name"],
            version=str(meta["version"]),
            created_at_utc=meta.get("created_at_utc"),
            calibration=meta.get("calibration"),
            features=svc.features,
            thresholds=svc.thresholds,
            risk_bands=[RiskBandOut(**vars(b)) for b in svc.bands],
            metrics_file=meta.get("metrics_file"),
            training_data=meta.get("training_data"),
            library_versions={k: str(v) for k, v in (meta.get("library_versions") or {}).items()},
            runtime_versions=runtime_versions(),
            questions=svc.questions(),
            evaluation_facts=svc.facts,
            warnings=svc.warnings,
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(form: ScreeningForm) -> PredictionResponse:
        svc = require_ready()
        try:
            pred = svc.predict(form)
        except MissingAnswersError as exc:
            detail = [{"loc": ["body", f], "msg": "answer required by the model", "type": "missing"}
                      for f in exc.fields]
            raise HTTPException(status_code=422, detail=detail) from exc
        return PredictionResponse(
            probability=pred.probability,
            risk_band=RiskBandOut(**vars(pred.band)),
            thresholds=svc.thresholds,
            flagged=pred.flagged,
            unknown_answers=pred.unknown_answers,
            model_name=svc.metadata["model_name"],
            model_version=str(svc.metadata["version"]),
        )

    # Mounted last so the API routes above take precedence over "/".
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app


app = create_app()
