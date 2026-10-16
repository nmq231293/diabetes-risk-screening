"""Load the model bundle (champion.joblib + metadata.json) and serve predictions."""
from __future__ import annotations

import json
import logging
import math
import warnings
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib

from diabetes_risk.api.mapper import (
    COLUMN_FIELD,
    SUPPORTED_COLUMNS,
    required_fields,
    to_brfss_row,
    unknown_answers,
)
from diabetes_risk.api.schemas import ScreeningForm
from diabetes_risk.config import load_config

log = logging.getLogger(__name__)

MODEL_FILE = "champion.joblib"
METADATA_FILE = "metadata.json"
REQUIRED_KEYS = ("model_name", "version", "features", "thresholds", "risk_bands")
REQUIRED_THRESHOLDS = ("screening", "high_specificity")
MODEL_LIBS = {"sklearn", "lightgbm", "xgboost", "imblearn", "numpy", "scipy", "joblib"}
RUNTIME_PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "lightgbm", "xgboost", "imbalanced-learn")
# Minimal valid form used for the load-time smoke prediction.
SMOKE_FORM = ScreeningForm.model_validate({
    "age": 50, "sex": "female", "weight_unit": "unknown", "height_unit": "unknown",
    "alcohol_frequency": "unknown",
    **{f: "unknown" for f in COLUMN_FIELD.values()
       if f not in ("age", "sex", "weight_unit", "height_unit", "alcohol_frequency",
                    "drinks_per_occasion", "binge_occasions")},
})


FACTS_FILE = "display_facts.json"


class ModelNotReadyError(RuntimeError):
    """Raised when a prediction is requested before a valid bundle is loaded."""


class BundleError(ValueError):
    """Raised when the model bundle is missing or violates the contract."""


@dataclass(frozen=True)
class RiskBand:
    name: str
    min_prob: float
    max_prob: float


@dataclass(frozen=True)
class Prediction:
    probability: float
    band: RiskBand
    flagged: dict[str, bool]
    unknown_answers: list[str]


def parse_risk_bands(raw: list[dict]) -> list[RiskBand]:
    """Validate bands: sorted, contiguous, covering [0, 1], unique names."""
    if not raw:
        raise BundleError("risk_bands is empty")
    bands = sorted(
        (RiskBand(str(b["name"]), float(b["min_prob"]), float(b["max_prob"])) for b in raw),
        key=lambda b: b.min_prob,
    )
    if len({b.name for b in bands}) != len(bands):
        raise BundleError("risk band names must be unique")
    if not math.isclose(bands[0].min_prob, 0.0, abs_tol=1e-9) or not math.isclose(bands[-1].max_prob, 1.0, abs_tol=1e-9):
        raise BundleError("risk bands must start at 0 and end at 1")
    for prev, nxt in zip(bands, bands[1:]):
        if not math.isclose(prev.max_prob, nxt.min_prob, abs_tol=1e-9):
            raise BundleError(f"gap or overlap between bands '{prev.name}' and '{nxt.name}'")
    if any(b.min_prob >= b.max_prob for b in bands):
        raise BundleError("each band needs min_prob < max_prob")
    return bands


def assign_band(p: float, bands: list[RiskBand]) -> RiskBand:
    """Band whose [min_prob, max_prob) contains p; p == 1.0 falls in the last band."""
    for band in bands:
        if band.min_prob <= p < band.max_prob:
            return band
    return bands[-1]


def parse_thresholds(raw: dict) -> dict[str, float]:
    """Validate the named decision thresholds."""
    missing = [k for k in REQUIRED_THRESHOLDS if k not in raw]
    if missing:
        raise BundleError(f"thresholds missing: {missing}")
    out = {str(k): float(v) for k, v in raw.items()}
    if not all(0.0 < v < 1.0 for v in out.values()):
        raise BundleError("thresholds must lie strictly between 0 and 1")
    return out


def runtime_versions() -> dict[str, str]:
    """Installed versions of the packages that matter for unpickling."""
    found = {}
    for pkg in RUNTIME_PACKAGES:
        for dist in (pkg, f"{pkg}-cpu") if pkg == "xgboost" else (pkg,):  # xgboost-cpu wheel in Docker
            try:
                found[pkg] = importlib_metadata.version(dist)
                break
            except importlib_metadata.PackageNotFoundError:
                continue
    return found


class ModelService:
    """Holds the loaded pipeline and metadata; never raises on load, reports a reason instead."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.pipeline = None
        self.metadata: dict = {}
        self.features: list[str] = []
        self.thresholds: dict[str, float] = {}
        self.bands: list[RiskBand] = []
        self.warnings: list[str] = []
        self.facts: dict | None = None  # test-set facts shown by the web page (models/display_facts.json)
        self.reason = "model not loaded yet"
        self._pos_index = 1

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        """Load and validate the bundle; on failure stay not-ready with a reason."""
        self.pipeline = None
        try:
            self._load()
        except Exception as exc:  # any failure must leave the API alive but not ready
            self.reason = f"{type(exc).__name__}: {exc}"
            log.warning("Model not ready: %s", self.reason)
            return False
        self.reason = ""
        log.info("Loaded %s %s", self.metadata["model_name"], self.metadata["version"])
        return True

    def _load(self) -> None:
        model_path, meta_path = self.model_dir / MODEL_FILE, self.model_dir / METADATA_FILE
        for path in (model_path, meta_path):
            if not path.is_file():
                raise BundleError(f"{path.name} not found in {self.model_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED_KEYS if k not in meta]
        if missing:
            raise BundleError(f"metadata.json missing keys: {missing}")
        features = [str(f) for f in meta["features"]]
        unsupported = sorted(set(features) - SUPPORTED_COLUMNS)
        if unsupported:
            raise BundleError(f"mapper cannot produce model features: {unsupported}")
        thresholds = parse_thresholds(meta["thresholds"])
        bands = parse_risk_bands(meta["risk_bands"])

        notes = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline = joblib.load(model_path)  # trusted local file only: unpickling runs code
        notes += [f"while loading: {w.message}" for w in caught
                  if w.category.__module__.split(".")[0] in MODEL_LIBS]  # e.g. InconsistentVersionWarning
        if not hasattr(pipeline, "predict_proba"):
            raise BundleError("model has no predict_proba")
        classes = [int(c) for c in getattr(pipeline, "classes_", [0, 1])]
        if 1 not in classes:
            raise BundleError(f"positive class 1 not in classes_ {classes}")

        runtime = runtime_versions()
        for pkg, trained in (meta.get("library_versions") or {}).items():
            if pkg in runtime and runtime[pkg] != str(trained):
                notes.append(f"{pkg} trained with {trained}, running {runtime[pkg]}")
        try:
            config_features = load_config()["features"]["use"]
            if list(config_features) != features:
                notes.append("metadata features differ from configs/base.yaml features.use")
        except (OSError, KeyError) as exc:
            notes.append(f"could not compare with config features: {exc}")

        self.facts = self._load_facts(meta, thresholds, notes)
        self.pipeline, self.metadata, self.features = pipeline, meta, features
        self.thresholds, self.bands, self.warnings = thresholds, bands, notes
        self._pos_index = classes.index(1)
        try:
            self._probability(to_brfss_row(SMOKE_FORM, features))
        except Exception:
            self.pipeline = None
            raise

    def _load_facts(self, meta: dict, thresholds: dict[str, float], notes: list[str]) -> dict | None:
        """Read display_facts.json; on any mismatch return None and add a warning (never blocks predictions)."""
        path = self.model_dir / FACTS_FILE
        if not path.is_file():
            notes.append(f"{FACTS_FILE} not found: the web page cannot show test-set facts")
            return None
        try:
            facts = json.loads(path.read_text(encoding="utf-8"))
            shas = {meta.get("model_sha256"), (meta.get("reserialized") or {}).get("from_sha256")}
            if facts["model_sha256"] not in shas:
                raise ValueError("model_sha256 differs from metadata.json")
            for name, op in facts["operating_points"].items():
                if name not in thresholds or abs(float(op["threshold"]) - thresholds[name]) > 1e-9:
                    raise ValueError(f"threshold {name} differs from metadata.json")
            return facts
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"{FACTS_FILE} ignored: {exc}")
            return None

    def _probability(self, row) -> float:
        p = float(self.pipeline.predict_proba(row)[0, self._pos_index])
        if not 0.0 <= p <= 1.0 or math.isnan(p):
            raise ValueError(f"model returned an invalid probability {p}")
        return p

    def predict(self, form: ScreeningForm) -> Prediction:
        """Probability of the positive class for one form (raises MissingAnswersError)."""
        if not self.ready:
            raise ModelNotReadyError(self.reason)
        p = self._probability(to_brfss_row(form, self.features))
        return Prediction(
            probability=p,
            band=assign_band(p, self.bands),
            flagged={name: p >= t for name, t in self.thresholds.items()},
            unknown_answers=unknown_answers(form, self.features),
        )

    def questions(self) -> list[dict[str, str]]:
        """Form fields used by the loaded model, in feature order."""
        out = [{"field": COLUMN_FIELD[c], "column": c} for c in self.features]
        if "alcohol_frequency" in required_fields(self.features) and "ALCDAY4" not in self.features:
            out.append({"field": "alcohol_frequency", "column": "ALCDAY4 (skip logic only)"})
        return out
