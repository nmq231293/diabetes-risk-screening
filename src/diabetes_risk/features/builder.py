"""RiskFeatureBuilder: raw BRFSS-coded columns -> decoded, plausible, model-ready features."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from diabetes_risk.preprocessing.cleaning import clean_frame
from diabetes_risk.preprocessing.plausibility import apply_plausibility, compute_bmi

TYPE_ORDER = ("binary", "ordinal", "nominal", "numeric")
DIFFICULTIES = ("DECIDE", "DIFFWALK", "DIFFDRES", "DIFFALON")
ENGINEERED = ("DRINKS_PER_MONTH", "N_COMORBIDITIES", "N_DIFFICULTIES")  # dropped when engineered=False


def _engineered_inputs(comorbidities: Sequence[str]) -> dict[str, tuple[str, ...]]:
    return {
        "BMI": ("WEIGHT2", "HEIGHT3"),
        "DRINKS_PER_MONTH": ("ALCDAY4", "AVEDRNK4"),
        "N_COMORBIDITIES": tuple(comorbidities),
        "N_DIFFICULTIES": DIFFICULTIES,
    }


def output_schema(
    feature_types: dict, engineered: bool = True, exclude: Sequence[str] = (), comorbidities: Sequence[str] = ()
) -> dict[str, list[str]]:
    """Output columns per encoding type, in output order."""
    excl = set(exclude)
    schema = {t: [c for c in feature_types.get(t, []) if c not in excl] for t in TYPE_ORDER}
    for name, deps in _engineered_inputs(comorbidities).items():
        if not deps or excl & set(deps):
            continue  # an input was ablated, so the derived feature goes too
        if name in ENGINEERED and not engineered:
            continue
        if name == "N_DIFFICULTIES" and not set(deps) <= set(feature_types.get("binary", [])):
            continue
        schema["numeric"].append(name)
    return schema


def required_inputs(feature_types: dict) -> list[str]:
    """Raw columns the builder needs, in config order."""
    cols = [c for t in TYPE_ORDER for c in feature_types.get(t, [])] + list(feature_types.get("bmi_inputs", []))
    return list(dict.fromkeys(cols))


def build_features(
    raw: pd.DataFrame,
    spec: dict,
    feature_types: dict,
    plausibility: dict | None = None,
    engineered: bool = True,
    exclude: Sequence[str] = (),
    comorbidities: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict]:
    """Decode, apply plausibility rules and derive features; return (features, funnel report)."""
    cols = required_inputs(feature_types)
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    clean, decode_report = clean_frame(raw[cols], {c: spec[c] for c in cols})
    clean, plaus_report = apply_plausibility(clean, plausibility or {})

    for c in feature_types.get("binary", []):
        clean[c] = clean[c].map({1.0: 1.0, 2.0: 0.0})  # 1 = yes (SEXVAR: male), NaN stays NaN

    bmi, n_bmi_out = compute_bmi(clean["WEIGHT2"], clean["HEIGHT3"], (plausibility or {}).get("bmi"))
    plaus_report["bmi_out_of_range"] = n_bmi_out
    derived = {
        "BMI": bmi,
        "DRINKS_PER_MONTH": clean["ALCDAY4"] * clean["AVEDRNK4"],
        "N_COMORBIDITIES": clean[list(comorbidities)].sum(axis=1, min_count=1) if comorbidities else None,
        "N_DIFFICULTIES": clean[list(DIFFICULTIES)].sum(axis=1, min_count=1)
        if set(DIFFICULTIES) <= set(clean.columns) else None,
    }

    schema = output_schema(feature_types, engineered, exclude, comorbidities)
    out = pd.DataFrame(index=raw.index)
    for t in TYPE_ORDER:
        for c in schema[t]:
            out[c] = derived[c] if c in derived else clean[c]
    out = out.astype(np.float32)
    return out, {"decoding": decode_report, "plausibility": plaus_report}


class RiskFeatureBuilder(TransformerMixin, BaseEstimator):
    """Stateless transformer: learns nothing from data, so it is safe before any CV split."""

    def __init__(
        self,
        spec: dict,
        feature_types: dict,
        plausibility: dict | None = None,
        engineered: bool = True,
        exclude: Sequence[str] = (),
        comorbidities: Sequence[str] = (),
    ) -> None:
        self.spec = spec
        self.feature_types = feature_types
        self.plausibility = plausibility
        self.engineered = engineered
        self.exclude = exclude
        self.comorbidities = comorbidities

    def fit(self, X: pd.DataFrame, y=None) -> RiskFeatureBuilder:
        """Validate inputs and fix the output schema; no statistics are learned."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RiskFeatureBuilder expects a pandas DataFrame with BRFSS column names")
        self.input_columns_ = required_inputs(self.feature_types)
        missing = [c for c in self.input_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        self.n_features_in_ = len(self.input_columns_)
        self.schema_ = output_schema(self.feature_types, self.engineered, self.exclude, self.comorbidities)
        self.feature_names_out_ = [c for t in TYPE_ORDER for c in self.schema_[t]]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return model-ready features (float32, NaN where unknown or implausible)."""
        check_is_fitted(self, "schema_")
        out, _ = build_features(X, self.spec, self.feature_types, self.plausibility,
                                self.engineered, self.exclude, self.comorbidities)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)
