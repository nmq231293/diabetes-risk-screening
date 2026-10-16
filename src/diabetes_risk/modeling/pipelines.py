"""Build full model pipelines: raw BRFSS codes -> features -> preprocessing -> estimator."""
from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from diabetes_risk.config import load_config
from diabetes_risk.features.builder import RiskFeatureBuilder, output_schema
from diabetes_risk.features.preprocessors import make_linear_preprocessor, make_tree_preprocessor
from diabetes_risk.preprocessing.cleaning import load_missing_codes

PREPROCESSORS = {"linear": make_linear_preprocessor, "tree": make_tree_preprocessor}


def make_feature_builder(
    cfg: dict | None = None, engineered: bool = True, exclude: Sequence[str] = ()
) -> RiskFeatureBuilder:
    """RiskFeatureBuilder with the decoding spec and rules embedded (no config files needed at predict time)."""
    cfg = cfg or load_config()
    return RiskFeatureBuilder(
        spec=load_missing_codes(cfg),
        feature_types=cfg["feature_types"],
        plausibility=cfg["plausibility"],
        engineered=engineered,
        exclude=tuple(exclude),
        comorbidities=tuple(cfg["groups"]["B"]),
    )


def make_model_pipeline(
    model: BaseEstimator,
    kind: str,
    cfg: dict | None = None,
    engineered: bool = True,
    exclude: Sequence[str] = (),
    sampler: BaseEstimator | None = None,
):
    """Pipeline(features -> prep -> [impute -> sampler] -> model); kind is 'linear' or 'tree'.

    With a sampler (e.g. SMOTE) an imblearn Pipeline is returned, so resampling runs in fit only.
    """
    cfg = cfg or load_config()
    builder = make_feature_builder(cfg, engineered, exclude)
    schema = output_schema(builder.feature_types, engineered, exclude, builder.comorbidities)
    steps = [("features", builder), ("prep", PREPROCESSORS[kind](schema))]
    if sampler is None:
        return Pipeline(steps + [("model", model)])

    from imblearn.pipeline import Pipeline as ImbPipeline  # optional dependency, only for resampling

    if kind == "tree":  # tree prep keeps NaN; SMOTE needs complete rows
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True).set_output(transform="pandas")))
    return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
