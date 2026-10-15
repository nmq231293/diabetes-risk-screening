"""Fitted preprocessing after RiskFeatureBuilder: one version for linear models, one for trees."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class PresentColumns:
    """Picklable column selector: listed columns that exist in X, in X order."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)

    def __call__(self, X) -> list[str]:
        wanted = set(self.names)
        return [c for c in X.columns if c in wanted]


def _onehot() -> OneHotEncoder:
    # NaN becomes its own category ("unknown" is information, e.g. refused income)
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)


def make_linear_preprocessor(schema: dict[str, list[str]]) -> ColumnTransformer:
    """Numeric: median impute + missing indicator + standardise. Categorical: one-hot with a NaN level."""
    numeric = schema["numeric"]
    categorical = schema["binary"] + schema["ordinal"] + schema["nominal"]
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [("num", num, PresentColumns(numeric)), ("cat", _onehot(), PresentColumns(categorical))],
        remainder="drop",
    ).set_output(transform="pandas")


def make_tree_preprocessor(schema: dict[str, list[str]]) -> ColumnTransformer:
    """Binary/ordinal/numeric pass through with NaN (trees split on it); nominal one-hot."""
    ordered = schema["binary"] + schema["ordinal"] + schema["numeric"]
    return ColumnTransformer(
        [("num", "passthrough", PresentColumns(ordered)), ("cat", _onehot(), PresentColumns(schema["nominal"]))],
        remainder="drop",
    ).set_output(transform="pandas")
