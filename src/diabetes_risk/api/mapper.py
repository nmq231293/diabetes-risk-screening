"""Convert a ScreeningForm into one BRFSS-coded row, and back (for round-trip checks)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from diabetes_risk.api.schemas import (
    BINGE_MAX,
    BMI_RANGE,
    DRINKS_MAX,
    HEIGHT_CM_RANGE,
    HEIGHT_TOTAL_IN_RANGE,
    LB_TO_KG,
    WEIGHT_RANGE,
    ScreeningForm,
    round_height,
    round_weight,
)
from diabetes_risk.preprocessing.cleaning import load_missing_codes

SPEC = load_missing_codes()
YES_NO = {"yes": 1, "no": 2}

# form field -> (BRFSS column, option -> code); "unknown" is resolved from missing_codes.yaml
CATEGORICAL: dict[str, tuple[str, dict[str, int]]] = {
    "sex": ("SEXVAR", {"male": 1, "female": 2}),
    "general_health": ("GENHLTH", {"excellent": 1, "very_good": 2, "good": 3, "fair": 4, "poor": 5}),
    "exercise_past_month": ("EXERANY2", YES_NO),
    "teeth_removed": ("RMVTETH4", {"1_to_5": 1, "6_or_more": 2, "all": 3, "none": 8}),
    "heart_attack": ("CVDINFR4", YES_NO),
    "coronary_heart_disease": ("CVDCRHD4", YES_NO),
    "stroke": ("CVDSTRK3", YES_NO),
    "asthma": ("ASTHMA3", YES_NO),
    "copd": ("CHCCOPD3", YES_NO),
    "depression": ("ADDEPEV3", YES_NO),
    "kidney_disease": ("CHCKDNY2", YES_NO),
    "arthritis": ("HAVARTH4", YES_NO),
    "marital_status": ("MARITAL", {
        "married": 1, "divorced": 2, "widowed": 3, "separated": 4, "never_married": 5, "unmarried_couple": 6,
    }),
    "education": ("EDUCA", {
        "never_attended": 1, "elementary": 2, "some_high_school": 3, "high_school_graduate": 4,
        "some_college": 5, "college_graduate": 6,
    }),
    "home_ownership": ("RENTHOM1", {"own": 1, "rent": 2, "other": 3}),
    "employment": ("EMPLOY1", {
        "employed": 1, "self_employed": 2, "out_of_work_1y_plus": 3, "out_of_work_under_1y": 4,
        "homemaker": 5, "student": 6, "retired": 7, "unable_to_work": 8,
    }),
    "income": ("INCOME3", {
        "under_10k": 1, "10k_15k": 2, "15k_20k": 3, "20k_25k": 4, "25k_35k": 5, "35k_50k": 6,
        "50k_75k": 7, "75k_100k": 8, "100k_150k": 9, "150k_200k": 10, "200k_plus": 11,
    }),
    "difficulty_concentrating": ("DECIDE", YES_NO),
    "difficulty_walking": ("DIFFWALK", YES_NO),
    "difficulty_dressing": ("DIFFDRES", YES_NO),
    "difficulty_errands": ("DIFFALON", YES_NO),
    "smoking_status": ("_SMOKER3", {"current_every_day": 1, "current_some_days": 2, "former": 3, "never": 4}),
    "smokeless_tobacco": ("USENOW3", {"every_day": 1, "some_days": 2, "not_at_all": 3}),
    "e_cigarettes": ("ECIGNOW3", {"never": 1, "every_day": 2, "some_days": 3, "former": 4}),
}
DAY_COUNTS = {"physical_unwell_days": "PHYSHLTH", "mental_unwell_days": "MENTHLTH"}
DRINK_COUNTS = {"drinks_per_occasion": "AVEDRNK4", "binge_occasions": "DRNK3GE5"}

# BRFSS column -> the form field that answers it (the field that must not be empty)
COLUMN_FIELD: dict[str, str] = {
    **{col: field for field, (col, _) in CATEGORICAL.items()},
    **{col: field for field, col in DAY_COUNTS.items()},
    **{col: field for field, col in DRINK_COUNTS.items()},
    "_AGE80": "age",
    "WEIGHT2": "weight_unit",
    "HEIGHT3": "height_unit",
    "ALCDAY4": "alcohol_frequency",
}
SUPPORTED_COLUMNS = frozenset(COLUMN_FIELD)
DRINKING = ("per_week", "per_month")


class MissingAnswersError(ValueError):
    """Raised when the model needs answers that the form left empty."""

    def __init__(self, fields: list[str]):
        super().__init__(f"missing answers: {', '.join(fields)}")
        self.fields = fields


class NotRepresentableError(ValueError):
    """Raised when a BRFSS value cannot be expressed through the form."""


def dont_know_code(column: str) -> int:
    """First missing code of a column ("Don't know" where it exists, else "Refused")."""
    missing = SPEC[column].get("missing", [])
    if not missing:
        raise ValueError(f"{column} has no missing code; the form must not allow 'unknown'")
    return int(missing[0])


def required_fields(columns: Sequence[str]) -> list[str]:
    """Form fields that must be answered to build the given columns."""
    fields = [COLUMN_FIELD[c] for c in columns]
    if any(c in DRINK_COUNTS.values() for c in columns):
        fields.append("alcohol_frequency")  # decides whether drink questions apply
    return list(dict.fromkeys(fields))


def missing_answers(form: ScreeningForm, columns: Sequence[str]) -> list[str]:
    """Required fields left empty (drink counts only count when the person drank)."""
    drinker = form.alcohol_frequency in DRINKING
    return [
        f for f in required_fields(columns)
        if getattr(form, f) is None and (f not in DRINK_COUNTS or drinker)
    ]


def unknown_answers(form: ScreeningForm, columns: Sequence[str]) -> list[str]:
    """Required fields answered 'unknown'."""
    return [f for f in required_fields(columns) if getattr(form, f) == "unknown"]


def _count_code(value: int | str | None, column: str) -> float:
    if value is None:
        return np.nan
    if value == "unknown":
        return dont_know_code(column)
    return 88 if value == 0 else int(value)


def form_to_codes(form: ScreeningForm) -> dict[str, float]:
    """All BRFSS codes the form can produce; unanswered or skipped questions are NaN."""
    codes: dict[str, float] = {"_AGE80": min(form.age, 80)}

    for field, (col, options) in CATEGORICAL.items():
        value = getattr(form, field)
        if value is None:
            codes[col] = np.nan
        elif value == "unknown":
            codes[col] = dont_know_code(col)
        else:
            codes[col] = options[value]

    for field, col in DAY_COUNTS.items():
        codes[col] = _count_code(getattr(form, field), col)

    if form.weight_unit == "kg":
        codes["WEIGHT2"] = 9000 + round_weight(form.weight)
    elif form.weight_unit == "lb":
        codes["WEIGHT2"] = round_weight(form.weight)
    elif form.weight_unit == "unknown":
        codes["WEIGHT2"] = dont_know_code("WEIGHT2")
    else:
        codes["WEIGHT2"] = np.nan

    if form.height_unit == "cm":
        codes["HEIGHT3"] = 9000 + round_height(form.height_cm)
    elif form.height_unit == "ft_in":
        codes["HEIGHT3"] = form.height_ft * 100 + round_height(form.height_in)
    elif form.height_unit == "unknown":
        codes["HEIGHT3"] = dont_know_code("HEIGHT3")
    else:
        codes["HEIGHT3"] = np.nan

    freq = form.alcohol_frequency
    if freq == "per_week":
        codes["ALCDAY4"] = 100 + form.alcohol_days
    elif freq == "per_month":
        codes["ALCDAY4"] = 200 + form.alcohol_days
    elif freq == "none":
        codes["ALCDAY4"] = 888
    elif freq == "unknown":
        codes["ALCDAY4"] = dont_know_code("ALCDAY4")
    else:
        codes["ALCDAY4"] = np.nan
    for field, col in DRINK_COUNTS.items():
        # blank for non-drinkers, exactly like the BRFSS skip pattern
        codes[col] = _count_code(getattr(form, field), col) if freq in DRINKING else np.nan

    return codes


def to_brfss_row(form: ScreeningForm, columns: Sequence[str]) -> pd.DataFrame:
    """One-row DataFrame with exactly `columns` (BRFSS codes, float64), in that order."""
    unsupported = [c for c in columns if c not in SUPPORTED_COLUMNS]
    if unsupported:
        raise KeyError(f"mapper cannot produce columns: {unsupported}")
    missing = missing_answers(form, columns)
    if missing:
        raise MissingAnswersError(missing)
    codes = form_to_codes(form)
    return pd.DataFrame([[codes[c] for c in columns]], columns=list(columns), dtype="float64")


# ---------- inverse: BRFSS row -> form (used by round-trip tests) ----------

def _is_code(v: float, lo: float, hi: float) -> bool:
    return not np.isnan(v) and lo <= v <= hi and float(v).is_integer()


def _count_from_code(v: float, hi: int) -> int | str:
    if v == 88:
        return 0
    return int(v) if _is_code(v, 1, hi) else "unknown"


def form_from_brfss_row(row: Mapping[str, float]) -> dict:
    """Form answers that reproduce the decoded value of every supported column in `row`.

    Codes that decode to NaN (missing, refused, blank, unexpected) become "unknown".
    Raises NotRepresentableError for valid values outside the form's ranges, including
    values the plausibility rules reject (the form refuses them, so no answer reproduces them).
    """
    v = {c: float(row[c]) if row.get(c) is not None else np.nan for c in SUPPORTED_COLUMNS}
    form: dict = {}

    if not _is_code(v["_AGE80"], 18, 80):
        raise NotRepresentableError(f"_AGE80={v['_AGE80']}")
    form["age"] = int(v["_AGE80"])

    for field, (col, options) in CATEGORICAL.items():
        reverse = {code: name for name, code in options.items()}
        code = v[col]
        if code in reverse:
            form[field] = reverse[code]
        elif field == "sex":
            raise NotRepresentableError(f"SEXVAR={code}")
        else:
            form[field] = "unknown"

    for field, col in DAY_COUNTS.items():
        form[field] = _count_from_code(v[col], 30)

    w = v["WEIGHT2"]
    if _is_code(w, 50, 776):
        if not WEIGHT_RANGE["lb"][0] <= w <= WEIGHT_RANGE["lb"][1]:
            raise NotRepresentableError(f"WEIGHT2={w}")
        form.update(weight_unit="lb", weight=w)
        kg = w * LB_TO_KG
    elif _is_code(w, 9023, 9352):
        form.update(weight_unit="kg", weight=w - 9000)
        kg = w - 9000
    else:
        form["weight_unit"] = "unknown"
        kg = None

    h = v["HEIGHT3"]
    if _is_code(h, 200, 711) and h % 100 < 12:
        ft, inch = int(h // 100), int(h % 100)
        lo, hi = HEIGHT_TOTAL_IN_RANGE
        if not lo <= ft * 12 + inch <= hi:
            raise NotRepresentableError(f"HEIGHT3={h}")
        form.update(height_unit="ft_in", height_ft=ft, height_in=inch)
        cm = ft * 30.48 + inch * 2.54
    elif _is_code(h, 9061, 9998):
        if not HEIGHT_CM_RANGE[0] <= h - 9000 <= HEIGHT_CM_RANGE[1]:
            raise NotRepresentableError(f"HEIGHT3={h}")
        form.update(height_unit="cm", height_cm=h - 9000)
        cm = h - 9000
    else:
        form["height_unit"] = "unknown"
        cm = None
    if kg is not None and cm is not None and not BMI_RANGE[0] <= kg / (cm / 100) ** 2 < BMI_RANGE[1]:
        raise NotRepresentableError(f"BMI from WEIGHT2={w}, HEIGHT3={h}")

    a = v["ALCDAY4"]
    if _is_code(a, 101, 107):
        form.update(alcohol_frequency="per_week", alcohol_days=int(a - 100))
    elif _is_code(a, 201, 230):
        form.update(alcohol_frequency="per_month", alcohol_days=int(a - 200))
    else:
        form["alcohol_frequency"] = "none" if a == 888 else "unknown"
    if form["alcohol_frequency"] in DRINKING:
        for (field, col), hi in zip(DRINK_COUNTS.items(), (DRINKS_MAX, BINGE_MAX)):
            value = _count_from_code(v[col], 76)
            if value != "unknown" and value > hi:
                raise NotRepresentableError(f"{col}={v[col]}")
            form[field] = value
        if form["drinks_per_occasion"] == 0:
            raise NotRepresentableError("AVEDRNK4 = none although ALCDAY4 reports drinking days")
    elif any(not np.isnan(v[col]) for col in DRINK_COUNTS.values()):
        raise NotRepresentableError("drink counts present although ALCDAY4 skips them")

    return form
