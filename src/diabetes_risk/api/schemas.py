"""Request and response models for the screening API (human-friendly fields)."""
from __future__ import annotations

import math
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from diabetes_risk.config import load_config
from diabetes_risk.preprocessing.cleaning import LB_TO_KG

Unknown = Literal["unknown"]
YesNo = Literal["yes", "no", "unknown"]
DayCount = Annotated[int, Field(ge=0, le=30)]

# Plausibility rules shared with the model pipeline (configs/base.yaml `plausibility`).
# A value the pipeline would turn into NaN is rejected here (422) instead of silently imputed.
PLAUSIBILITY = load_config()["plausibility"]
DRINKS_MAX = int(PLAUSIBILITY["ranges"]["AVEDRNK4"][1])
BINGE_MAX = int(PLAUSIBILITY["ranges"]["DRNK3GE5"][1])
BMI_RANGE = tuple(PLAUSIBILITY["bmi"])  # [low, high)
DrinksPerDay = Annotated[int, Field(ge=0, le=DRINKS_MAX)]
BingeCount = Annotated[int, Field(ge=0, le=BINGE_MAX)]

# Codebook codable ranges (WEIGHT2, HEIGHT3) narrowed to the plausibility rules:
# 50 lb = 22.7 kg is below the 23 kg limit, so the lowest accepted pound value is 51.
WEIGHT_RANGE = {"kg": (23, 352), "lb": (51, 776)}
HEIGHT_CM_RANGE = (91, 244)
HEIGHT_FT_RANGE = (3, 7)
HEIGHT_TOTAL_IN_RANGE = (36, 95)
ALCOHOL_DAYS_RANGE = {"per_week": (1, 7), "per_month": (1, 30)}

DISCLAIMER = (
    "Technical demo, not a medical device. The estimate comes from a model trained on a "
    "self-reported US survey (CDC BRFSS 2024) and cannot diagnose or rule out diabetes. "
    "Talk to a clinician about testing."
)


def round_weight(value: float) -> int:
    """BRFSS records weight with fractions rounded up."""
    return math.ceil(round(value, 6))


def round_height(value: float) -> int:
    """BRFSS records height with fractions rounded down."""
    return math.floor(round(value, 6))


def _in_range(value: int, bounds: tuple[int, int], what: str) -> None:
    lo, hi = bounds
    if not lo <= value <= hi:
        raise ValueError(f"{what} must be between {lo} and {hi}")


class ScreeningForm(BaseModel):
    """One person's answers. Fields not used by the loaded model may be omitted."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=120, description="Age in years (values above 80 are top-coded to 80)")
    sex: Literal["female", "male"]

    weight_unit: Optional[Literal["kg", "lb", "unknown"]] = None
    weight: Optional[float] = Field(default=None, gt=0, validate_default=True)
    height_unit: Optional[Literal["cm", "ft_in", "unknown"]] = None
    height_cm: Optional[float] = Field(default=None, gt=0, validate_default=True)
    height_ft: Optional[int] = Field(default=None, validate_default=True)
    height_in: Optional[float] = Field(default=None, ge=0, lt=12, validate_default=True)

    general_health: Optional[Literal["excellent", "very_good", "good", "fair", "poor", "unknown"]] = None
    physical_unwell_days: Optional[DayCount | Unknown] = None
    mental_unwell_days: Optional[DayCount | Unknown] = None
    exercise_past_month: Optional[YesNo] = None
    teeth_removed: Optional[Literal["none", "1_to_5", "6_or_more", "all", "unknown"]] = None

    heart_attack: Optional[YesNo] = None
    coronary_heart_disease: Optional[YesNo] = None
    stroke: Optional[YesNo] = None
    asthma: Optional[YesNo] = None
    copd: Optional[YesNo] = None
    depression: Optional[YesNo] = None
    kidney_disease: Optional[YesNo] = None
    arthritis: Optional[YesNo] = None

    marital_status: Optional[Literal[
        "married", "divorced", "widowed", "separated", "never_married", "unmarried_couple", "unknown"
    ]] = None
    education: Optional[Literal[
        "never_attended", "elementary", "some_high_school", "high_school_graduate",
        "some_college", "college_graduate", "unknown",
    ]] = None
    home_ownership: Optional[Literal["own", "rent", "other", "unknown"]] = None
    employment: Optional[Literal[
        "employed", "self_employed", "out_of_work_1y_plus", "out_of_work_under_1y",
        "homemaker", "student", "retired", "unable_to_work", "unknown",
    ]] = None
    income: Optional[Literal[
        "under_10k", "10k_15k", "15k_20k", "20k_25k", "25k_35k", "35k_50k", "50k_75k",
        "75k_100k", "100k_150k", "150k_200k", "200k_plus", "unknown",
    ]] = None

    difficulty_concentrating: Optional[YesNo] = None
    difficulty_walking: Optional[YesNo] = None
    difficulty_dressing: Optional[YesNo] = None
    difficulty_errands: Optional[YesNo] = None

    smoking_status: Optional[Literal[
        "current_every_day", "current_some_days", "former", "never", "unknown"
    ]] = None
    smokeless_tobacco: Optional[Literal["every_day", "some_days", "not_at_all", "unknown"]] = None
    e_cigarettes: Optional[Literal["never", "every_day", "some_days", "former", "unknown"]] = None

    alcohol_frequency: Optional[Literal["none", "per_week", "per_month", "unknown"]] = None
    alcohol_days: Optional[int] = Field(default=None, validate_default=True)
    drinks_per_occasion: Optional[DrinksPerDay | Unknown] = Field(default=None, validate_default=True)
    binge_occasions: Optional[BingeCount | Unknown] = Field(default=None, validate_default=True)

    @field_validator("weight")
    @classmethod
    def _check_weight(cls, v: float | None, info: ValidationInfo) -> float | None:
        unit = info.data.get("weight_unit")
        if unit in WEIGHT_RANGE:
            if v is None:
                raise ValueError(f"weight is required when weight_unit is '{unit}'")
            _in_range(round_weight(v), WEIGHT_RANGE[unit], f"weight ({unit})")
        elif v is not None:
            raise ValueError("weight must be empty unless weight_unit is 'kg' or 'lb'")
        return v

    @field_validator("height_cm")
    @classmethod
    def _check_height_cm(cls, v: float | None, info: ValidationInfo) -> float | None:
        if info.data.get("height_unit") == "cm":
            if v is None:
                raise ValueError("height_cm is required when height_unit is 'cm'")
            _in_range(round_height(v), HEIGHT_CM_RANGE, "height_cm")
        elif v is not None:
            raise ValueError("height_cm must be empty unless height_unit is 'cm'")
        return v

    @field_validator("height_ft")
    @classmethod
    def _check_height_ft(cls, v: int | None, info: ValidationInfo) -> int | None:
        if info.data.get("height_unit") == "ft_in":
            if v is None:
                raise ValueError("height_ft is required when height_unit is 'ft_in'")
            _in_range(v, HEIGHT_FT_RANGE, "height_ft")
        elif v is not None:
            raise ValueError("height_ft must be empty unless height_unit is 'ft_in'")
        return v

    @field_validator("height_in")
    @classmethod
    def _check_height_in(cls, v: float | None, info: ValidationInfo) -> float | None:
        if info.data.get("height_unit") == "ft_in":
            if v is None:
                raise ValueError("height_in is required when height_unit is 'ft_in' (use 0)")
            ft = info.data.get("height_ft")
            if ft is not None:
                _in_range(ft * 12 + round_height(v), HEIGHT_TOTAL_IN_RANGE, "total height in inches")
        elif v is not None:
            raise ValueError("height_in must be empty unless height_unit is 'ft_in'")
        return v

    @field_validator("alcohol_days")
    @classmethod
    def _check_alcohol_days(cls, v: int | None, info: ValidationInfo) -> int | None:
        freq = info.data.get("alcohol_frequency")
        if freq in ALCOHOL_DAYS_RANGE:
            if v is None:
                raise ValueError(f"alcohol_days is required when alcohol_frequency is '{freq}'")
            _in_range(v, ALCOHOL_DAYS_RANGE[freq], f"alcohol_days ({freq})")
        elif v is not None:
            raise ValueError("alcohol_days must be empty unless alcohol_frequency is 'per_week' or 'per_month'")
        return v

    @field_validator("drinks_per_occasion", "binge_occasions")
    @classmethod
    def _only_for_drinkers(cls, v: int | str | None, info: ValidationInfo) -> int | str | None:
        # BRFSS skips these questions unless the person drank in the past 30 days.
        if v is not None and info.data.get("alcohol_frequency") not in ALCOHOL_DAYS_RANGE:
            raise ValueError(f"{info.field_name} is only asked when alcohol_frequency is 'per_week' or 'per_month'")
        if info.field_name == "drinks_per_occasion" and v == 0 and PLAUSIBILITY.get("drinker_zero_drinks"):
            raise ValueError("drinks_per_occasion must be at least 1 when you drank on some days "
                             "(choose \"Don't know\" if unsure)")
        return v

    @model_validator(mode="after")
    def _check_bmi(self) -> ScreeningForm:
        bmi = form_bmi(self)
        lo, hi = BMI_RANGE
        if bmi is not None and not lo <= bmi < hi:
            raise ValueError(f"weight and height give a BMI of {bmi:.1f}, outside the plausible range "
                             f"{lo}-{hi}; please check both values")
        return self


def form_bmi(form: ScreeningForm) -> float | None:
    """BMI exactly as the pipeline will compute it from the coded (rounded) height and weight."""
    if form.weight_unit == "kg":
        kg = float(round_weight(form.weight))
    elif form.weight_unit == "lb":
        kg = round_weight(form.weight) * LB_TO_KG
    else:
        return None
    if form.height_unit == "cm":
        cm = float(round_height(form.height_cm))
    elif form.height_unit == "ft_in":
        cm = form.height_ft * 30.48 + round_height(form.height_in) * 2.54
    else:
        return None
    return kg / (cm / 100) ** 2


class RiskBandOut(BaseModel):
    """A probability interval with a display name; intervals are [min_prob, max_prob)."""

    name: str
    min_prob: float
    max_prob: float


class PredictionResponse(BaseModel):
    """Predicted probability plus the band and thresholds taken from metadata.json."""

    probability: float
    risk_band: RiskBandOut
    thresholds: dict[str, float]
    flagged: dict[str, bool] = Field(description="probability >= threshold, per threshold name")
    unknown_answers: list[str]
    model_name: str
    model_version: str
    disclaimer: str = DISCLAIMER


class QuestionUse(BaseModel):
    """Form field that feeds a model column."""

    field: str
    column: str


class ModelInfo(BaseModel):
    """Public model metadata (no performance numbers; those live in metrics_file)."""

    model_name: str
    version: str
    created_at_utc: Optional[str] = None
    calibration: Optional[str] = None
    features: list[str]
    thresholds: dict[str, float]
    risk_bands: list[RiskBandOut]
    metrics_file: Optional[str] = None
    training_data: Optional[dict] = None
    library_versions: dict[str, str] = {}
    runtime_versions: dict[str, str] = {}
    questions: list[QuestionUse]
    evaluation_facts: Optional[dict] = None  # test-set facts from models/display_facts.json
    warnings: list[str] = []
    disclaimer: str = DISCLAIMER
