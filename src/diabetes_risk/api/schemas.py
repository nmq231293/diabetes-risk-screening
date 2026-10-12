"""Request and response models for the screening API (human-friendly fields)."""
from __future__ import annotations

import math
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

Unknown = Literal["unknown"]
YesNo = Literal["yes", "no", "unknown"]
DayCount = Annotated[int, Field(ge=0, le=30)]
DrinkCount = Annotated[int, Field(ge=0, le=76)]

# Codable ranges from the BRFSS 2024 codebook (WEIGHT2, HEIGHT3, HTIN4, HTM4).
WEIGHT_RANGE = {"kg": (23, 352), "lb": (50, 776)}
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
    drinks_per_occasion: Optional[DrinkCount | Unknown] = Field(default=None, validate_default=True)
    binge_occasions: Optional[DrinkCount | Unknown] = Field(default=None, validate_default=True)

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
        return v


class RiskBandOut(BaseModel):
    """A probability interval with a display name; intervals are [min_prob, max_prob)."""

    name: str
    min_prob: float
    max_prob: float


class PredictionResponse(BaseModel):
    """Calibrated probability plus the band and thresholds taken from metadata.json."""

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
    warnings: list[str] = []
    disclaimer: str = DISCLAIMER
