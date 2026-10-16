"""Tests for the form schema and the form -> BRFSS code mapper (no model, no BRFSS data)."""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from diabetes_risk.api.mapper import (
    SUPPORTED_COLUMNS,
    MissingAnswersError,
    NotRepresentableError,
    form_from_brfss_row,
    form_to_codes,
    to_brfss_row,
)
from diabetes_risk.api.schemas import (
    BINGE_MAX,
    DRINKS_MAX,
    HEIGHT_CM_RANGE,
    HEIGHT_TOTAL_IN_RANGE,
    LB_TO_KG,
    WEIGHT_RANGE,
    ScreeningForm,
    form_bmi,
)
from diabetes_risk.config import load_config
from diabetes_risk.preprocessing.cleaning import clean_frame, load_missing_codes

SPEC = load_missing_codes()
FEATURES = load_config()["features"]["use"]

BASE = {"age": 50, "sex": "female"}
YES_NO_FIELDS = {
    "exercise_past_month": "EXERANY2", "heart_attack": "CVDINFR4", "coronary_heart_disease": "CVDCRHD4",
    "stroke": "CVDSTRK3", "asthma": "ASTHMA3", "copd": "CHCCOPD3", "depression": "ADDEPEV3",
    "kidney_disease": "CHCKDNY2", "arthritis": "HAVARTH4", "difficulty_concentrating": "DECIDE",
    "difficulty_walking": "DIFFWALK", "difficulty_dressing": "DIFFDRES", "difficulty_errands": "DIFFALON",
}
# Expected codes written out from the 2024 codebook, independent of the mapper's tables.
OPTION_CODES = [
    ("sex", "male", "SEXVAR", 1), ("sex", "female", "SEXVAR", 2),
    ("general_health", "excellent", "GENHLTH", 1), ("general_health", "very_good", "GENHLTH", 2),
    ("general_health", "good", "GENHLTH", 3), ("general_health", "fair", "GENHLTH", 4),
    ("general_health", "poor", "GENHLTH", 5), ("general_health", "unknown", "GENHLTH", 7),
    ("teeth_removed", "1_to_5", "RMVTETH4", 1), ("teeth_removed", "6_or_more", "RMVTETH4", 2),
    ("teeth_removed", "all", "RMVTETH4", 3), ("teeth_removed", "none", "RMVTETH4", 8),
    ("teeth_removed", "unknown", "RMVTETH4", 7),
    ("marital_status", "married", "MARITAL", 1), ("marital_status", "divorced", "MARITAL", 2),
    ("marital_status", "widowed", "MARITAL", 3), ("marital_status", "separated", "MARITAL", 4),
    ("marital_status", "never_married", "MARITAL", 5), ("marital_status", "unmarried_couple", "MARITAL", 6),
    ("marital_status", "unknown", "MARITAL", 9),
    ("education", "never_attended", "EDUCA", 1), ("education", "elementary", "EDUCA", 2),
    ("education", "some_high_school", "EDUCA", 3), ("education", "high_school_graduate", "EDUCA", 4),
    ("education", "some_college", "EDUCA", 5), ("education", "college_graduate", "EDUCA", 6),
    ("education", "unknown", "EDUCA", 9),
    ("home_ownership", "own", "RENTHOM1", 1), ("home_ownership", "rent", "RENTHOM1", 2),
    ("home_ownership", "other", "RENTHOM1", 3), ("home_ownership", "unknown", "RENTHOM1", 7),
    ("employment", "employed", "EMPLOY1", 1), ("employment", "self_employed", "EMPLOY1", 2),
    ("employment", "out_of_work_1y_plus", "EMPLOY1", 3), ("employment", "out_of_work_under_1y", "EMPLOY1", 4),
    ("employment", "homemaker", "EMPLOY1", 5), ("employment", "student", "EMPLOY1", 6),
    ("employment", "retired", "EMPLOY1", 7), ("employment", "unable_to_work", "EMPLOY1", 8),
    ("employment", "unknown", "EMPLOY1", 9),
    ("income", "under_10k", "INCOME3", 1), ("income", "10k_15k", "INCOME3", 2),
    ("income", "15k_20k", "INCOME3", 3), ("income", "20k_25k", "INCOME3", 4),
    ("income", "25k_35k", "INCOME3", 5), ("income", "35k_50k", "INCOME3", 6),
    ("income", "50k_75k", "INCOME3", 7), ("income", "75k_100k", "INCOME3", 8),
    ("income", "100k_150k", "INCOME3", 9), ("income", "150k_200k", "INCOME3", 10),
    ("income", "200k_plus", "INCOME3", 11), ("income", "unknown", "INCOME3", 77),
    ("smoking_status", "current_every_day", "_SMOKER3", 1), ("smoking_status", "current_some_days", "_SMOKER3", 2),
    ("smoking_status", "former", "_SMOKER3", 3), ("smoking_status", "never", "_SMOKER3", 4),
    ("smoking_status", "unknown", "_SMOKER3", 9),
    ("smokeless_tobacco", "every_day", "USENOW3", 1), ("smokeless_tobacco", "some_days", "USENOW3", 2),
    ("smokeless_tobacco", "not_at_all", "USENOW3", 3), ("smokeless_tobacco", "unknown", "USENOW3", 7),
    ("e_cigarettes", "never", "ECIGNOW3", 1), ("e_cigarettes", "every_day", "ECIGNOW3", 2),
    ("e_cigarettes", "some_days", "ECIGNOW3", 3), ("e_cigarettes", "former", "ECIGNOW3", 4),
    ("e_cigarettes", "unknown", "ECIGNOW3", 7),
] + [(f, opt, col, code) for f, col in YES_NO_FIELDS.items()
     for opt, code in (("yes", 1), ("no", 2), ("unknown", 7))]


def codes(**answers) -> dict:
    return form_to_codes(ScreeningForm(**{**BASE, **answers}))


def full_form(**overrides) -> ScreeningForm:
    """Every field answered (mostly 'unknown'), so any feature list can be built."""
    answers = {f: "unknown" for f, *_ in OPTION_CODES if f != "sex"}
    answers.update(physical_unwell_days=3, mental_unwell_days=0, weight_unit="kg", weight=80,
                   height_unit="cm", height_cm=170, alcohol_frequency="none")
    return ScreeningForm(**{**BASE, **answers, **overrides})


@pytest.mark.parametrize("field,option,column,code", OPTION_CODES)
def test_each_option_maps_to_codebook_code(field, option, column, code):
    assert codes(**{field: option})[column] == code


@pytest.mark.parametrize("field,option,column,code", OPTION_CODES)
def test_mapped_codes_are_known_to_missing_codes_yaml(field, option, column, code):
    rule = SPEC[column]
    allowed = set(rule["valid"]) | set(rule.get("missing", [])) | {int(k) for k in rule.get("recode", {})}
    assert code in allowed


@pytest.mark.parametrize("age,expected", [(18, 18), (45, 45), (80, 80), (95, 80)])
def test_age_is_top_coded_at_80(age, expected):
    assert codes(age=age)["_AGE80"] == expected


@pytest.mark.parametrize("answers", [
    {"age": 17}, {"age": 121}, {"sex": "unknown"}, {"sex": "other"},
    {"general_health": "great"}, {"smoking_status": "yes"}, {"income": "40000"},
    {"favourite_colour": "blue"},  # unknown fields are rejected, not ignored
])
def test_out_of_domain_values_are_rejected(answers):
    with pytest.raises(ValidationError):
        ScreeningForm(**{**BASE, **answers})


@pytest.mark.parametrize("answers,expected", [
    ({"weight_unit": "kg", "weight": 80}, 9080),
    ({"weight_unit": "kg", "weight": 80.2}, 9081),  # codebook: round fractions up
    ({"weight_unit": "kg", "weight": 23}, 9023),
    ({"weight_unit": "kg", "weight": 352}, 9352),
    ({"weight_unit": "lb", "weight": 176}, 176),
    ({"weight_unit": "lb", "weight": 175.4}, 176),
    ({"weight_unit": "lb", "weight": 51}, 51),  # 50 lb = 22.7 kg is below the plausibility limit
    ({"weight_unit": "unknown"}, 7777),
])
def test_weight_codes(answers, expected):
    assert codes(**answers)["WEIGHT2"] == expected


@pytest.mark.parametrize("answers", [
    {"weight_unit": "kg", "weight": 22}, {"weight_unit": "kg", "weight": 352.5},
    {"weight_unit": "lb", "weight": 50}, {"weight_unit": "lb", "weight": 777},
    {"weight_unit": "kg"}, {"weight": 80}, {"weight_unit": "unknown", "weight": 80},
    {"weight_unit": "stone", "weight": 12},
])
def test_invalid_weight_is_rejected(answers):
    with pytest.raises(ValidationError):
        ScreeningForm(**{**BASE, **answers})


@pytest.mark.parametrize("answers,expected", [
    ({"height_unit": "cm", "height_cm": 170}, 9170),
    ({"height_unit": "cm", "height_cm": 170.9}, 9170),  # codebook: round fractions down
    ({"height_unit": "cm", "height_cm": 91}, 9091),
    ({"height_unit": "ft_in", "height_ft": 5, "height_in": 10}, 510),
    ({"height_unit": "ft_in", "height_ft": 5, "height_in": 10.7}, 510),
    ({"height_unit": "ft_in", "height_ft": 3, "height_in": 0}, 300),
    ({"height_unit": "ft_in", "height_ft": 7, "height_in": 11}, 711),
    ({"height_unit": "unknown"}, 7777),
])
def test_height_codes(answers, expected):
    assert codes(**answers)["HEIGHT3"] == expected


@pytest.mark.parametrize("answers", [
    {"height_unit": "cm", "height_cm": 90}, {"height_unit": "cm", "height_cm": 245},
    {"height_unit": "ft_in", "height_ft": 2, "height_in": 11}, {"height_unit": "ft_in", "height_ft": 8, "height_in": 0},
    {"height_unit": "ft_in", "height_ft": 5, "height_in": 12}, {"height_unit": "ft_in", "height_ft": 5},
    {"height_unit": "cm", "height_ft": 5, "height_in": 10}, {"height_cm": 170},
])
def test_invalid_height_is_rejected(answers):
    with pytest.raises(ValidationError):
        ScreeningForm(**{**BASE, **answers})


@pytest.mark.parametrize("field,column", [("physical_unwell_days", "PHYSHLTH"), ("mental_unwell_days", "MENTHLTH")])
@pytest.mark.parametrize("value,expected", [(0, 88), (1, 1), (30, 30), ("unknown", 77)])
def test_day_counts(field, column, value, expected):
    assert codes(**{field: value})[column] == expected


@pytest.mark.parametrize("value", [-1, 31, "none", 2.5])
def test_invalid_day_counts_are_rejected(value):
    with pytest.raises(ValidationError):
        ScreeningForm(**{**BASE, "physical_unwell_days": value})


@pytest.mark.parametrize("answers,alc,drinks,binge", [
    ({"alcohol_frequency": "none"}, 888, None, None),
    ({"alcohol_frequency": "unknown"}, 777, None, None),
    ({"alcohol_frequency": "per_week", "alcohol_days": 3, "drinks_per_occasion": 2, "binge_occasions": 0}, 103, 2, 88),
    ({"alcohol_frequency": "per_week", "alcohol_days": 7, "drinks_per_occasion": "unknown",
      "binge_occasions": "unknown"}, 107, 77, 77),
    ({"alcohol_frequency": "per_month", "alcohol_days": 1, "drinks_per_occasion": 1, "binge_occasions": 30}, 201, 1, 30),
    ({"alcohol_frequency": "per_month", "alcohol_days": 30, "drinks_per_occasion": 30, "binge_occasions": 4}, 230, 30, 4),
])
def test_alcohol_codes_follow_brfss_skip_pattern(answers, alc, drinks, binge):
    c = codes(**answers)
    assert c["ALCDAY4"] == alc
    for col, expected in (("AVEDRNK4", drinks), ("DRNK3GE5", binge)):
        assert np.isnan(c[col]) if expected is None else c[col] == expected


@pytest.mark.parametrize("answers", [
    {"alcohol_frequency": "per_week", "alcohol_days": 8},
    {"alcohol_frequency": "per_week", "alcohol_days": 0},
    {"alcohol_frequency": "per_month", "alcohol_days": 31},
    {"alcohol_frequency": "per_month"},
    {"alcohol_frequency": "none", "alcohol_days": 3},
    {"alcohol_frequency": "none", "drinks_per_occasion": 2},
    {"alcohol_frequency": "unknown", "binge_occasions": 1},
    {"drinks_per_occasion": 2},
    {"alcohol_frequency": "per_week", "alcohol_days": 2, "drinks_per_occasion": 77},
    {"alcohol_frequency": "per_week", "alcohol_days": 2, "drinks_per_occasion": 31},  # plausibility: <= 30
    {"alcohol_frequency": "per_week", "alcohol_days": 2, "binge_occasions": 31},
    {"alcohol_frequency": "per_week", "alcohol_days": 2, "drinks_per_occasion": 0},  # drinker with 0 drinks
])
def test_invalid_alcohol_answers_are_rejected(answers):
    with pytest.raises(ValidationError):
        ScreeningForm(**{**BASE, **answers})


def test_row_has_requested_columns_in_order_as_float():
    cols = list(reversed(FEATURES))
    row = to_brfss_row(full_form(), cols)
    assert list(row.columns) == cols and row.shape == (1, len(cols))
    assert (row.dtypes == "float64").all()


def test_mapper_covers_every_model_feature():
    assert set(FEATURES) <= SUPPORTED_COLUMNS


def test_missing_answers_are_listed():
    form = ScreeningForm(**BASE, general_health="good")
    with pytest.raises(MissingAnswersError) as err:
        to_brfss_row(form, ["SEXVAR", "GENHLTH", "CVDINFR4", "WEIGHT2"])
    assert err.value.fields == ["heart_attack", "weight_unit"]


def test_only_columns_in_use_need_answers():
    row = to_brfss_row(ScreeningForm(**BASE, stroke="no"), ["_AGE80", "SEXVAR", "CVDSTRK3"])
    assert row.iloc[0].tolist() == [50, 2, 2]


def test_drink_counts_required_only_for_drinkers():
    cols = ["ALCDAY4", "AVEDRNK4", "DRNK3GE5"]
    assert np.isnan(to_brfss_row(ScreeningForm(**BASE, alcohol_frequency="none"), cols)["AVEDRNK4"].iloc[0])
    drinker = ScreeningForm(**BASE, alcohol_frequency="per_week", alcohol_days=2)
    with pytest.raises(MissingAnswersError) as err:
        to_brfss_row(drinker, cols)
    assert err.value.fields == ["drinks_per_occasion", "binge_occasions"]


def test_unsupported_column_is_an_error():
    with pytest.raises(KeyError):
        to_brfss_row(full_form(), ["SEXVAR", "DIABETE4"])


def test_mapped_row_decodes_to_the_values_the_user_entered():
    form = full_form(weight_unit="lb", weight=176, height_unit="ft_in", height_cm=None, height_ft=5, height_in=10,
                     teeth_removed="none", physical_unwell_days=0, general_health="unknown")
    clean, _ = clean_frame(to_brfss_row(form, FEATURES), SPEC)
    r = clean.iloc[0]
    assert r["WEIGHT2"] == pytest.approx(79.83, abs=0.01)
    assert r["HEIGHT3"] == pytest.approx(177.8, abs=0.01)
    assert r["RMVTETH4"] == 0 and r["PHYSHLTH"] == 0
    assert r["AVEDRNK4"] == 0 and r["DRNK3GE5"] == 0  # non-drinker skip -> 0
    assert np.isnan(r["GENHLTH"])


# ---------- inverse mapping on SYNTHETIC rows (never real BRFSS data) ----------

def make_synthetic_brfss_rows(n: int, seed: int = 0) -> pd.DataFrame:
    """Random BRFSS-coded rows (valid, missing, blank and unexpected codes) for tests only."""
    rng = np.random.default_rng(seed)

    def pick(valid, missing=(), unexpected=()):
        r = rng.random()
        if r < 0.03:
            return np.nan
        if r < 0.08 and len(missing):
            return float(rng.choice(missing))
        if r < 0.10 and len(unexpected):
            return float(rng.choice(unexpected))
        return float(rng.choice(valid))

    rows = []
    for _ in range(n):
        row = {}
        for col, rule in SPEC.items():
            if col not in SUPPORTED_COLUMNS:
                continue
            kind, missing = rule["kind"], rule.get("missing", [])
            if kind == "categorical":
                valid = list(rule["valid"]) + [int(k) for k in rule.get("recode", {})]
                row[col] = pick(valid, missing, [max(valid + missing) + 1])
            elif kind == "count":
                lo, hi = rule["range"]
                if col == "AVEDRNK4":  # plausible drinker answers only: 1-30, no "none"
                    row[col] = pick(list(range(1, 31)), missing, [hi + 3])
                else:
                    row[col] = pick(list(range(lo, min(hi, 30) + 1)) + rule["zero"] * 20, missing, [hi + 3])
            elif kind == "numeric":
                row[col] = float(rng.integers(18, 81))
            elif kind == "weight_kg":
                row[col] = pick(list(range(90, 400)) + list(range(9040, 9200)), missing, [20])
            elif kind == "height_cm":
                imperial = [ft * 100 + i for ft in range(4, 7) for i in range(12)]
                row[col] = pick(imperial + list(range(9140, 9210)), missing, [515])
            elif kind == "alcohol_days":
                row[col] = pick(list(range(101, 108)) + list(range(201, 231)) + [888] * 30, missing, [250])
        row["SEXVAR"] = float(rng.integers(1, 3))  # SEXVAR has no missing code
        if row["ALCDAY4"] not in range(101, 108) and row["ALCDAY4"] not in range(201, 231):
            row["AVEDRNK4"] = row["DRNK3GE5"] = np.nan  # BRFSS skip pattern
        rows.append(row)
    return pd.DataFrame(rows, dtype="float64")


def test_inverse_mapping_reproduces_decoded_values():
    raw = make_synthetic_brfss_rows(400, seed=1)[FEATURES]
    forms, keep = [], []
    for i, r in enumerate(raw.to_dict("records")):
        try:
            forms.append(ScreeningForm.model_validate(form_from_brfss_row(r)))
            keep.append(i)
        except NotRepresentableError:
            continue  # implausible height/weight combination (BMI rule)
    assert len(keep) >= 0.8 * len(raw)
    raw = raw.iloc[keep].reset_index(drop=True)
    rebuilt = pd.concat([to_brfss_row(f, FEATURES) for f in forms], ignore_index=True)
    expected, _ = clean_frame(raw, SPEC)
    got, _ = clean_frame(rebuilt, SPEC)
    pd.testing.assert_frame_equal(got, expected)


@pytest.mark.parametrize("col,value", [("HEIGHT3", 9070), ("HEIGHT3", 211), ("_AGE80", np.nan), ("SEXVAR", 7)])
def test_values_outside_form_ranges_are_not_representable(col, value):
    row = make_synthetic_brfss_rows(1, seed=2).iloc[0].to_dict()
    row[col] = value
    with pytest.raises(NotRepresentableError):
        form_from_brfss_row(row)


@pytest.mark.parametrize("codes_", [
    {"WEIGHT2": 50},                                   # 22.7 kg
    {"WEIGHT2": 9300, "HEIGHT3": 9150},                # 300 kg at 150 cm -> BMI 133
    {"ALCDAY4": 105, "AVEDRNK4": 45},                  # 45 drinks per drinking day
    {"ALCDAY4": 105, "AVEDRNK4": 3, "DRNK3GE5": 40},   # 40 binge occasions
    {"ALCDAY4": 105, "AVEDRNK4": 88},                  # drinker reporting no drinks
])
def test_implausible_rows_are_not_representable(codes_):
    row = make_synthetic_brfss_rows(1, seed=2).iloc[0].to_dict()
    row.update(WEIGHT2=9080, HEIGHT3=9170, ALCDAY4=888, AVEDRNK4=np.nan, DRNK3GE5=np.nan)
    row.update(codes_)
    if row["ALCDAY4"] == 105 and np.isnan(row["DRNK3GE5"]):
        row["DRNK3GE5"] = 1
    with pytest.raises(NotRepresentableError):
        form_from_brfss_row(row)


# ---------- plausibility rules (shared with the model pipeline) ----------

@pytest.mark.parametrize("answers", [
    {"weight_unit": "kg", "weight": 23, "height_unit": "cm", "height_cm": 200},     # BMI 5.8
    {"weight_unit": "kg", "weight": 352, "height_unit": "cm", "height_cm": 150},    # BMI 156
    {"weight_unit": "lb", "weight": 60, "height_unit": "ft_in", "height_ft": 7, "height_in": 0},
])
def test_implausible_bmi_is_rejected(answers):
    with pytest.raises(ValidationError, match="BMI"):
        ScreeningForm(**{**BASE, **answers})


def test_plausible_bmi_edges_are_accepted():
    assert form_bmi(ScreeningForm(**BASE, weight_unit="kg", weight=80, height_unit="cm", height_cm=170)) == \
        pytest.approx(27.68, abs=0.01)
    assert form_bmi(ScreeningForm(**BASE, weight_unit="kg", weight=80)) is None  # no height -> no check


def test_form_ranges_stay_inside_the_pipeline_plausibility_rules():
    rules = load_config()["plausibility"]["ranges"]
    w_lo, w_hi = rules["WEIGHT2"]
    h_lo, h_hi = rules["HEIGHT3"]
    assert w_lo <= WEIGHT_RANGE["kg"][0] and WEIGHT_RANGE["kg"][1] <= w_hi
    assert w_lo <= WEIGHT_RANGE["lb"][0] * LB_TO_KG and WEIGHT_RANGE["lb"][1] * LB_TO_KG <= w_hi
    assert w_lo > (WEIGHT_RANGE["lb"][0] - 1) * LB_TO_KG  # the lowest pound value is not stricter than needed
    assert h_lo <= HEIGHT_CM_RANGE[0] and HEIGHT_CM_RANGE[1] <= h_hi
    assert h_lo <= HEIGHT_TOTAL_IN_RANGE[0] * 2.54 and HEIGHT_TOTAL_IN_RANGE[1] * 2.54 <= h_hi
    assert DRINKS_MAX == rules["AVEDRNK4"][1] and BINGE_MAX == rules["DRNK3GE5"][1]


def test_accepted_form_never_produces_nan_from_plausibility_rules():
    """Every value the form accepts survives the pipeline's plausibility rules unchanged."""
    from diabetes_risk.features.builder import build_features
    from diabetes_risk.modeling.pipelines import make_feature_builder

    b = make_feature_builder()
    forms = [
        full_form(weight_unit="lb", weight=51, height_unit="ft_in", height_cm=None, height_ft=4, height_in=6),
        full_form(weight_unit="kg", weight=352, height_unit="cm", height_cm=244),
        full_form(alcohol_frequency="per_week", alcohol_days=7, drinks_per_occasion=30, binge_occasions=30),
    ]
    rows = pd.concat([to_brfss_row(f, FEATURES) for f in forms], ignore_index=True)
    _, report = build_features(rows, b.spec, b.feature_types, b.plausibility, comorbidities=b.comorbidities)
    assert all(n == 0 for n in report["plausibility"].values()), report["plausibility"]
