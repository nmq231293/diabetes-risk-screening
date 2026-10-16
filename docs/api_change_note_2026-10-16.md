# API change note (2026-10-16, from the main chat)

For the API chat. The main chat changed API code so that the form follows the Day 2 plausibility rules.
**Not yet logged in docs/decision_log.md**: the API chat should review these changes and write the entry.

## Why

The model pipeline (`RiskFeatureBuilder`) applies plausibility rules from `configs/base.yaml` (`plausibility`):
height 91-244 cm, weight 23-363 kg, BMI in [12, 100), AVEDRNK4 0-30, DRNK3GE5 0-30, and a drinker
reporting 0 drinks per drinking day -> AVEDRNK4 NaN. A value that breaks a rule silently becomes NaN and is
then imputed, so a typo (for example 23 kg at 200 cm) would still return a normal-looking probability.
The API now rejects such input with 422 instead.

## What changed

`src/diabetes_risk/api/schemas.py`
- Reads the rules from `load_config()["plausibility"]` (single source of truth; no copied numbers).
- `drinks_per_occasion`: 0-30 (was 0-76). `binge_occasions`: 0-30 (was 0-76).
- `drinks_per_occasion = 0` is rejected when `alcohol_frequency` is `per_week` or `per_month`.
- `WEIGHT_RANGE["lb"]` lower bound 51 (was 50): 50 lb = 22.7 kg, below the 23 kg limit. kg range and
  height ranges were already inside the rules (unchanged).
- New `model_validator` `_check_bmi`: computes BMI from the rounded height and weight exactly as the
  pipeline will (new helper `form_bmi`) and rejects BMI outside [12, 100). Skipped when either value is
  missing or "unknown". The error has `loc: ["body"]` and a message containing "BMI".

`src/diabetes_risk/api/mapper.py` (`form_from_brfss_row`, used by round-trip tests)
- Raises `NotRepresentableError` for rows the form can no longer reproduce: weight code 50 lb, BMI outside
  [12, 100), AVEDRNK4 > 30, DRNK3GE5 > 30, AVEDRNK4 = 88 (none) for a drinker. The Day 5 round-trip test
  already skips such rows.

`frontend/index.html`
- `drinks_per_occasion` input min 1, max 30; `binge_occasions` max 30 (were 0/76). The server is still the
  authority; `app.js` shows the 422 messages as before (BMI error has no field, so it shows at form level).

Tests
- `tests/test_api_mapper.py`: weight 50 lb now invalid (51 valid); alcohol examples moved inside 0-30;
  new tests: implausible BMI rejected, drinks/binge > 30 and drinker-with-0-drinks rejected, form ranges
  stay inside the config rules, every accepted edge value passes the pipeline rules without becoming NaN,
  implausible BRFSS rows are not representable. Synthetic row generator draws AVEDRNK4 from 1-30; the inverse
  test skips rows with an implausible BMI (at least 80% must remain).
- `tests/test_api_service.py`: `/predict` returns 422 for BMI 5.8 and for 31 drinks per day.
- Full suite in Claude's sandbox: 361 passed, 1 skipped.

## To check in the API chat
- Wording of the two new error messages in the UI.
- Rebuild the Docker image (`docker compose up --build`): schemas.py now reads `configs/base.yaml`
  at import time (the Dockerfile already copies `configs/`).
- Write the decision_log entry.
