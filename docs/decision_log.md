## 2026-10-11: Ingestion column check
- Codebook USCODE24_LLCP_082125.HTML lists 297 variables; the XPT has 301 columns; 457,670 rows match.
- 5 columns are in the XPT but not in the codebook (HPVDSHT, ICFQSTVR, RCSGEND1, RCSXBRTH, USEMRJN4); 1 codebook variable (RCSBORG1) is not in the XPT.
- The earlier figure of 345 variables is not supported by either source.
- Decision: validate row count and required columns instead of a fixed column count.
## 2026-10-11: Variable audit decisions
- Source: docs/variable_audit.csv (group, decision, coverage, reason per column) built from the codebook.
- Group C = 10 variables whose skip logic depends on DIABETE4 (DIABAGE4, DIABTYPE, INSULIN1, CHKHEMO3, EYEEXAM1, DIABEYE1, DIABEDU1, FEETSORE, PDIABTS1, PREDIAB2). PREDIAB2 and PDIABTS1 are blank iff DIABETE4=1 and PREDIAB2 is forced to 1 when DIABETE4=4, so their missingness encodes the label.
- 32 variables marked `use`; BMI is computed from WEIGHT2/HEIGHT3 and cross-checked against _BMI5. Group B (comorbidities) is used but ablated in Day 3.
- Group M (optional modules, 25-44% coverage) stays out of the model; kept for later experiments.
- Race, ethnicity and sexual orientation are evaluation-only (D7); _AGEG5YR and _INCOMG1 are used for subgroup bands only.
- Review flags were resolved by Claude at the user's request; any row can be overruled.

## 2026-10-11: Baseline change
- The 2024 file has no hypertension or cholesterol variable, so the Day 4 baseline "LR age+BMI+HTN" becomes "LR age+BMI+sex" (LR = Logistic Regression).

## 2026-10-11: SEQNO is not a unique key
- Observed on the interim Parquet: 457,670 rows but only 43,913 distinct SEQNO (and 43,913 distinct _PSU); the codebook does not say SEQNO is unique.
- Rows sharing a SEQNO differ in _STATE and in every other column checked (0 fully identical rows in a sample of 10,600), so SEQNO appears to restart within each state.
- Decision: row identity is (_STATE, SEQNO), configured as `id_columns`; the split stops if that pair repeats. Splits use `row_id` (position in the interim Parquet) as the join key. SEQNO and _PSU are never features.

## 2026-10-11: Missing-code map moved before EDA
- configs/missing_codes.yaml (generated from the codebook value labels) decodes the 44 use/crosscheck/eval_only variables: "Don't know"/"Refused"/"Missing" codes -> NaN, 88 "None" -> 0, RMVTETH4 8 "None" -> 0, weight to kg, height to cm, ALCDAY4 to days per 30, AVEDRNK4/DRNK3GE5 blank for non-drinkers (ALCDAY4 = 888) -> 0.
- Decoding is stateless and uses no label, so running it before EDA does not break the split protocol. EDA reads TRAIN only.
- Unexpected codes (outside valid, zero and missing codes) become NaN and are counted per column in eda_train.json (`flags.unexpected_codes`).
