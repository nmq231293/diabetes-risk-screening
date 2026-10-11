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
