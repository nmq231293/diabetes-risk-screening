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
- SHA-256 XPT file comparison between local and Google drive returns True
- 

## 2026-10-14: EDA results on train (reports/metrics/eda_train.json, created 2026-10-12T04:44:57Z)

All figures below come from eda_train.json (TRAIN only; test set untouched).

- Train: 362,592 rows, 52,647 positives, prevalence 0.1452 (matches the split manifest).
- BMI cross-check: 328,696 rows have both computed BMI and _BMI5; 100% agree within 0.5 kg/m2, median absolute difference 0.0025. Decision: _BMI5 stays `crosscheck` only; the model computes BMI from WEIGHT2/HEIGHT3 inside the pipeline, so the API only needs height and weight.
- Computed BMI is available for 330,558 rows vs 328,696 for _BMI5 (1,862 more). CDC left _BMI5 blank for these rows for a reason we do not reproduce. Decision: keep our computed BMI and apply our own plausibility rules (Day 2) instead of copying _BMI5 missingness.
- Unexpected codes: HEIGHT3 3 rows, ALCDAY4 1 row, set to NaN. No change needed.
- Missingness vs label: no `use` feature has a gap > 5 percentage points (`flags.missing_gap_by_label` is empty). Largest gaps: PHYSHLTH 2.18% vs 3.55%, RMVTETH4 1.86% vs 3.12%, CVDCRHD4 0.79% vs 1.98% (negatives vs positives). Decision: no missingness-leak signal; missing values are kept (missing category for categorical features, imputation + indicator for numeric features in the linear model) instead of dropping rows.
- INCOME3 is missing for 19.05% of rows (61,670 don't know/refused + 7,392 blank); the positive rate in the missing group (0.1426) is close to the overall prevalence. Decision: keep INCOME3 with "missing" as its own category; do not drop these rows.
- AVEDRNK4 / DRNK3GE5: 160,916 / 160,914 structural skips (non-drinkers) filled with 0, as planned.
- Alcohol days are lower in positives (mean 2.648 vs 4.999 days per 30). Treated as an association only (likely reverse causation, e.g. people with diabetes advised to drink less); no causal claim in the report.
- Strong gradients that the model should reproduce (used later as clinical sanity checks): GENHLTH excellent 3.25% -> poor 36.13%; age band 18-24 1.41% -> 75-79 24.18%, then 19.81% at 80+; kidney disease (CHCKDNY2 yes) 40.66% vs 13.03%. Group B effects are large, so the Day 3 group B ablation stays.
- Sexual orientation variables (SOMALE 95,306 valid, SOFEMALE 102,548 valid) cover only part of the sample; subgroup results on them will be imprecise. Race/ethnicity variables stay evaluation-only (D7).

## 2026-10-14: Day 2 preprocessing decisions

Numbers from reports/metrics/cleaning_funnel_train.json and lr_sanity_train_cv.json (TRAIN only). First produced by Claude on a copy of processed/train.parquet (scikit-learn 1.9.1, pandas 3.0.6), then re-run on Colab via notebooks/02_preprocessing.ipynb (cleaning funnel 2026-10-15T17:41:58Z, LR 2026-10-15T17:44:55Z); the repo files are the Colab versions. The funnel is identical; LR CV means are identical, single fold values differ by at most 0.0002 (library builds), so no conclusion changes.

- Plausibility rules (configs/base.yaml `plausibility`, applied after decoding, violations -> NaN, no rows dropped): height 91-244 cm, weight 23-363 kg, BMI [12, 100), drinks per drinking day 0-30, binge occasions 0-30, drinker reporting 0 drinks per drinking day -> AVEDRNK4 NaN. Anthropometric limits follow the observed range of CDC's own derived variables (_BMI5 present only for BMI 12.05-98.44 in train) so the rule set stays close to CDC's edits; the drink caps are clinical judgement.
- Rows set to NaN on train: height 13, weight 11, BMI out of range 153, AVEDRNK4 > 30 112, DRNK3GE5 > 30 51, drinker with 0 drinks 322. Complete cases 238,886 of 362,592; BMI available for 330,384.
- WEIGHT2 and HEIGHT3 feed BMI only; they are not separate model features (EDA: height medians equal in both labels).
- Encoding: 14 yes/no variables recoded 1 -> 1, 2 -> 0 (SEXVAR: 1 = male); ordinal and nominal codes kept. Engineered features (switchable for the Day 3 ablation): DRINKS_PER_MONTH = ALCDAY4 x AVEDRNK4, N_COMORBIDITIES (group B count), N_DIFFICULTIES (DECIDE/DIFF* count). BMI is always built.
- RiskFeatureBuilder is stateless (fit only validates columns), so decoding and plausibility run inside the pipeline with no CV leakage; the decoding spec and rules are stored inside the pickled pipeline, so the API does not need the config files at predict time.
- Linear preprocessor: numeric -> median imputation + missing indicator + standardisation; binary/ordinal/nominal -> one-hot with NaN as its own level. Tree preprocessor: binary/ordinal/numeric passed through with NaN; nominal one-hot.
- LR sanity check (5-fold StratifiedKFold, seed 42, C=1, no class weights): CV ROC-AUC 0.8024 (SD 0.0015), PR-AUC 0.3916 (SD 0.0024) vs prevalence 0.1452; train ROC-AUC 0.8030. Below the 0.90 leakage threshold; no single feature or missingness indicator has univariate AUC > 0.80 (highest GENHLTH 0.6977). No leakage signal and no overfitting.
