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

## 2026-10-16: Day 3 model zoo and ablations (TRAIN only)

Numbers from reports/metrics/model_zoo_round1.json, model_zoo_round2.json, ablation_features.json, ablation_imbalance.json, learning_curve_lgbm.json (created 2026-10-16 08:14-08:39 UTC on Colab High-RAM, 5 folds in parallel, 1 thread per model). Full-train files share fold fingerprint c243ad76620ee145; round 1 (stratified 100k subsample) has c1a7f61890e6f60b. Hyperparameters are fixed library-style defaults chosen before any result (src/diabetes_risk/modeling/zoo.py); nothing is tuned yet. Test set untouched.

- Consistency: `lr|base` in ablation_features.json reproduces the Day 2 LR sanity check exactly (CV PR-AUC 0.3916, ROC-AUC 0.8024).
- Round 1 (100k): ranking by CV PR-AUC hgb 0.4076, lgbm 0.4049, xgb 0.4045, rf 0.4012, lr 0.3881, tree 0.3475; dummy 0.1452 (= prevalence). The three boosting models are within noise of each other (paired vs hgb: lgbm -0.0027, 1/5 folds better, corrected p 0.24; xgb -0.0031, p 0.42). Promoted: hgb, lgbm, xgb.
- RF (#4) vs XGB (#3) in round 1: XGB higher by 0.0033 PR-AUC (4/5 folds, corrected p 0.17), so RF is borderline "within noise of #3". RF was also worse than hgb on 5/5 folds (p 0.05) and has the largest round-1 PR-AUC train-CV gap among non-boosting models (0.0888).
- Round 2 (full train): lgbm 0.4177 ± 0.0023, xgb 0.4167 ± 0.0024, hgb 0.4158 ± 0.0031 (ROC-AUC 0.8131 / 0.8129 / 0.8123; Brier 0.1024 / 0.1024 / 0.1025). Ranking changed vs round 1 (hgb first -> third), but all gaps are <= 0.0019 PR-AUC: practically equivalent. hgb vs lgbm -0.0018 (0/5 folds better, p 0.027); xgb vs lgbm -0.0009 (p 0.24). Train-CV PR-AUC gaps shrink with more data (lgbm 0.1466 at 80k-row folds -> 0.0466 at full train).
- Engineered features (DRINKS_PER_MONTH, N_COMORBIDITIES, N_DIFFICULTIES): no measurable effect. LR -0.0003 PR-AUC without them (0/5 folds better, p 0.063), LightGBM 0.0000 (p 0.98).
- Group B (comorbidities): removing it lowers PR-AUC by 0.0213 (LR) and 0.0243 (LightGBM), ROC-AUC by 0.0064 / 0.0065, Brier worse by 0.0015 / 0.0017; 0/5 folds better in every case. Large and consistent, so the reverse-causation / spectrum-bias limitation matters for interpretation.
- Imbalance: class_weight leaves ranking almost unchanged (LR -0.0016 PR-AUC, LightGBM -0.0003) but breaks probabilities (Brier 0.1049 -> 0.1855 LR, 0.1024 -> 0.1804 LightGBM; log loss +0.21 / +0.19). SMOTE for LR: PR-AUC -0.0090, ROC-AUC -0.0044, Brier 0.1860. Confirms D5: train on the natural ratio and handle sensitivity with the decision threshold (Day 4).
- SMOTE with LightGBM looked harmless (Brier 0.1025 vs 0.1024, PR-AUC -0.0011), but this is an artefact: SMOTE interpolates binary/one-hot/indicator columns into fractional values, and trees isolate the synthetic rows. Checked by Claude on a 60k train subsample, one fold: 99.4% of synthetic rows carry at least one fractional binary value (real rows: none); LightGBM separates synthetic from real positives with AUC 1.0, predicts ~0.996 for synthetic rows, and its mean held-out probability stayed near prevalence (0.147 vs 0.145). So SMOTE was effectively a no-op for the tree model, not evidence that it is safe. Not pursued further (SMOTENC would be the correct variant) because D5 keeps the natural ratio.
- Learning curve (LightGBM, full train): CV PR-AUC 0.3791 (14.5k rows) -> 0.4115 (116k) -> 0.4160 (203k) -> 0.4177 (290k); train-CV gap 0.4729 -> 0.0460. Still rising slightly at full size but flattening: more rows of the same data would add little; gains must come from regularisation/tuning or new information.
- Environment note: Colab ran Python 3.13.16, pandas 2.2.3, numpy 2.1.3 (requirements.txt pins pandas 3.0.6, numpy 2.5.3; Docker uses Python 3.12). Metrics are unaffected, but the Day 4 champion bundle must be built with the pinned versions and load-tested in Docker.
- Pending user decisions: (1) add RF to round 2 for completeness under the "within noise of #3" rule; (2) keep or drop the engineered features (no effect either way); (3) keep group B in the main model (D6 allows it; limitation stated) or report a B-free model as the main one.

## 2026-10-16: Day 3 decisions (user approved Claude's recommendations)

- RF is added to round 2 (full train, same folds) because it was borderline within noise of #3 in round 1; run via the "Round 2 completion" cell in notebooks/04_training_tuning.ipynb, which updates model_zoo_round2.json. Day 4 tuning candidates are taken from that file.
- Engineered features are dropped for the champion (`engineered=False`): no measurable gain (LR -0.0003, LightGBM 0.0000 PR-AUC), and N_COMORBIDITIES would split SHAP attributions with the individual comorbidities. BMI is still built. The API form is unchanged (derived features never had their own questions).
- Group B stays in the main model (users can report these conditions; D6 allows them). The report states the reverse-causation / spectrum-bias limitation and gives a B-free model as a sensitivity analysis; the group B ablation is re-run on the tuned champion in Day 4.

## 2026-10-16: Day 4a protocol, fixed before any tuning result (TRAIN only, test sealed)

Code: src/diabetes_risk/modeling/tuning.py, calibration.py, freeze.py, evaluation/thresholds.py; config sections `tuning`, `calibration`, `thresholds`, `risk_bands`; notebook 04, "Day 4a" cells. No Day 4a result exists yet.

- Candidates: lgbm, xgb, hgb (Day 3 decision) + rf only if within noise of the round-2 best: mean CV PR-AUC gap <= 0.005 or paired corrected p >= 0.05. The rule runs on model_zoo_round2.json and stops if rf is missing. Note: the repo copy of model_zoo_round2.json (created 2026-10-16T08:31:37Z) has no rf row yet; the Colab/Drive copy must be copied first.
- Search: Optuna TPE (seed 42, 10 random start-up trials, multivariate), 40 trials per model, objective = mean PR-AUC over 3 stratified folds of one 150k stratified subsample shared by all models; trial 0 = Day 3 default config; no pruning, so every model gets the same 40 complete trials. Tree count is tuned directly (no early stopping on the scored fold; HGB early_stopping=False); RF uses a fixed 300 trees. `engineered=False` everywhere.
- Re-evaluation: best config per model on the Day 3 5-fold full-train folds (fingerprint c243ad76620ee145 is checked), plus each Day 3 default config with `engineered=False` on the same folds for a paired tuned-vs-default comparison. OOF probabilities saved (data/interim/oof, not committed).
- Champion: one-SE rule on tuned configs. SE = SD of the best model's fold PR-AUC x sqrt(1/k + 1/(k-1)) (Nadeau-Bengio corrected; the naive SD/sqrt(k) is reported too). Among configs with mean >= best - SE, the one with the fewest total leaves (summed over trees, mean over folds) wins.
- Group B ablation repeated on the tuned champion (same folds); its "base" variant must reproduce the step-2 fold scores exactly.
- Calibration: isotonic regression fitted on the champion's 5-fold OOF probabilities (never on predictions for rows the model was fitted on). Reported: raw OOF, isotonic apparent (optimistic), isotonic cross-fitted (honest, calibrator for fold k fitted on the other folds' OOF), sigmoid cross-fitted (comparison only). The calibrator is frozen as breakpoints in JSON (np.interp = IsotonicRegression.predict), so it does not depend on library versions.
- Thresholds on final-calibrated OOF, flag = p >= t: screening = largest threshold with OOF sensitivity >= 0.80; balanced = Youden J. F1-optimal threshold reported for reference only. Fold-to-fold spread reported.
- Risk bands (calibrated probability, [min, max), 1.0 in the last band): low < 0.05, moderate 0.05-0.15, high 0.15-0.30, very high >= 0.30; chosen relative to the train prevalence (0.1452) before any OOF result. Observed rates per band are checked on cross-fitted OOF (must increase; bands with < 1% of rows are flagged).
- Freeze: reports/metrics/day4a_frozen_config.json (champion params, calibrator breakpoints, thresholds, bands, folds, library versions, content SHA-256; `test_set_used: false`).
