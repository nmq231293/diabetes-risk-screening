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

## 2026-10-16: Day 4a results (TRAIN only, test sealed)

Numbers from reports/metrics/tuning_{lgbm,xgb,hgb}.json, tuned_cv5_full.json, ablation_groupB_tuned.json, calibration_champion.json, thresholds_champion.json, day4a_frozen_config.json (Colab, 2026-10-16 12:52-13:01 UTC; Python 3.13.16, pandas 2.2.3, numpy 2.1.3, scipy 1.16.3). Fold fingerprint c243ad76620ee145 everywhere.

- Candidates: lgbm, xgb, hgb. RF excluded by the pre-registered rule: round 2 (model_zoo_round2.json, 2026-10-16T08:56:50Z) RF CV PR-AUC 0.4097 ± 0.0028, gap to lgbm 0.0080 > 0.005, paired 0/5 folds better, corrected p < 0.001; RF also has the largest train-CV PR-AUC gap (0.0788).
- Search (150k subsample, 3-fold, 40 trials): best vs default trial PR-AUC lgbm 0.4124 vs 0.4084, xgb 0.4122 vs 0.4062, hgb 0.4120 vs 0.4046. Top-5 trials within 0.0006 of the best for every model (flat optimum). hgb best learning_rate 0.0101 sits at the lower edge of its range (0.01).
- 5-fold full train (tuned vs Day 3 default, engineered=False, paired): lgbm 0.4178 vs 0.4177 (+0.0001, p 0.87), xgb 0.4175 vs 0.4169 (+0.0006, p 0.40), hgb 0.4181 vs 0.4160 (+0.0021, 5/5 folds, p 0.001). The 3-fold gains mostly vanish at full size. Tuning mainly reduced overfitting: train-CV PR-AUC gap xgb 0.0633 -> 0.0129, lgbm 0.0453 -> 0.0139, hgb 0.0283 -> 0.0263.
- Defaults reproduce Day 3 (lgbm 0.4177 = round 2; xgb 0.4169 vs 0.4167 and hgb 0.4160 vs 0.4158 with engineered=False), consistent with "engineered features have no effect".
- One-SE rule: best hgb|tuned 0.4181, SE (corrected) 0.00188, cutoff 0.41622; all three tuned models eligible; total leaves xgb 12,181, lgbm 20,097, hgb 36,894 -> champion xgb|tuned (paired vs hgb: PR-AUC -0.0006, p 0.34; ROC-AUC -0.0005, 0/5 folds, p 0.035).
- Group B ablation on tuned xgb: without B PR-AUC -0.0234, ROC-AUC -0.0060, Brier +0.0016, log loss +0.0042, 0/5 folds better. Same size as Day 3 (untuned LightGBM -0.0243): the conclusion does not depend on tuning. The base variant reproduced the step-2 fold scores exactly.
- Calibration (champion OOF): raw Brier 0.10241, calibration-in-the-large 0.0, slope 1.022, ECE 0.0025; raw over-predicts slightly at the low end (e.g. bin mean 0.0112 vs observed 0.0091). Isotonic cross-fitted: Brier 0.10245 (worse than raw in 5/5 folds by <= 0.00007), ECE 0.0006, PR-AUC 0.4172 -> 0.4150; apparent isotonic Brier 0.10233 (optimistic). Sigmoid cross-fitted: Brier 0.10242, PR-AUC unchanged. The frozen isotonic map outputs exactly 0.0 for raw p < 0.00253 and 1.0 at raw p >= 0.847 (sparse end blocks).
- Thresholds (on isotonic OOF): screening 0.1420 (sensitivity 0.8042, specificity 0.6703, PPV 0.2929, flagged 39.9%; fold SD of sensitivity 0.0039); balanced (Youden) 0.1465 (0.7958 / 0.6789 / 0.2962, flagged 39.0%), identical to the prevalence threshold. F1-max (reference) 0.2364: 0.6157 / 0.8171 / 0.3638.
- Risk bands (cross-fitted OOF): low 36.6% of rows, observed 2.0%, 5.0% of positives; moderate 24.8%, 9.3%; high 23.7%, 21.7%; very high 14.9%, 42.7%, 43.8% of positives. Monotone, no warnings. Both thresholds fall inside the moderate band.
- Bug: day4a_frozen_config.json contains `"missing": NaN` (XGBoost parameter), which is not strict JSON; fixed in tuning.estimator_params (non-finite floats stored as strings) and freeze now refuses NaN. Step 6 must be re-run.
- Open decisions (user): (1) calibration method for the bundle; (2) definition of the second threshold (Youden coincides with screening); (3) whether the moderate/high band edge should equal the screening threshold.

## 2026-10-16: Day 4a decisions after the OOF results (user approved Claude's recommendations)

All three use TRAIN OOF only (test still sealed); they change the pre-registered Day 4a protocol and are logged as deviations.
- Calibration: no post-hoc calibrator; the bundle returns the champion's raw probabilities. Reason: raw OOF calibration-in-the-large 0.0, slope 1.022; cross-fitted isotonic did not improve Brier (0.10245 vs 0.10241, worse in 5/5 folds), lowered PR-AUC (0.4172 -> 0.4150) and mapped the extremes to exactly 0 and 1; sigmoid was equivalent to the identity. Isotonic and sigmoid stay in calibration_champion.json as tested alternatives. Metadata `calibration` = "raw: no post-hoc calibrator (calibration checked on OOF, Day 4a)"; calibration is re-checked on test (slope, intercept, reliability).
- Second threshold: Youden coincided with the screening threshold (it equals the prevalence for a calibrated model), so it is replaced by `high_specificity` = smallest threshold with OOF specificity >= 0.90. API/metadata threshold keys are now `screening` and `high_specificity`.
- Risk bands: the moderate/high edge equals the screening threshold, so "flagged for screening" is the same as "band high or very high". Other edges unchanged (0.05, 0.30).

## 2026-10-16: Day 4b protocol (code ready, not run)

- Pinned environment: the bundle is built and the test set evaluated in a trainer image (Dockerfile.train: python:3.12-slim + requirements-api.txt + pyarrow/matplotlib pins). bundle.py refuses to build if installed versions differ from requirements-api.txt. XGBoost ships as `xgboost-cpu==3.4.1` (CPU-only wheel of the same version and module, about 6 MB instead of about 58 MB).
- Bundle: frozen config (hash checked) -> refit on all train rows -> models/champion.joblib (plain sklearn Pipeline) + metadata.json (thresholds, bands, frozen-config hash, model hash, library versions); reload must predict identically.
- Test evaluation (evaluation/test_evaluation.py), one run: champion vs Dummy, LR age+BMI+sex, LR all inputs (baselines fitted on train); 500 bootstrap resamples shared by all models (percentile 95% CI, paired differences); calibration (CITL, slope with CI, reliability); operating points at both frozen thresholds with CIs; risk-band table; subgroups sex, age (18-34/35-49/50-64/65+), race/ethnicity (_RACEGR3), income (_INCOMG1) incl. "Unknown"; grouped permutation importance (height+weight permuted together as BMI) on a 30k stratified test subsample; exact TreeSHAP from the booster on 5k rows. A second run with a different bundle is refused unless --allow-new-model (to be justified here).
- Clinical sanity checks (evaluation/clinical_checks.py): one answer changed on 2,000 train profiles; expected direction for age, general health, BMI, kidney disease, heart attack, no exercise, difficulty walking.

## 2026-10-16: Day 4b results (test set used once)

Numbers from reports/metrics/day4a_frozen_config.json (re-frozen 15:14 UTC, trainer image, Python 3.12.15), models/metadata.json (bundle 15:15 UTC, pinned check ok), test_evaluation.json (15:19 UTC, one run) and clinical_checks.json (15:24 UTC).

- Frozen operating points (OOF, raw probabilities): screening threshold 0.1367 (sensitivity 0.800, specificity 0.674, PPV 0.294); high_specificity 0.3046 (sensitivity 0.439, specificity 0.900, PPV 0.427). Bands: low < 0.05, moderate 0.05-0.1367, high 0.1367-0.30, very high >= 0.30.
- Test (90,649 rows, prevalence 0.1452), 95% bootstrap CI: PR-AUC 0.4204 (0.4116-0.4298), ROC-AUC 0.8135 (0.8099-0.8170), Brier 0.1022, log loss 0.3298. CV reference 0.4175 / 0.8127 / 0.1024: no sign of optimism from model selection.
- Baselines on test: Dummy PR-AUC 0.1452; LR age+BMI+sex 0.2920 (ROC 0.7356); LR all inputs 0.3961 (ROC 0.8037). Champion minus LR all inputs: PR-AUC +0.0244 (0.0205-0.0280), ROC-AUC +0.0098 (0.0086-0.0110), Brier -0.0023 (-0.0026 to -0.0020). Champion minus LR age+BMI+sex: PR-AUC +0.1285 (0.1212-0.1356).
- Calibration on test: calibration-in-the-large 0.0003 (-0.0017 to 0.0026), slope 1.029 (1.010-1.048), ECE 0.0033; slight over-prediction below about 3% risk (e.g. bin mean 0.0109 vs observed 0.0074). The decision to ship raw probabilities holds.
- Operating points on test: screening sensitivity 0.8015 (0.7948-0.8091), specificity 0.6733, PPV 0.2941, NPV 0.9523, flagged 39.6%; high_specificity sensitivity 0.4382, specificity 0.8996, PPV 0.4258. Both match OOF.
- Risk bands on test: low 35.4% of rows, observed 1.85% (4.5% of positives); moderate 25.1%, 8.9%; high 24.2%, 21.3%; very high 15.4%, 42.2% (44.7% of positives).
- Subgroups (evaluation only, D7): ROC-AUC female 0.811 / male 0.816. Within age groups ROC-AUC is lower (18-34 0.779, 35-49 0.807, 50-64 0.781, 65+ 0.742) because age itself is a main predictor; with one global threshold, sensitivity is 0.11 (18-34), 0.53 (35-49), 0.82 (50-64), 0.87 (65+). Race/ethnicity: ROC-AUC 0.80-0.84 in every group, but calibration-in-the-large shows under-prediction for Black NH (observed 0.211 vs predicted 0.168, +0.043), Other race NH (+0.027) and Hispanic (+0.017), slight over-prediction for White NH (-0.009); screening sensitivity Other race NH 0.735, Hispanic 0.778. Income: calibration-in-the-large within ±0.005; sensitivity lower in high-income groups (>=200k 0.568) where prevalence is lower.
- Importance on test: permutation (PR-AUC drop) _AGE80 0.066, GENHLTH 0.054, BMI 0.050, CHCKDNY2 0.024, ALCDAY4 0.017, then all < 0.01. Mean |SHAP| (log-odds): _AGE80 0.570, GENHLTH 0.452, BMI 0.331, ALCDAY4 0.148, SEXVAR 0.131, RMVTETH4 0.120. ALCDAY4 has a negative value-SHAP correlation (-0.93): more drinking days -> lower predicted risk (association, likely reverse causation, as in EDA).
- Clinical checks: all 7 passed; every one of 2,000 train profiles moved in the expected direction (mean change: age 30->65 +0.138, general health excellent->poor +0.154, BMI 22->40 +0.123, kidney disease +0.086, heart attack +0.036, difficulty walking +0.027, no exercise +0.022).
- Bug found by `make test` on Windows (local .venv, Python 3.14, xgboost 3.4.1): the Linux-built bundle failed to unpickle ("XGBoostError: input stream corrupted"). Cause: XGBoost's default pickle stores a memory snapshot, which is not guaranteed portable across platforms/builds. Fix: PortableXGBClassifier (modeling/portable.py) pickles the booster in XGBoost's model format (UBJSON); the existing bundle is converted without refitting (`bundle --reserialize`), predictions must be bit-identical, metadata keeps the old hash in `reserialized.from_sha256`, and the test guard treats it as the same model. The test evaluation is not re-run.

## 2026-10-16: Fairness finding handling and Day 4b close-out (user approved)

- Race/ethnicity calibration gap (under-prediction for Black NH, Other race NH, Hispanic): option (a). D7 unchanged (race is never a model input); the gap is reported as a limitation with the subgroup table, and group-specific recalibration or adding social-determinant variables (group M) is named as future work, not done.
- Reserialized bundle: model_sha256 cc50be4a…dfdc6a (from 795f5d71…62aa), 20,000 train rows with identical predictions; api check_bundle ready with no warnings; local `make test` (Windows, Python 3.14) 433 passed, 2 skipped, round-trip test included. Test evaluation was not re-run.

## 2026-10-16: Day 5-6 (API review with the real model, frontend wording, deploy, docs)

No change to D1-D8, the model, the thresholds or the bands; the test set was not re-evaluated. All numbers shown to users come from reports/metrics/test_evaluation.json via models/display_facts.json.

- Display facts: `evaluation/model_card.py` writes `models/display_facts.json` (operating points, band observed rates, calibration, under-predicted race/ethnicity groups with CITL >= 0.01, lowest-sensitivity age group). The file records the sha256 of the model that was evaluated (test_evaluation.json still holds the pre-reserialization hash 795f5d71…); `ModelService` accepts either the current or the `reserialized.from_sha256` hash, checks both thresholds against metadata.json, and on any mismatch ignores the file with a warning (predictions keep working). `/model-info` returns it as `evaluation_facts`.
- Frontend: the "calibrated" regex on the metadata string is removed; the "about N in 100" sentence and the extra facts show only when facts are loaded; "fewer than 1 in 100" replaces "about 0 in 100"; the two cut-offs are named "Screening level" and "High-confidence level" (keys unchanged in the API) with test-set sensitivity and share flagged; bands are shown with observed rate; one "Known limits" line is built from the facts (under-prediction groups, sensitivity at 18-34); the "Value error, " prefix of 422 messages is stripped.
- Hugging Face Space: bundle committed directly in the Space repo (0.4 MB, no Git LFS, no download at startup, no extra service) by `scripts/export_space.py`, which checks the bundle sha256 first. Reason: LFS adds a Git extension and download-at-startup adds a failure point and a second source of truth for the model version. Space README front matter lives in docs/space_README.md (`sdk: docker`, `app_port: 7860`).
- Fresh clone: `tests/test_day4b.py::test_real_bundle_passes_clinical_checks` failed when the bundle existed but processed/train.parquet did not; skipif now also requires the parquet. Fresh clone check (`scripts/fresh_clone_check.py`) in the sandbox: 440 passed, 4 skipped, 0 failed (data and joblib absent).
- New in tools.mk (Makefile is write-protected for Claude): smoke, model-card, space-export, fresh-clone, verify. README.md and docs/model_card.md written; the model card is generated and a test fails if the committed card or facts are stale.
- Not verified here: `docker compose up --build` and the Docker image build (Docker Hub is not reachable from Claude's sandbox); the equivalent Python 3.12 environment with the exact pins loads the real bundle with no warnings and passes scripts/smoke_api.py.

## 2026-12-15: Deployment route (user decision)

- Decided: route B, a fully static demo that runs the frozen model in the browser. Rejected: A (free container host: cold starts, free terms can change, needs a host account) and C (no live demo).
- Reason: free, no server to wake or maintain, and answers never leave the visitor's device. Cost: a second implementation of the prediction path in JavaScript.
- Safeguard: the browser version must match Python `predict_proba` on training rows before it is published. The test set is not used for this.
- No change to D1-D8, the model, the features, the thresholds or the bands. FastAPI + Docker remain the reference implementation. The Hugging Face Docker Space plan of 2026-10-16 is superseded.

## 2026-12-15: License (user decision)

- MIT, `Copyright (c) 2026 Quan Nguyen`. Covers the code and the trained model in this repo, not the CDC BRFSS data (not in git). The medical disclaimer stays wherever predictions are shown.

## 2026-12-15: Public repository (user decision)

- The repo goes public as the last step, after the browser demo and README are ready. The author's personal email is first replaced with the GitHub noreply address in every commit (history, dates and messages kept).
- The history rewrite changes every commit hash, so hashes quoted in older notes will no longer resolve. The force-push and the switch to public each need a separate confirmation.

## 2026-12-15: Model file in git (user decision)

- `models/champion.joblib` (0.4 MB, sha256 cc50be4a…dfdc6a, unchanged) will be committed, so `docker compose up` works on a fresh clone. Rejected: GitHub Release (extra download step) and leaving it out (the API would stay not ready).
- joblib files can run code when loaded: the README states the checksum and the warning.

## 2026-12-15: Notebooks 05 and 06 (user decision)

- 05 becomes a read-only walkthrough of the saved results (JSON and figures, no new test run). 06 is deleted until the BRFSS 2025 check exists.

## 2026-12-15: Retroactive entry for the API validation change of 2026-10-16

- Found in the project audit: PROJECT_CONTEXT.md says this change was logged, but no entry existed. Details are in docs/api_change_note_2026-10-16.md.
- The API rejects (422) values that the pipeline's plausibility rules would silently turn into missing: BMI outside [12, 100), more than 30 drinks per day or binge occasions, 0 drinks on a drinking day, weight below 51 lb. Limits are read from configs/base.yaml.

## 2026-12-15: Frontend redesign

No change to the model, thresholds, bands or API responses to `/predict`; the test set was not re-evaluated.

- Six guided steps instead of one long form, three invented example people, live BMI, dark mode, phone layout. Question wording still follows the survey.
- The result shows 100 people with the observed diagnosis rate of the test-set group whose estimates were closest (15 equal-sized groups saved in test_evaluation.json). This replaces "among respondents with a similar estimate, about N in 100", which repeated the prediction as if it had been observed. When the group's average estimate differs from the person's by more than 5 points, the page says so.
- New section on calibration, sensitivity by age and under-predicted groups. `display_facts.json` gains `reliability` and `sensitivity_by_age`, both copied from test_evaluation.json.

## 2026-12-15: Decision curve protocol (written before any result; TRAIN only)

- Question: if everyone above a probability cut-off were offered a blood test, would using the model help more than testing everyone, testing nobody, or a simple age + BMI + sex model?
- Data: out-of-fold probabilities on train. Champion = the saved `xgb|tuned` column; logistic regression (age + BMI + sex, and all inputs) cross-validated on the same folds (fingerprint checked). No test-set use, no change to the model, cut-offs or bands.
- Measure: net benefit = TP/n - FP/n x t/(1 - t) for cut-offs t from 1% to 50%, where t/(1 - t) is how many needless tests one found case is worth. Also reported as needless tests avoided per 100 people, compared with testing everyone.
- Uncertainty: paired bootstrap (500 resamples) at 5%, 10%, 20% and the two frozen cut-offs. Every result is reported, including ranges where the model does not help.
- Limit fixed in advance: the outcome is a self-reported diagnosis, not a new blood-test result, so this shows value for finding people who already have a diagnosis, not proven value for finding undiagnosed diabetes.

## 2026-12-15: Decision curve result (TRAIN out-of-fold)

Numbers from reports/metrics/decision_curve_oof.json; protocol above, followed without changes.

- The champion has the highest net benefit of all strategies at every cut-off checked (5%, 10%, 13.7%, 20%, 30.5%); every paired 95% interval excludes 0.
- At the screening cut-off (13.7%): 0.0721 vs 0.0099 for testing everyone (+0.0622, 0.0616 to 0.0628), worth 39.3 fewer needless tests per 100 people; +0.0177 vs LR on age + BMI + sex; +0.0024 (0.0020 to 0.0027) vs LR on all inputs.
- Reading: most of the value comes from the questions, not from the boosted trees. The narrow intervals reflect the sample size, not clinical importance. No cut-off, band or model was changed.

## 2026-12-15: Browser engine

- `static_demo/engine.js` evaluates the frozen trees; codes, limits, decoding and plausibility rules are exported from Python into `model.json`. Same model version 1.0.0: no refit.
- Parity on 19,953 train rows, 19,851 invented and 280 mutated accepted forms: largest difference 6e-08 (float32 rounding), no band or flag changed; all 5,000 mutated forms got the same verdict, with the same rejected fields, in both (reports/metrics/browser_parity.json). 47 of 20,000 sampled train rows cannot be expressed in the form (outside its ranges) and were not compared.

## 2026-12-15: Demo host (user decision)

- GitHub Pages: next to the code, free for public repos, redeployed by the workflow after the tests pass. Rejected: the Hugging Face Static Space (a second place to keep in sync).

## 2026-12-15: New repository instead of a force-push

- Changed from the plan above: GitHub's documentation says commits replaced by a force-push can still be opened by hash, so the old author email could stay visible after going public. The cleaned history goes to a new, empty repository with the original name; the old one is renamed and stays private.

## 2026-12-15: Docker Space export removed (user decision)

- `scripts/export_space.py`, `docs/space_README.md` and the `space-export` target are deleted: they only served the superseded Hugging Face Docker Space plan. FastAPI + Docker stay as the reference version. No change to the model.


## 2026-12-15: External validation on BRFSS 2025, protocol (approved by the user; written before the data file was downloaded)

Question: does the frozen model (`xgb_tuned` v1.0.0) still rank people and estimate probabilities as well on the next survey year?

**What was seen before writing this.** Only CDC documents: the 2025 page (reviewed 2026-09-09), the codebook (`codebook25_llcp-v2-508.html`) and the comparability report. The codebook shows answer counts per question, including DIABETE4, so the 2025 prevalence was known. No respondent-level 2025 data and no model result were seen.

**2025 compared with 2024 (codebooks)**
- 356,158 rows (2024: 457,670). 47 states, DC, Guam and Puerto Rico. Not in 2025: California, Mississippi, Nevada, US Virgin Islands. New: Tennessee. The other 49 areas are in both years.
- `RMVTETH4` (teeth removed), a model input, does not exist in 2025: there is no oral-health question. The other 31 inputs, DIABETE4, `_RACEGR3` and `_INCOMG1` keep the same names and codes; `configs/missing_codes.yaml` is used unchanged.
- Small differences: the codebook no longer prints the list of example diagnoses for HAVARTH4 (arthritis; same question); SEXVAR comes from LANDSEX4/CELLSEX4 (same question text as LANDSEX3/CELLSEX3).
- CDC reports that the 2025 questionnaire was approved late: 34 states started in February with the 2024 questions and several others started between March and July.

**Data and label.** Same label rule D1; codebook counts as the integrity check (1: 51,827; 2: 2,671; 3: 290,712; 4: 10,166; 7: 580; 9: 196; missing 6), which gives 352,705 rows with 14.7% positive. Same cleaning, inside the pipeline. The run stops before predicting if the row count, the label counts or the (`_STATE`, `SEQNO`) key are wrong, or if more than 0.1% of any input has a code that the 2024 rules do not know.

**Missing input.** `RMVTETH4` is left blank for everyone, which is what the frozen model already accepts for "don't know". It is not imputed. Weak point: in 2024 train it was blank for 7,407 of 362,592 rows (2.0%), almost all "don't know" or refused, so the model learned little about blanks, and what it learned is about a different kind of person.

**References, so that a lost question is not mistaken for a change over time**
- A: the saved 2024 test results (read from `test_evaluation.json`; the test set is not opened).
- B: 2024 train, 5-fold out-of-fold predictions with `RMVTETH4` blanked in the held-out fold only. This needs five temporary models with the frozen settings on the frozen folds, used for this reference and then discarded; their predictions with the question present are compared with the saved out-of-fold ones. The shipped model is not refitted.
- Cost of the missing question = B minus the same out-of-fold predictions with the question present. Change from 2024 to 2025 = 2025 minus B.

**Fixed.** No refit, recalibration, threshold or band change, whatever the result. The main result is the champion on all labelled 2025 rows.

**Measures**
- Primary: PR-AUC. Also ROC-AUC, Brier, log loss; calibration-in-the-large, slope, 15-bin reliability curve; both frozen cut-offs; risk bands. 500 bootstrap resamples, percentile 95% intervals, seed 42. D8 unchanged: no survey weights, and intervals ignore the survey design, so they are somewhat too narrow.
- Same baselines as the test evaluation, fitted on 2024 train: prevalence only, LR on age + BMI + sex, LR on all inputs; paired differences.
- Subgroups as in the test evaluation (sex, age, race/ethnicity, income), 200 resamples. Also: the 49 areas in both years together, Tennessee, and the spread over areas.
- Drift: PSI of each decoded input, BMI and the predicted probability. Inputs: 2024 train vs 2025; predicted probability: reference B vs 2025. Numeric: deciles of the 2024 data; categories as they are; missing is its own bin. `RMVTETH4` is reported as not collected, without a PSI.

**How the result will be read (set now; rules of thumb, not tests)**
- Ranking, ROC-AUC on 2025 minus B: "holds" if the drop is at most 0.01, "small loss" up to 0.03, otherwise "clear loss". PR-AUC is reported next to prevalence because it depends on it.
- Calibration "holds" if calibration-in-the-large is within ±0.01 and the slope is between 0.90 and 1.10.
- Screening cut-off "holds" if sensitivity is between 0.77 and 0.83.
- PSI: below 0.10 small, 0.10 to 0.25 moderate, above 0.25 large.
- A failed check is reported as failed, in the README and the model card too.

**One run.** The code is tested on synthetic rows and rehearsed on 2024 train rows first. The 2025 evaluation runs once in the Docker trainer image and refuses to run again once its result file exists. If it crashes before writing a result, it may be fixed and restarted, and this is logged here.

**Limits fixed in advance.** Same survey and self-reported diagnosis, so this tests a new year and a slightly different set of states, not a new country, a clinic or a blood test. Whether someone answered in both years cannot be checked.

## 2026-12-15: External validation on BRFSS 2025 stopped before any result (user decision)

- The user decided the project is complete without it. The frozen model was never run on 2025 rows, and neither was the 2024 reference, so there is no result to report and the reason to stop is not a disappointing number.
- Done before stopping: protocol (above), codebook comparison, download, conversion of the needed columns (356,158 rows, as in the codebook). Evaluation code was written and tested on synthetic rows only; it is not part of this commit.
- Still a valid next step: the 2025 data remains unused for evaluation. Anyone resuming should follow the protocol above; the main point is that 2025 has no teeth question (`RMVTETH4`).
- No change to D1-D8, the model, the thresholds or the bands.
