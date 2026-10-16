## Background:
I'm a medical doctor studying Machine Learning.

## Project summary
Diabetes risk screening from CDC BRFSS 2024 (raw XPT, 457,670 rows, 301 columns; the codebook lists 297 variables, see "Data facts"). Binary classification, calibrated probability + risk band, FastAPI + static frontend, Docker, Hugging Face Space. Course capstone (classical ML, no deep learning). Full plan lives in the 7-day schedule doc; this file is the short version.
Abbreviation: LR = Logistic Regression (classifier), not linear regression.

## Data facts (verified 2026-10-11 against the real files)
- XPT: 457,670 rows x 301 columns, no duplicate column names. Ingested to Parquet 2026-10-11: size 1,093,874,240 bytes, sha256 7d53cf088f858e02bcc029a51cf0408cc68f40a0ebeb02a3c0f73058aab36b1c (local copy verified equal, 2026-10-14), Parquet 27,779,963 bytes, pandas 2.2.3, pyarrow 23.0.1. Manifest: data/manifests/ingestion_manifest.json.
- Codebook USCODE24_LLCP_082125.HTML: 297 variables (292 numeric, 5 character).
- In XPT but not in codebook (5): HPVDSHT, ICFQSTVR, RCSGEND1, RCSXBRTH, USEMRJN4. In codebook but not in XPT (1): RCSBORG1.
- The earlier figure "345 variables" is not supported by either source; do not use it.
- Ingestion validation: row count == 457,670 and required columns present (not a fixed column count). Actual n_cols goes into the manifest.
- SEQNO is not unique: 43,913 distinct values for 457,670 rows; it restarts within each state. Row identity = (_STATE, SEQNO) (`id_columns` in config). SEQNO is a string, _PSU a float equal to it.
- No hypertension, cholesterol or fruit/vegetable variables exist in the codebook or the file (searched). Do not plan features or baselines that need them.
- Label leakage by skip logic: PREDIAB2 and PDIABTS1 are blank exactly when DIABETE4 = 1; PREDIAB2 is auto-set to 1 when DIABETE4 = 4. Their missingness encodes the label. Group C, excluded.
- Label (D1), from data/manifests/split_manifest.json (2026-10-11): DIABETE4 raw counts match the codebook exactly (1: 65,809; 2: 3,395; 3: 376,125; 4: 11,307; 7: 798; 9: 232; missing 4). Kept 453,241, dropped 4,429; positives 65,809, negatives 387,432.
- Split (D3), seed 42, test_size 0.2: train 362,592 rows (52,647 positive), test 90,649 rows (13,162 positive); prevalence 0.1452 in both. Files: processed/train.parquet, processed/test.parquet (all 301 columns + row_id + target). Test is sealed until Day 4.
- EDA on TRAIN (2026-10-12, eda_train.json on Drive <data root>/../reports/metrics): n_train 362,592, prevalence 0.1452. BMI computed from decoded WEIGHT2/HEIGHT3 vs _BMI5: 328,696 rows with both, 100% within 0.5 kg/m2, median absolute difference 0.0025 -> height/weight decoding reproduces CDC's BMI; _BMI5 adds nothing. Unexpected codes (set to NaN): HEIGHT3 3 rows, ALCDAY4 1 row. No `use` feature has a missing-rate gap > 5 percentage points between labels (no missingness-leak signal).
- Optional-module variables (social determinants, marijuana, sugar-sweetened drinks) have only 25-44% coverage (state-dependent). Excluded from the model for now, kept for later experiments (group M, decision `later`).
- Variable audit: docs/variable_audit.csv (group A/B/C/D/E/M/T/X, decision, coverage, reason) and docs/data_dictionary.md. Decisions: 32 `use` (+ BMI computed from WEIGHT2/HEIGHT3), 1 `crosscheck` (_BMI5), 11 `eval_only`, 33 `redundant`, 18 `later`, 206 `exclude`, 1 `target`. Feature lists are in configs/base.yaml (`features.use`, `crosscheck`, `eval_only`, `later`, `leakage_guard`). Group B (comorbidities) is used but ablated in Day 3 (with vs without B) because some may be consequences of diabetes.
- Code decoding: configs/missing_codes.yaml (generated from codebook value labels, 44 variables). Kinds: categorical (valid / missing codes, optional recode), count (88 "None" -> 0, 77/99 -> NaN), alcohol_days (ALCDAY4 -> days per 30), weight_kg (WEIGHT2: 50-776 lb, 9023-9352 = kg+9000), height_cm (HEIGHT3: 200-711 = ft*100+in, 9061-9998 = cm+9000), numeric (_AGE80 18-80), scaled (_BMI5 / 100). AVEDRNK4/DRNK3GE5 blank when ALCDAY4 = 888 -> 0 (structural skip). Implemented in src/diabetes_risk/preprocessing/cleaning.py (stateless, no label).
- Plausibility rules (Day 2, configs/base.yaml `plausibility`, after decoding, violation -> NaN, no rows dropped): height 91-244 cm, weight 23-363 kg, BMI [12, 100), AVEDRNK4 and DRNK3GE5 0-30, drinker with 0 drinks per drinking day -> AVEDRNK4 NaN. Train funnel (reports/metrics/cleaning_funnel_train.json): height 13, weight 11, BMI 153, AVEDRNK4 112, DRNK3GE5 51, drinker-zero 322 set to NaN; complete cases 238,886; BMI available 330,384.
- Features (RiskFeatureBuilder, src/diabetes_risk/features/builder.py): 34 columns = 14 binary (1/0), 5 ordinal, 5 nominal, 6 numeric, BMI, DRINKS_PER_MONTH, N_COMORBIDITIES, N_DIFFICULTIES. WEIGHT2/HEIGHT3 only feed BMI. Pipelines: modeling/pipelines.make_model_pipeline(model, 'linear'|'tree', engineered=, exclude=).
- LR sanity check (reports/metrics/lr_sanity_train_cv.json, 5-fold CV on train, confirmed on Colab 2026-10-15): CV ROC-AUC 0.8024, PR-AUC 0.3916, train ROC-AUC 0.8030; no leakage flag (threshold 0.90), no univariate AUC > 0.80.

## Repo layout (diabetes-risk-screening/)
configs/base.yaml, configs/missing_codes.yaml | data/{raw,interim,processed,manifests} | notebooks/00..06 (orchestration only) | src/diabetes_risk/{ingestion,preprocessing,features,modeling,evaluation,api} | frontend/ | models/ | reports/{figures,metrics} | docs/ | tests/ | Dockerfile, docker-compose.yml, .dockerignore, Makefile, requirements.txt, requirements-api.txt, pytest.ini
Rule: logic in src/, notebooks only call it. All numbers in the report come from reports/metrics/*.json (and the data manifests).

Cấu trúc repo:
diabetes-risk-screening/
├── configs/base.yaml            # paths, target, split, seed, id columns, feature lists
├── configs/missing_codes.yaml   # per-variable decoding of BRFSS codes
├── data/
│   ├── raw/                     # LLCP2024.XPT (never edited)
│   ├── interim/                 # brfss2024_raw.parquet
│   ├── processed/               # train/test splits
│   └── manifests/               # ingestion_manifest.json, split_manifest.json
├── notebooks/                   # orchestration + narrative only
│   ├── 00_ingestion.ipynb
│   ├── 01_eda.ipynb             # setup cell, label + split, EDA (train only)
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_training_tuning.ipynb
│   ├── 05_evaluation_explainability.ipynb
│   └── 06_monitoring.ipynb      # (Stretch) PSI drift + 2025 external check
├── src/diabetes_risk/
│   ├── config.py                # load_config, data_root (DR_DATA_ROOT), REPO_ROOT
│   ├── ingestion/               # xpt_to_parquet.py
│   ├── preprocessing/           # labels.py, split.py, cleaning.py, plausibility.py, funnel.py
│   ├── features/                # builder.py (RiskFeatureBuilder), preprocessors.py (linear, tree)
│   ├── modeling/                # pipelines.py, sanity.py; later model zoo, CV, tuning, calibration, bundle I/O
│   ├── evaluation/              # eda.py; later metrics, thresholds, subgroup analysis
│   └── api/                     # schemas.py, mapper.py, service.py, main.py
├── frontend/                    # index.html, app.js, style.css (served by FastAPI)
├── models/                      # champion.joblib + metadata.json (git-ignored)
├── reports/                     # figures/, metrics/ (on Colab written to Drive: <data root>/../reports; copy to repo)
├── docs/                        # data_dictionary.md, variable_audit.csv, decision_log.md, model_card.md
├── tests/                       # label/split, cleaning, features (leakage guards), api mapper/service/roundtrip
├── Dockerfile, docker-compose.yml, .dockerignore, Makefile, requirements.txt, requirements-api.txt, README.md

## Model bundle and API contract (lets API work start before the model exists)
- The model is one sklearn Pipeline saved with joblib at models/champion.joblib. Its input is a pandas DataFrame with the raw BRFSS-coded columns listed in `features.use` (exact BRFSS codes as float64, NaN for blanks; missing codes must behave like blanks). Decoding (cleaning.py), feature building (BMI etc.) and calibration all happen inside the pipeline, so training, evaluation and the API share one code path.
- Every custom transformer in the champion must be importable from src/diabetes_risk (not defined in a notebook), or the API and Docker cannot unpickle it.
- models/metadata.json keys: model_name, version, created_at_utc, features (ordered list = features.use), thresholds {screening, high_specificity}, risk_bands (list of {name, min_prob, max_prob}, [min, max) with 1.0 in the last band; moderate/high edge = screening threshold), calibration (string; "raw: ..." = no post-hoc calibrator, decided 2026-10-16), training_data {split_manifest sha/date}, metrics_file (path to the JSON with the real metrics), library_versions {package: version}.
- API: the user form sends human-friendly fields in BRFSS-native units (kg or lb, cm or ft+in, drinking days per week or per month). api/mapper.py converts them to one BRFSS-coded row (weight rounded up, height rounded down, as the codebook says; "unknown" -> first missing code of the variable; drink questions blank when ALCDAY4 = none/unknown), then calls pipeline.predict_proba. Age goes to _AGE80 (18-80, top-coded). Form ranges follow the Day 2 plausibility rules (schemas.py reads `plausibility` from configs/base.yaml): weight 23-352 kg or 51-776 lb, height 91-244 cm, BMI [12, 100), drinks per drinking day 1-30 for drinkers, binge occasions 0-30; anything else -> 422, because the pipeline would silently turn it into NaN and impute (changed 2026-10-16 in the main chat, see docs/api_change_note_2026-10-16.md). Questions not in metadata `features` are optional and hidden.
- Until the real champion exists, API tests use a tiny dummy pipeline fitted on SYNTHETIC data inside the test (never on BRFSS rows), clearly named dummy; no performance numbers anywhere.
- Round-trip test (Day 5): 50 test rows through the API mapper path == pipeline.predict_proba on the same rows, compared row by row (batched float32 predictions differ by ~1e-7).

## Design decisions (D1–D8)

| ID | Decision | Rationale |
| --- | --- | --- |
| D1 | Label from `DIABETE4`: code 1 (Yes) = positive; code 3 (No) and code 4 (pre-diabetes/borderline) = negative; drop code 2 (pregnancy only), codes 7, 9 and missing | A real screening tool must distinguish pre-diabetes from diabetes; gestational diabetes is a different condition |
| D2 | Train/test on BRFSS 2024 (raw XPT, 301 columns in the file, 297 in the codebook); use BRFSS 2025 as external validation (Stretch) | 2024 has 457,670 records. 2025 (356,158 records, missing California, Mississippi, Nevada) has a different state mix, so it tests generalization |
| D3 | 80/20 stratified split at the start of Day 1; model selection by 5-fold CV on train only; test set used exactly once | Selecting a model on the test set is the most common cause of inflated results |
| D4 | Primary metric: PR-AUC (average precision). Secondary: ROC-AUC, Brier score, recall/precision at the chosen threshold | Positive class is a minority; probabilities must be trustworthy |
| D5 | Train on natural class ratio; compare against `class_weight` and SMOTE experimentally | Reweighting rarely improves AUC but distorts probabilities |
| D6 | Use only features a user can enter; exclude variables asked only of people with diabetes, and complications | Avoids leakage; the model must be usable in real life |
| D7 | Race/ethnicity is not a feature; used only for subgroup fairness evaluation | Reduces ethical risk while keeping bias checkable |
| D8 | Survey weights (`_LLCPWT`) are not used in training; stated in Limitations | Goal is individual prediction, not population prevalence estimation |

## 7-day plan (deliverable per day)
- Day 1: ingest XPT (+SHA-256 manifest) -> Parquet; variable audit (groups A risk factors, B comorbidities, C diabetes-only/complications = EXCLUDE, D eval-only); create label + 80/20 stratified split (row-level); missing-code map (moved here from Day 2); EDA on TRAIN only.
- Day 2: plausibility rules (physiologic ranges); cleaning funnel JSON; stateless RiskFeatureBuilder; linear and tree preprocessors; tests incl. "no group-C column in features"; Logistic Regression (LR) sanity check (AUC > 0.90 = suspect leakage). (BMI cross-check vs _BMI5 already done in EDA.)
- Day 3: model zoo (Dummy, LogReg, shallow Tree, RandomForest, HistGB, LightGBM, XGBoost); 5-fold StratifiedKFold(shuffle, seed 42) same folds for all; metrics ROC-AUC, PR-AUC, log loss, Brier, train vs CV; round 1 on 100k subsample, round 2 top-3 on full train; experiments: engineered features ablation, group B (comorbidities) on/off ablation, imbalance (none vs class_weight vs SMOTE inside imblearn Pipeline), learning curves.
- Day 4: Optuna on top 2-3 (30-40 trials, 3-fold, 150k subsample, no test); pick champion by one-standard-error rule; re-run the group B ablation (with vs without B, same folds) on the tuned champion so the report's group-B conclusion does not rest on an untuned model; OOF predictions -> isotonic calibration -> thresholds (screening sensitivity ~80%, balanced); test evaluated ONCE with 500x bootstrap CI + baselines (Dummy, LR age+BMI+sex, full LR); SHAP + permutation importance; subgroup audit (sex, age, race, income); save bundle models/champion.joblib + metadata.json, built with the requirements.txt versions (Colab defaults differed on Day 3: pandas 2.2.3, numpy 2.1.3, Python 3.13) and load-tested in Docker.
- Day 5: FastAPI (schemas, service, main), endpoints /health/live, /health/ready, /model-info, POST /predict; round-trip test (50 test rows through API == pipeline.predict_proba); clinical sanity checks; vanilla HTML/JS frontend with disclaimer. (Scaffolding done early in a parallel chat, see status.)
- Day 6: Dockerfile (python:3.12-slim, libgomp1, UID 1000, port 7860), local run, Hugging Face Docker Space, README, model_card.md, fresh-clone `make verify`.
- Day 7: English report following teacher's template numbering (1 Intro, 2 EDA, 3 Experimental Design, 4 Predictive Modelling, 5 Evaluation + 5.7 Deployment, 6 Conclusion, 7 References, appendices); consistency check against JSON; viva rehearsal.

## ML protocol (non-negotiable)
1. Split before any target-aware step; anything that looks at y uses train only.
2. All fitted steps (impute, scale, encode, SMOTE, selection) inside a Pipeline.
3. Test set used once, after model, calibrator and threshold are frozen. Any exception is logged in docs/decision_log.md and the report.
4. Never apply a global replace([7, 9, 77, 99], NaN); missing codes are per variable (configs/missing_codes.yaml).
5. Primary metric PR-AUC; report CIs; never headline accuracy.
6. Probabilities are only valid for the BRFSS (US, self-reported) population; this is a technical demo, not a clinical tool.

## Known limitations to state in the report
Self-reported and cross-sectional; US adults only; survey weights not used; age top-coded at 80; 2024 file modified by CDC (some questions removed, Tennessee excluded); undiagnosed diabetes counted as negative; no causal claims; no hypertension or cholesterol variables in the 2024 file; comorbidity effects (kidney, cardiovascular) may be overstated because positives are people already diagnosed and living with the disease longer (spectrum bias / reverse causation); row-level random split ignores the survey's complex sampling design.

## AI routing (effort: Low = no thinking, Medium = thinking on, High = thinking + self-check)
- Opus 5.5, High: problem framing and leakage audit, cleaning-rule review, modelling protocol, interpreting results, report review, viva.
- Sonnet 5.5, Medium: most code (cleaning, features, CV, tuning, calibration, API, report drafts).
- Haiku 5.5 / Gemini Flash 3.8, Low: boilerplate, Docker, debugging first pass, formatting.
- Gemini Pro 3.1: codebook extraction (attach PDF), independent code review, whole-report consistency check.
- Flash-lite 3.5: English polish, references.
Use a new chat per work block; paste real outputs (df.info(), tracebacks), never the dataset.

## Environment
VS Code connected to Google Colab Pro runtime; heavy steps (read XPT, model comparison, Optuna, SHAP, bootstrap) run there. Keep code in git (GitHub, private repo nmq231293/diabetes-risk-screening), data and outputs on Google Drive: Colab local disk is wiped when the runtime ends. Pin library versions from requirements.txt so models trained on Colab load locally and in Docker. Local machine has 16 GB RAM, usually 80% used: use usecols, float32, Parquet, low n_jobs.
Colab notes: userdata.get (Secrets) only works in the Colab web UI, not from VS Code; in VS Code, paste the read-only GitHub token with getpass and strip it from .git/config after clone. Drive data root: /content/drive/MyDrive/diabetes-risk-screening/data (set via DR_DATA_ROOT). The setup cell in 01_eda.ipynb clones or pulls with the token and drops stale diabetes_risk modules, so no kernel restart is needed after a pull.
Claude can edit repo files directly on the user's machine (folder D:\Learning\Project\diabetes-risk-screening, access granted per chat); notebooks it writes overwrite the local copy. The repo copy of this file is synced from the Project copy (Project is the master).

## Current status (update at the end of every work session)
- Done (main chat): ingestion, codebook vs file comparison, data dictionary + variable audit, feature lists, label (D1) + stratified split (D3), missing-code map + cleaning.py, EDA on train run on Colab (results in Data facts).
- Done (API chat, 2026-10-11): src/diabetes_risk/api/ (schemas.py, mapper.py, service.py, main.py), frontend/ (index.html, app.js, style.css; disclaimer; numbers only from the API), tests/test_api_mapper.py, test_api_service.py (DUMMY pipeline on SYNTHETIC rows), test_api_roundtrip.py (skipped until models/champion.joblib and processed/test.parquet exist), Dockerfile, docker-compose.yml, requirements-api.txt, .dockerignore, Makefile.
- Local test run (user machine, `make test`, 2026-10-12): 327 passed, 1 skipped (the round-trip test), 1 warning (StarletteDeprecationWarning about httpx in fastapi.testclient; harmless for now).
- Decided 2026-10-11 (API chat, user approved): Docker base python:3.12-slim (numpy 2.5.3 and scipy 1.18.1 have no Python 3.11 wheels); Docker installs requirements-api.txt (UTF-8 runtime pins, same versions as requirements.txt); form accepts BRFSS-native units; .dockerignore keeps data/ out of the build context.
- Done 2026-10-14: SHA-256 of local XPT verified; eda_train.json + 4 EDA figures copied to reports/; EDA decisions logged; Day 2 code (plausibility.py, funnel.py, features/builder.py, features/preprocessors.py, modeling/pipelines.py, modeling/sanity.py, tests/test_features.py, notebooks/02_preprocessing.ipynb). Test run in Claude's sandbox: 345 passed, 1 skipped.
- Done 2026-10-15/16: 02_preprocessing.ipynb re-run on Colab (funnel identical, LR means identical); local `make test` 345 passed, 1 skipped; Docker Desktop installed, `docker compose up --build` works and the web page opens. API form now enforces the plausibility rules (main chat, 361 passed in Claude's sandbox).
- Done 2026-10-16: local `make test` 361 passed, 1 skipped; Day 2 + API change committed and pushed; Docker rebuilt.
- Done 2026-10-16: API chat reviewed and logged the API plausibility change; drink caps (AVEDRNK4, DRNK3GE5 <= 30) confirmed. Cosmetic: 422 messages show a "Value error, " prefix in the UI (app.js could strip it). The web form disables submit while no model is loaded; the BMI 422 was verified in Claude's sandbox with no model (FastAPI validates the body before the not-ready check).
- Open for Day 6: models/champion.joblib is git-ignored, so a Hugging Face Space built from git has no model (choose git LFS in the Space repo or download at startup).
- Done 2026-10-16 (code only, no results yet): Day 3 code. modeling/zoo.py (7 models, fixed untuned hyperparameters; imbalance none/class_weight/SMOTE; SMOTE via imblearn Pipeline, tree pipelines add median impute + indicators before SMOTE), modeling/selection.py (shared materialised folds + fold_fingerprint, CV + train metrics mean/SD/folds, paired fold differences with Nadeau-Bengio corrected t, checkpointed/resumable JSON, zoo rounds 1-2, feature ablation 2x2, imbalance ablation, learning curve + PNG), make_model_pipeline(sampler=...), config `model_selection` (n_jobs = threads per model, cv_n_jobs = folds in parallel; notebooks set 5 folds x 1 thread on 8-core Colab High-RAM, learning curve n_jobs = all cores; parallel vs sequential gave identical fold PR-AUC in Claude's sandbox) + paths.metrics_dir, tests/test_model_selection.py, notebooks 03 (feature ablation: lr + lgbm) and 04 (round 1, round 2, imbalance: lr + round-2 winner, learning curve). Claude's sandbox: 55 passed, 2 skipped (features, cleaning, model selection); smoke run on a 20k train subsample and a full-train timing run (rf + lgbm 5-fold, ~1 GB peak RAM); no metrics from these runs are used.
- Done 2026-10-16: Day 3 run on Colab (results in docs/decision_log.md, 2026-10-16 Day 3 entry). Round 2 (full train) CV PR-AUC lgbm 0.4177, xgb 0.4167, hgb 0.4158 (all within 0.002, practically equivalent); round 1 lr 0.3881, rf 0.4012, tree 0.3475, dummy 0.1452. Engineered features: no effect. Group B removal: PR-AUC -0.021 (LR) / -0.024 (LightGBM). class_weight: ranking unchanged, Brier ~0.10 -> ~0.18 (D5 confirmed). SMOTE with LightGBM was a no-op artefact (trees isolate synthetic rows with fractional binary values). Learning curve flattening at full train.
- Decided 2026-10-16 (user approved): RF added to round 2 (run the "Round 2 completion" cell in 04, updates model_zoo_round2.json); champion uses engineered=False (BMI still built); group B stays in the main model, B-free model reported as sensitivity analysis. Local `make test` 392 passed, 3 skipped; Day 3 committed and pushed.
- Done 2026-10-16 (code only, no results yet): Day 4a code. modeling/tuning.py (candidate rule, Optuna TPE search 40 trials x 3-fold on a shared 150k subsample, trial 0 = Day 3 default, resumable SQLite copied to Drive; 5-fold full-train re-evaluation of tuned + default configs on the Day 3 folds with OOF saved; one-SE rule with Nadeau-Bengio SE and total leaves as complexity; group B ablation on the tuned champion), modeling/calibration.py (IsotonicCalibrator stored as JSON breakpoints, cross-fitted evaluation, reliability plot, CalibratedPipeline wrapper for the 4b bundle), evaluation/thresholds.py (screening sensitivity >= 0.80, balanced = Youden, fold spread, risk-band table), modeling/freeze.py (day4a_frozen_config.json with content hash), config sections tuning/calibration/thresholds/risk_bands, tests/test_day4a.py (21 tests, synthetic data), notebook 04 "Day 4a" cells. Protocol pre-registered in docs/decision_log.md (2026-10-16 Day 4a protocol). Claude's sandbox: all tests pass except 3 frontend tests that need frontend/ (not copied to the sandbox).
- Done 2026-10-16: Day 4a run on Colab (results in docs/decision_log.md, "Day 4a results"). RF excluded by the within-noise rule (0.4097 vs lgbm 0.4177). Tuning changed CV PR-AUC little at full size (lgbm +0.0001, xgb +0.0006, hgb +0.0021) but cut overfitting. One-SE champion: xgb|tuned (CV PR-AUC 0.4175, fewest leaves). Group B ablation on tuned xgb: PR-AUC -0.0234. Raw OOF already well calibrated; cross-fitted isotonic did not improve Brier and maps the extremes to exactly 0 and 1. Youden threshold = screening threshold (0.142 vs 0.147). Strict-JSON fix for the frozen config (XGBoost missing=NaN): step 6 must be re-run.
- Decided 2026-10-16 (user approved): raw probabilities (no calibrator), second threshold high_specificity (OOF specificity >= 0.90), moderate/high band edge = screening threshold. Logged in docs/decision_log.md.
- Done 2026-10-16 (code only, not run on real data): Day 4b. modeling/bundle.py (pinned-version check, refit, metadata), evaluation/test_evaluation.py (one-time test run with guard, baselines, bootstrap, calibration, operating points, bands, subgroups, permutation importance, TreeSHAP, figures), evaluation/clinical_checks.py, api/check_bundle.py, Dockerfile.train + requirements-train.txt + docker-compose `trainer` service (profile tools), tools.mk targets refreeze/bundle/bundle-check/test-eval/clinical-checks (Makefile is write-protected for Claude: run `make -f tools.mk <target>`), xgboost-cpu==3.4.1 in requirements-api.txt, API thresholds `screening` + `high_specificity`, tests/test_day4b.py. Claude's sandbox: full suite passes on Python 3.13 and on a Python 3.12 env with exactly requirements-api + requirements-train (simulated Docker); full-size synthetic run (362k/91k rows): bundle 35 s, test evaluation about 6 min on 2 cores, peak RAM about 1.1 GB.
- Done 2026-10-16: Day 4b run locally in the trainer image (results in docs/decision_log.md, "Day 4b results"). Test PR-AUC 0.4204 (0.4116-0.4298), ROC-AUC 0.8135, Brier 0.1022 (CV 0.4175 / 0.8127 / 0.1024); beats LR all inputs by +0.0244 PR-AUC; calibration slope 1.029, CITL 0.0003; screening sensitivity 0.8015; clinical checks all passed. Fairness finding: under-prediction for Black NH (+0.043 CITL), Other race NH, Hispanic; low sensitivity in 18-34 with one global threshold. Test set used once (runs list in test_evaluation.json).
- Fix 2026-10-16: Linux-built bundle failed to load on Windows (XGBoost memory-snapshot pickle). PortableXGBClassifier + `make -f tools.mk reserialize` (no refit, identical predictions, no new test run).
- Done 2026-10-16: bundle reserialized (sha cc50be4a…), check_bundle ready with no warnings, local `make test` 433 passed, 2 skipped (round-trip test passes on the real model). Fairness gap handled as option (a): limitation, D7 unchanged.
- Next: commit + push Day 4 (models/*.joblib stays git-ignored); new chat for Day 5-6 (API on the real model, frontend wording, HF Space model delivery, README, model_card.md, fresh-clone verify); then Day 7 report.
- Open decisions: Hugging Face Space model delivery (git LFS vs download at startup), Day 6. Decided 2026-10-11: validate rows + required columns instead of a fixed column count; baseline LR uses age+BMI+sex; group M stays out of the model for now; variable-audit flags resolved by Claude on the user's request; row identity is (_STATE, SEQNO); missing-code map built before EDA; model input = raw BRFSS-coded `features.use` columns with decoding inside the pipeline.
