## Background:
I'm a medical doctor studying Machine Learning.

## Project summary
Diabetes risk screening from CDC BRFSS 2024 (raw XPT, 457,670 rows, 301 columns in the file; the codebook lists 297). Binary classification, calibrated probability + risk band, FastAPI + static frontend, Docker, Hugging Face Space. Course capstone (classical ML, no deep learning). Full plan lives in the 7-day schedule doc; this file is the short version.

## Repo layout (diabetes-risk-screening/)
configs/base.yaml | data/{raw,interim,processed,manifests} | notebooks/00..06 (orchestration only) | src/diabetes_risk/{ingestion,preprocessing,features,modeling,evaluation,api} | frontend/ | models/ | reports/{figures,metrics} | docs/ | tests/ | Dockerfile, Makefile, requirements.txt
Rule: logic in src/, notebooks only call it. All numbers in the report come from reports/metrics/*.json.

Cấu trúc repo:
diabetes-risk-screening/
├── configs/base.yaml            # paths, target, split, seed, feature lists
├── data/
│   ├── raw/                     # LLCP2024.XPT (never edited)
│   ├── interim/                 # cleaned parquet
│   ├── processed/               # train/test splits
│   └── manifests/               # ingestion_manifest.json (sha256, size, date)
├── notebooks/                   # orchestration + narrative only
│   ├── 00_ingestion.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_training_tuning.ipynb
│   ├── 05_evaluation_explainability.ipynb
│   └── 06_monitoring.ipynb      # (Stretch) PSI drift + 2025 external check
├── src/diabetes_risk/
│   ├── config.py
│   ├── ingestion/               # download, checksum, manifest, XPT -> parquet
│   ├── preprocessing/           # BRFSS code cleaning, label creation, validation
│   ├── features/                # RiskFeatureBuilder (sklearn transformer)
│   ├── modeling/                # model zoo, CV, tuning, calibration, bundle I/O
│   ├── evaluation/              # metrics, thresholds, subgroup analysis, plots
│   └── api/                     # schemas.py, service.py, main.py
├── frontend/                    # index.html, app.js, style.css (served by FastAPI)
├── models/                      # champion.joblib + metadata.json
├── reports/                     # figures/, metrics/, final report
├── docs/                        # data_dictionary.md, decision_log.md, model_card.md
├── tests/
├── Dockerfile, docker-compose.yml, Makefile, requirements.txt, README.md

## Design decisions (D1–D8)

| ID | Decision | Rationale |
| --- | --- | --- |
| D1 | Label from `DIABETE4`: code 1 (Yes) = positive; code 3 (No) and code 4 (pre-diabetes/borderline) = negative; drop code 2 (pregnancy only), codes 7, 9 and missing | A real screening tool must distinguish pre-diabetes from diabetes; gestational diabetes is a different condition |
| D2 | Train/test on BRFSS 2024 (raw XPT, 301 columns in the file; the codebook lists 297); use BRFSS 2025 as external validation (Stretch) | 2024 has 457,670 records. 2025 (356,158 records, missing California, Mississippi, Nevada) has a different state mix, so it tests generalization |
| D3 | 80/20 stratified split at the start of Day 1; model selection by 5-fold CV on train only; test set used exactly once | Selecting a model on the test set is the most common cause of inflated results |
| D4 | Primary metric: PR-AUC (average precision). Secondary: ROC-AUC, Brier score, recall/precision at the chosen threshold | Positive class is a minority; probabilities must be trustworthy |
| D5 | Train on natural class ratio; compare against `class_weight` and SMOTE experimentally | Reweighting rarely improves AUC but distorts probabilities |
| D6 | Use only features a user can enter; exclude variables asked only of people with diabetes, and complications | Avoids leakage; the model must be usable in real life |
| D7 | Race/ethnicity is not a feature; used only for subgroup fairness evaluation | Reduces ethical risk while keeping bias checkable |
| D8 | Survey weights (`_LLCPWT`) are not used in training; stated in Limitations | Goal is individual prediction, not population prevalence estimation |

## 7-day plan (deliverable per day)
- Day 1: ingest XPT (+SHA-256 manifest) -> Parquet; variable audit (groups A risk factors, B comorbidities, C diabetes-only/complications = EXCLUDE, D eval-only); create label + 80/20 stratified split (row-level); EDA on TRAIN only.
- Day 2: config-driven cleaning (per-variable missing codes, 88->0 for day counts); BMI cross-check vs _BMI5; cleaning funnel JSON; stateless RiskFeatureBuilder; linear and tree preprocessors; tests incl. "no group-C column in features"; LR sanity check (AUC > 0.90 = suspect leakage).
- Day 3: model zoo (Dummy, LogReg, shallow Tree, RandomForest, HistGB, LightGBM, XGBoost); 5-fold StratifiedKFold(shuffle, seed 42) same folds for all; metrics ROC-AUC, PR-AUC, log loss, Brier, train vs CV; round 1 on 100k subsample, round 2 top-3 on full train; experiments: engineered features ablation, imbalance (none vs class_weight vs SMOTE inside imblearn Pipeline), learning curves.
- Day 4: Optuna on top 2-3 (30-40 trials, 3-fold, 150k subsample, no test); pick champion by one-standard-error rule; OOF predictions -> isotonic calibration -> thresholds (screening sensitivity ~80%, balanced); test evaluated ONCE with 500x bootstrap CI + baselines (Dummy, LR age+BMI+HTN, full LR); SHAP + permutation importance; subgroup audit (sex, age, race, income); save bundle models/champion.joblib + metadata.json.
- Day 5: FastAPI (schemas, service, main), endpoints /health/live, /health/ready, /model-info, POST /predict; round-trip test (50 test rows through API == pipeline.predict_proba); clinical sanity checks; vanilla HTML/JS frontend with disclaimer.
- Day 6: Dockerfile (python:3.11-slim, libgomp1, UID 1000, port 7860), local run, Hugging Face Docker Space, README, model_card.md, fresh-clone `make verify`.
- Day 7: English report following teacher's template numbering (1 Intro, 2 EDA, 3 Experimental Design, 4 Predictive Modelling, 5 Evaluation + 5.7 Deployment, 6 Conclusion, 7 References, appendices); consistency check against JSON; viva rehearsal.

## ML protocol (non-negotiable)
1. Split before any target-aware step; anything that looks at y uses train only.
2. All fitted steps (impute, scale, encode, SMOTE, selection) inside a Pipeline.
3. Test set used once, after model, calibrator and threshold are frozen. Any exception is logged in docs/decision_log.md and the report.
4. Never apply a global replace([7, 9, 77, 99], NaN); missing codes are per variable.
5. Primary metric PR-AUC; report CIs; never headline accuracy.
6. Probabilities are only valid for the BRFSS (US, self-reported) population; this is a technical demo, not a clinical tool.

## Known limitations to state in the report
Self-reported and cross-sectional; US adults only; survey weights not used; age top-coded at 80; 2024 file modified by CDC (some questions removed, Tennessee excluded); undiagnosed diabetes counted as negative; no causal claims.

## AI routing (effort: Low = no thinking, Medium = thinking on, High = thinking + self-check)
- Opus 5.5, High: problem framing and leakage audit, cleaning-rule review, modelling protocol, interpreting results, report review, viva.
- Sonnet 5.5, Medium: most code (cleaning, features, CV, tuning, calibration, API, report drafts).
- Haiku 5.5 / Gemini Flash 3.8, Low: boilerplate, Docker, debugging first pass, formatting.
- Gemini Pro 3.1: codebook extraction (attach PDF), independent code review, whole-report consistency check.
- Flash-lite 3.5: English polish, references.
Use a new chat per work block; paste real outputs (df.info(), tracebacks), never the dataset.

## Environment
VS Code connected to Google Colab Pro runtime; heavy steps (read XPT, model comparison, Optuna, SHAP, bootstrap) run there. Keep code in git (GitHub), data and outputs on Google Drive: Colab local disk is wiped when the runtime ends. Pin library versions from requirements.txt so models trained on Colab load locally and in Docker. Local machine has 16 GB RAM, usually 80% used: use usecols, float32, Parquet, low n_jobs.

## Current status (update at the end of every work session)
- Done: local repo created with full structure, libraries installed, Claude Project + this file created, VS Code <-> Colab Pro connected.
- Not done: ingestion run, codebook download, data dictionary, label + split, EDA.
- Next: Day 1 step 2 (ingestion to Parquet + manifest), then variable audit with Gemini Pro and Opus.
- Open decisions: none.