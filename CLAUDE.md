# CLAUDE.md

Instructions for Claude Code in this repo. Current status and the to-do list are in `docs/HANDOFF.md`, the full
history is in `PROJECT_CONTEXT.md` and every data/modelling decision is in `docs/decision_log.md`. Read `docs/HANDOFF.md`
at the start of a session.

## Project in one paragraph
Diabetes risk screening from CDC BRFSS 2024 (457,670 rows). Classical ML only (scikit-learn pipeline, XGBoost champion,
no deep learning), FastAPI + vanilla HTML/JS frontend, Docker. It started as a course capstone and is now being finished
as a **portfolio project**. The model is frozen and the test set has already been used once (see "Hard rules").

## Working setup
The maintainer is learning ML and is not a full-time developer, so explain tooling steps briefly. Windows, VS Code, Docker
Desktop; heavy compute runs on Google Colab, with data and outputs on Google Drive. GitHub: `nmq231293/diabetes-risk-screening`.

## Language and style
- Talk to the user in **English**.
- All code, identifiers, docstrings, comments, commit messages and reports in English.
- Files: short work-project comments, type hints, one-line docstrings. Long explanations go in chat, not in files.
- ML topics (models, metrics, leakage, calibration, thresholds, evaluation): explain in depth in chat (what, why, how,
  alternatives, common traps) and end the step with 2-3 check questions.
- Non-ML topics (API, frontend, Docker, deploy, CI): short how-to; warn only about real risks.

## Honesty rules
- State limitations and risks plainly. Never quote a performance number that has not been run.
- Every number in README, model card, report or frontend comes from `reports/metrics/*.json`, `data/manifests/*.json`
  or `models/*.json`. If a number is missing, write `[MISSING: ...]`; never estimate.
- Flag leakage, overfitting or test-set misuse immediately.
- Do not change decisions D1-D8 (table in `PROJECT_CONTEXT.md`) without giving the reason and asking first.
- If `PROJECT_CONTEXT.md` or the decision log contradicts what the user says, ask instead of choosing.

## Hard rules (ML protocol)
1. The test set (`data/processed/test.parquet`) was used once on 2026-10-16 (`reports/metrics/test_evaluation.json`,
   `runs`). Do not evaluate on it again, do not tune, retrain or re-threshold based on it. `make -f tools.mk test-eval`
   refuses a second run; do not bypass the guard. Showing or reformatting the saved results is fine.
2. Any change to the model, features, threshold or calibrator = a new model version: log it in `docs/decision_log.md`
   first and ask the user. Re-running the round-trip test (50 test rows through the API vs `predict_proba`) is allowed:
   it checks code equivalence, not performance.
3. Logic lives in `src/diabetes_risk/`; notebooks only call it.
4. Missing codes are per variable (`configs/missing_codes.yaml`); never a global replace of 7/9/77/99.
5. Primary metric PR-AUC with CIs; never headline accuracy.
6. This is a technical demo, not a medical device; keep the disclaimer wherever predictions are shown.

## Environment constraints
- Local machine: 16 GB RAM, usually ~80% used. Prefer `usecols`, float32, Parquet, low `n_jobs`. Anything heavy goes
  to Colab (data root `/content/drive/MyDrive/diabetes-risk-screening/data`, set via `DR_DATA_ROOT`).
- Do not propose paid services.
- Reference runtime is the Docker image (Python 3.12, exact pins in `requirements-api.txt` / `requirements-train.txt`).
  The local `.venv` is Python 3.14, so loading the bundle there is not the reference check; use `make -f tools.mk bundle-check`.
- `models/champion.joblib` (0.4 MB) is tracked; other `*.joblib` files are ignored. Never commit data (`data/raw`, `data/interim`, `data/processed`).
- Commands run in PowerShell; give PowerShell-compatible commands (no bash-only syntax) when the user runs them.

## Commands
```
make test                          # pytest (data/bundle tests skip when files are absent)
make up / make down                # docker compose (API at http://127.0.0.1:7860)
make -f tools.mk smoke             # smoke-test the running API
make -f tools.mk model-card        # regenerate docs/model_card.md + models/display_facts.json from JSON
make -f tools.mk verify            # tests + model-card freshness + bundle load in the API image
make -f tools.mk fresh-clone       # tests in a clean clone
make -f tools.mk space-export      # build/space/ for a Hugging Face Docker Space
```

## Workflow
- Ask before: pushing, deleting files, making the repo public, creating accounts or deploying anywhere.
- Commit in small, descriptive commits; the user pushes unless they say otherwise.
- At the end of each session, append a dated line to "Current status" in `PROJECT_CONTEXT.md` (append, never rewrite)
  and tick items in `docs/HANDOFF.md`. The repo copy of `PROJECT_CONTEXT.md` is now the master copy.
