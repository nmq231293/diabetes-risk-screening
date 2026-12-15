# Handoff: finishing the project as a portfolio piece

Written 2026-12-15 when work moved from claude.ai chats to Claude Code. Rules for Claude are in `CLAUDE.md`; full
history in `PROJECT_CONTEXT.md`; decisions in `docs/decision_log.md`. Update the checkboxes below as items close.

## 1. Where things stand

The project was paused on 2026-10-16 after Day 5-6. The repo state was checked on 2026-12-15:
- Day 1-4 (data, features, model selection, tuning, one-time test evaluation) and Day 5-6 (API on the real model,
  frontend, model card, Space export scripts, README) are done and committed.
- Update, end of 2026-12-15: browser demo, notebook 05, decision curve, CI workflow and README are done. The repo is
  public and the demo is live at https://nmq231293.github.io/diabetes-risk-screening/. The written report
  (`docs/report.md`) was added the same day. Not done: external validation on BRFSS 2025.

### What exists
| Area | Where | Notes |
|---|---|---|
| Data pipeline | `src/diabetes_risk/{ingestion,preprocessing}` | XPT -> Parquet (SHA-256 manifest), label D1, stratified 80/20 split D3, per-variable missing codes, plausibility rules |
| Features | `src/diabetes_risk/features` | `RiskFeatureBuilder` (BMI from WEIGHT2/HEIGHT3), linear and tree preprocessors |
| Model selection | `src/diabetes_risk/modeling` | 7-model zoo, shared 5-fold CV, ablations, Optuna tuning, one-SE rule, freeze, bundle, portable XGBoost wrapper |
| Evaluation | `src/diabetes_risk/evaluation` | thresholds, one-time test evaluation (bootstrap CIs, baselines, subgroups, SHAP, permutation importance), clinical checks, model card generator |
| API + frontend | `src/diabetes_risk/api`, `frontend/` | `/health/live`, `/health/ready`, `/model-info`, `POST /predict`; form in BRFSS-native units; disclaimer |
| Packaging | `Dockerfile`, `Dockerfile.train`, `docker-compose.yml`, `tools.mk` | API image python:3.12-slim, port 7860, UID 1000 |
| Docs | `README.md`, `docs/report.md`, `docs/model_card.md` (generated), `docs/decision_log.md`, `docs/data_dictionary.md`, `docs/variable_audit.csv` | |
| Results | `reports/metrics/*.json` (18 files), `reports/figures/*.png` (10 files) | source of every number |
| Model | `models/champion.joblib` (tracked, about 0.4 MB), `models/metadata.json`, `models/display_facts.json` | `xgb_tuned` v1.0.0, raw probabilities (no calibrator) |
| Tests | `tests/` (10 files) | last runs: local `make test` 433 passed, 2 skipped (2026-10-16); fresh clone in sandbox 440 passed, 4 skipped |

### Headline results (copied from `reports/metrics/test_evaluation.json`; re-check before publishing)
Test set: 90,649 rows, 13,162 positives, prevalence 0.1452. Used once (2026-10-16T15:19Z).

| Model | PR-AUC (95% CI) | ROC-AUC | Brier |
|---|---|---|---|
| Champion (tuned XGBoost) | 0.4204 (0.4116-0.4298) | 0.8135 | 0.1022 |
| LR, all inputs | 0.3961 (0.3873-0.4048) | 0.8037 | 0.1045 |
| LR, age + BMI + sex | 0.2920 (0.2852-0.2989) | 0.7356 | 0.1140 |
| Dummy (prevalence) | 0.1452 | 0.5000 | 0.1241 |

CV reference (train, 5-fold): PR-AUC 0.4175, ROC-AUC 0.8127, Brier 0.1024. Calibration slope 1.029, CITL 0.0003.
Screening threshold 0.137: sensitivity 0.80, specificity 0.67, PPV 0.29, 40% flagged.
High-specificity threshold 0.305: sensitivity 0.44, specificity 0.90, PPV 0.43.
Fairness finding (kept as a stated limitation, D7 unchanged): risk under-predicted for Black non-Hispanic, Other race
non-Hispanic and Hispanic respondents; low sensitivity at age 18-34 with one global threshold.

Added 2026-12-15: browser demo in `static_demo/` + `src/diabetes_risk/static_demo.py` (`make -f tools.mk static-demo`,
`static-check`), `evaluation/decision_curve.py`, `evaluation/saved_results.py`, `.github/workflows/tests.yml`. Fresh clone in
a clean `python:3.12-slim` container: 464 passed, 4 skipped.

## 2. Things to know before touching anything

- **Test set is spent.** No new test evaluation, no tuning or threshold change based on it. See `CLAUDE.md` "Hard rules".
- **Bundle hash:** `test_evaluation.json` records the pre-reserialization hash `795f5d71…`; the current bundle is the
  reserialized one (`cc50be4a…`, identical predictions). `ModelService` accepts both. Reason: a Linux-pickled XGBoost
  model failed to load on Windows, fixed by `PortableXGBClassifier` + `make -f tools.mk reserialize`.
- **Environments differ:** Docker/pins = Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1, xgboost 3.4.1.
  Colab used Python 3.13 / pandas 2.2.3 for Day 3-4a search. The local `.venv` is Python 3.14. Docker is the reference.
- **Local data present:** `data/interim/brfss2024_raw.parquet`, `data/interim/oof/`, `data/processed/` (train/test).
  Raw XPT and the master copies are on Google Drive.
- **Makefile vs tools.mk:** the old chat tool could not write `Makefile`, so extra targets live in `tools.mk`.
  Claude Code can edit it; adding `include tools.mk` to `Makefile` is optional (ask first).
- **Empty files (resolved 2026-12-15):** notebooks 05 and 06 were 0-byte files
  tracked in git (invalid JSON; GitHub shows an error for them).
- **Secrets:** a pattern scan of the full git history on 2026-12-15 found no GitHub, Hugging Face or AWS token strings.
  Colab tokens were entered with `getpass` and never stored.
- **Hugging Face:** the course submission used a placeholder *Static* Space because Docker/Gradio Spaces were shown
  as paid on the user's account. Hugging Face's docs (checked 2026-12-15) now say that Spaces running on compute
  (Gradio or Docker) need a paid plan, and only Static Spaces are free. The Docker
  Space export was therefore removed on 2026-12-15 (it is still in the git history).

## 3. To-do for the portfolio (suggested order)

Items marked **[ask]** need the user's decision before any work.

### P0: confirm the current state still works
- [x] `make test` locally; `docker compose up --build`, then `make -f tools.mk smoke`; open http://127.0.0.1:7860 and try the form.
      Done 2026-12-15: 442 passed, 2 skipped (local Python 3.14); fresh clone 440 passed, 4 skipped; image builds, smoke
      test passes; the form was submitted for two invented people and shows the same probabilities as the API.
- [x] `make -f tools.mk verify` (tests + model-card freshness + bundle load in the API image). Done 2026-12-15 by running
      its three parts separately: the target itself fails in PowerShell (see below).
- [x] Screenshots for the README: `docs/images/{home,form,result,evidence}.png` (2026-12-15, redesigned page).

Found during P0:
- [x] Feet/Inches inputs were visible before a unit was chosen (fixed; a test now guards the `[hidden]` rule).
- [x] "About N in 100" restated the prediction as if it were observed. The page now shows the observed rate of the matching
      calibration group (`reliability` in `models/display_facts.json`).
- [x] `make -f tools.mk verify` failed in PowerShell (POSIX shell syntax); fixed.
- Note: `python` on PATH is 3.15 without the project packages; activate `.venv` before `make test`.

### P1: deployment (decided 2026-12-15: route B, live)
FastAPI + Docker stay in the repo as the reference version.
- [x] Model and rules exported to `model.json`; JavaScript engine; parity report `reports/metrics/browser_parity.json`
      (train rows, invented and broken forms; no mismatch in bands, cut-offs or rejected fields).
- [x] Published on GitHub Pages 2026-12-15 (live files identical to a local build; three examples, blank form and
      phone layout checked; no requests to other sites). The `demo` job in `.github/workflows/tests.yml` deploys after the tests
      pass, once the repo is public and Settings > Pages > Source is "GitHub Actions". README already links to it.
- [x] Removed `scripts/export_space.py`, `docs/space_README.md` and the `space-export` target (user's OK, 2026-12-15).

Options considered; all had to stay free:
- **A. Free Docker host + Static Space as landing page.** Keep the existing static Space link; it links to the live API
  on a free container host. Candidates must be checked for a current free tier with no card required (free tiers
  change often). Expect cold starts.
- **B. Fully static demo (no server).** Run the model in the browser so it can live on the free Static Space or GitHub
  Pages: either export the XGBoost booster to JSON and port decoding + BMI + feature building to JS, or use Pyodide.
  Needs a parity test vs Python `predict_proba` on many rows (same idea as the round-trip test). Most work, but no
  hosting cost or cold start, and a good engineering story.
- **C. No live demo.** README with screenshots/GIF and "run it locally with one `docker compose up`".

- [x] Demo page in English, Vietnamese and Chinese, with six one-click sample people (2026-12-15).
- [ ] Translations read by a fluent speaker: Vietnamese, Chinese (`frontend/languages.js`).

### P1: make it presentable on GitHub
- [x] LICENSE: MIT, `Copyright (c) 2026 Quan Nguyen` (decided 2026-12-15). `LICENSE` is done.
- [x] GitHub repo public since 2026-12-15 (new repo with the cleaned history; the old one stays private).
      Done 2026-12-15, locally: full backup (git bundle next to the project folder, restore tested); author email replaced
      and old personal section of `CLAUDE.md` dropped in all commits; final files identical to the backup.
      Pushed normally to a new repo, no force-push: GitHub can keep replaced commits reachable by hash after one.
      Never make `diabetes-risk-screening-old` public or share the backup: both still have the old author email.
      Scan of the tracked files on 2026-12-15: no tokens, email addresses or personal local paths; notebooks read Colab tokens
      with `getpass` and only show generic Drive paths. New commits use the noreply address (repo-local git config).
- [x] `models/champion.joblib` committed; README has the SHA-256 and the joblib warning.
- [x] Notebook 05 filled (read-only, from saved JSON); empty notebook 06 deleted.
- [x] README rewritten; its results block is generated and tested for freshness.
- [x] GitHub Actions workflow (`.github/workflows/tests.yml`): the same steps pass locally in a clean Linux container;
      first GitHub runs on 2026-12-15 passed (`pytest`, `docker`, then `demo`).

### P2: written report / case study
- [x] `docs/report.md`, 2026-12-15: full course-style report (user's choice), in the section order of the course template.
      Written by hand from the saved JSON, so it is not regenerated: update it if a metrics file or the model version changes.
      The template PDF is someone else's document and stays out of the repo.
- [ ] Optional: the template's "Reflection on Individual Learning" is replaced by neutral project lessons (section 6.2); a
      personal version has to come from the maintainer.

Original notes:
- The course template is `Report-Sample.pdf` in the claude.ai Project (not in the repo): 1 Intro, 2 EDA,
  3 Experimental Design, 4 Predictive Modelling, 5 Evaluation + 5.7 Deployment, 6 Conclusion, 7 References, appendices.
  For a portfolio this could instead be a shorter case study (`docs/report.md` or a blog-style page). Copy the PDF into
  `docs/` if the template is still wanted.
- Every number from JSON; `[MISSING: ...]` when absent; limitations list is in `PROJECT_CONTEXT.md`
  ("Known limitations to state in the report").
- Suggestion: a short "How this was built" note (AI-assisted development; design decisions and their reasons in the
  decision log). Reviewers often ask, and the user should be able to explain every decision in the log.

### P3: optional upgrades (only if time allows; each is a new experiment, log it first)
- External validation on BRFSS 2025 (D2 stretch): same frozen model, new year, different state mix. Check the 2025
  codebook for renamed/removed variables first. This is a valid evaluation because 2025 is new data, not the old test set.
- PSI drift report between 2024 train and 2025 (would be a new notebook 06).
- Subgroup-specific threshold analysis as a discussion item (not deployed without a new decision).

### Project audit (2026-12-15)
Checked and sound: no row or person overlap between train and test, no leakage or evaluation-only column among the
features, one test run, matching hashes from frozen config to bundle, results table equal to the JSON.

Fixed in the audit: the 2026-10-16 API validation change had never been logged; `requirements.txt` listed a Windows-only
package without a platform marker; the model card said "at the same answers" about group averages.

Suggested next, most useful first:
- [x] GitHub Actions running the tests on every push.
- [x] Decision curve (net benefit) for the model against "test everyone" and the age + BMI + sex baseline, on the saved
      train out-of-fold predictions. It answers the clinical question ROC-AUC does not; no test-set use.
- [ ] External validation on BRFSS 2025 (P3): stopped 2026-12-15 by the user before any result. Protocol and codebook
      comparison are in `docs/decision_log.md`; 2025 no longer asks the teeth question (`RMVTETH4`).
- [x] `PROJECT_CONTEXT.md` tidied for the public repo (the status log is unchanged).
- Minor: notebook 04 was re-run out of order in places and notebook 00 has one cell never run; the saved JSON files are
  the source of every number, so results are not affected.

## 4. Open questions left from the course chats
Comprehension questions the user had not answered (useful for interviews): 2 from Day 1 and 3 from Day 5-6. Their
text is in the claude.ai chats, not here; Claude Code can ask fresh ones on PR-AUC vs ROC-AUC, the one-SE rule,
why no calibrator was shipped, threshold choice and the fairness gap.

## 5. Suggested first message in Claude Code
> Read CLAUDE.md and docs/HANDOFF.md. Then run the P0 checks with me (tell me the PowerShell commands to run where
> Docker is needed), and after that ask me the [ask] decisions in P1 one by one before changing anything.
