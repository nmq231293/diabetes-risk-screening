# Diabetes risk screening (capstone)

Estimates the probability of *self-reported diagnosed diabetes* from 32 survey questions, using CDC BRFSS 2024 data.
Classical ML only (scikit-learn pipeline, XGBoost), served by FastAPI with a static web form, packaged with Docker.

> **Technical demo, not a medical device.** It cannot diagnose or rule out diabetes. See [docs/model_card.md](docs/model_card.md)
> for intended use, data, test-set results, subgroup results and limitations (generated from `reports/metrics/*.json`).

## Quick start (API only, no data needed)

The frozen model bundle is `models/champion.joblib` (git-ignored) with `models/metadata.json` and `models/display_facts.json`.
Without the bundle the API starts in "not ready" mode and says why at `/health/ready`.

```bash
docker compose up --build        # http://127.0.0.1:7860  (form at /, docs at /docs)
python scripts/smoke_api.py      # checks /health/ready, /model-info and /predict on sample profiles
```

Without Docker (Python 3.12, `pip install -r requirements-api.txt`):

```bash
python -m uvicorn diabetes_risk.api.main:app --app-dir src --port 7860
```

Endpoints: `GET /health/live`, `GET /health/ready`, `GET /model-info`, `POST /predict`, static form at `/`.

## Development

```bash
pip install -r requirements-api.txt -r requirements-train.txt   # exact pins; models must be loaded with the same versions
make test                            # pytest; tests that need data or the bundle skip when they are absent
make -f tools.mk verify              # tests + model-card freshness + bundle load in the API image
make -f tools.mk fresh-clone         # clone the committed repo to a temp dir and run the tests there
```

Targets in `Makefile`: `test`, `test-api`, `run`, `docker-build`, `docker-run`, `up`, `down`.
Targets in `tools.mk` (use `make -f tools.mk <target>`, or add `include tools.mk` to `Makefile`):

| Target | What it does |
|---|---|
| `trainer` | Build the pinned trainer image (`Dockerfile.train`) |
| `refreeze` | Re-freeze champion config, calibration check and thresholds from saved out-of-fold predictions (train only) |
| `bundle` | Refit on all train rows and write `models/champion.joblib` + `metadata.json` |
| `bundle-check` | Load the bundle with the API image (same code as `/health/ready`) |
| `test-eval` | Evaluate on the sealed test set. **Used once**; a second run with another bundle is refused |
| `clinical-checks` | Profile-level sanity checks (change one answer, check the direction) |
| `reserialize` | Convert an existing XGBoost bundle to the portable format (same predictions) |
| `smoke` | Smoke-test a running API |
| `model-card` | Regenerate `docs/model_card.md` and `models/display_facts.json` from the metric files |
| `space-export` | Build `build/space/` for the Hugging Face Docker Space |
| `fresh-clone` | Run the tests in a clean clone |
| `verify` | Everything above that is cheap, in one command |

## Reproducing the model

Data and training run on Google Colab (heavy steps) with the same pinned versions as the Docker images. Order:
ingestion (`ingestion/xpt_to_parquet.py`) -> label and stratified split (`preprocessing/`) -> model comparison and tuning
(`modeling/`) -> `make -f tools.mk refreeze bundle test-eval clinical-checks model-card`. Design decisions D1-D8 and
every change after the freeze are in [docs/decision_log.md](docs/decision_log.md). Raw BRFSS files and processed
Parquet files are not in git (`data/raw`, `data/processed`, `data/interim`).

## Deploy to a Hugging Face Docker Space

The bundle is under 1 MB, so it is committed to the Space repo as a normal file (no Git LFS, no download at startup,
no extra service). `scripts/export_space.py` verifies the bundle hash first.

```bash
make -f tools.mk space-export
cd build/space
git init && git add . && git commit -m "Deploy"
git remote add space https://huggingface.co/spaces/<user>/<space-name>
git push --force space HEAD:main     # use a Hugging Face access token with write scope as the password
```

Re-run the export and push again after any change to the code or the bundle. The Space `README.md` (front matter with
`sdk: docker`, `app_port: 7860`) comes from `docs/space_README.md`.

## Repository layout

```
configs/        base.yaml (paths, feature lists, plausibility rules), missing_codes.yaml (BRFSS code maps)
data/           manifests/ (tracked); raw/, interim/, processed/ (git-ignored)
docs/           decision_log.md, data_dictionary.md, model_card.md (generated), space_README.md
frontend/       index.html, app.js, style.css (static form; every number comes from the API)
models/         champion.joblib (ignored), metadata.json, display_facts.json
reports/        metrics/*.json (source of every number in the model card)
scripts/        smoke_api.py, export_space.py, fresh_clone_check.py
src/diabetes_risk/
  ingestion/      XPT -> Parquet
  preprocessing/  cleaning, plausibility, labels, split
  features/       feature builder and preprocessors
  modeling/       zoo, tuning, selection, freeze, bundle, portable XGBoost wrapper
  evaluation/     EDA, thresholds, test evaluation, clinical checks, model card
  api/            schemas, mapper (form <-> BRFSS codes), service (bundle loading), main (FastAPI)
tests/          pytest suite (synthetic data; real-bundle tests skip when files are missing)
```
