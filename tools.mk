# Day 4b one-off jobs in the pinned trainer image. Use `make -f tools.mk <target>`,
# or add the line `include tools.mk` at the end of Makefile.
.PHONY: trainer refreeze reserialize bundle bundle-check test-eval clinical-checks smoke model-card space-export fresh-clone verify static-demo static-check

trainer:
	docker compose build trainer

# Day 4a steps 4-6 from saved OOF + JSON (train only): data/interim/oof/oof_train_5fold.parquet must exist.
refreeze: trainer
	docker compose run --rm trainer python -m diabetes_risk.modeling.freeze

bundle: trainer
	docker compose run --rm trainer python -m diabetes_risk.modeling.bundle

# Load the bundle with the API image itself (same code path as /health/ready).
bundle-check:
	docker compose build api
	docker compose run --rm --no-deps api python -m diabetes_risk.api.check_bundle

# The sealed test set is used here, once. Re-running with a different bundle is refused.
test-eval: trainer
	docker compose run --rm trainer python -m diabetes_risk.evaluation.test_evaluation

clinical-checks: trainer
	docker compose run --rm trainer python -m diabetes_risk.evaluation.clinical_checks

# Convert an existing XGBoost bundle to the portable format (same booster, identical predictions, no refit).
reserialize: trainer
	docker compose run --rm trainer python -m diabetes_risk.modeling.bundle --reserialize

# Day 5-6 (light jobs run in the local Python environment; no Docker needed).
PY ?= python
export PYTHONPATH := src

# Smoke test of a running API (start it with `make up`): /health/ready, /model-info, /predict on sample profiles.
smoke:
	$(PY) scripts/smoke_api.py --url http://127.0.0.1:7860

# Regenerate docs/model_card.md, models/display_facts.json and the README results from reports/metrics/*.json.
model-card:
	$(PY) -m diabetes_risk.evaluation.model_card
	$(PY) -m diabetes_risk.evaluation.saved_results

# Build build/space/ (code + frozen bundle, no Git LFS) for the Hugging Face Docker Space.
space-export:
	$(PY) scripts/export_space.py

# Browser-only demo: build/static/ works on any static host; static-check compares JS with Python (needs Node.js).
static-demo:
	$(PY) -m diabetes_risk.static_demo build

static-check:
	$(PY) -m diabetes_risk.static_demo check

# Clone the committed repo to a temp dir and run the tests there (data absent: those tests skip).
fresh-clone:
	$(PY) scripts/fresh_clone_check.py

# One command before a release: tests, card freshness, bundle load in the API image.
verify:
	$(PY) -m pytest -q
	$(PY) -m diabetes_risk.evaluation.model_card --check
	$(PY) -m diabetes_risk.evaluation.saved_results --check
	$(MAKE) -f tools.mk bundle-check
