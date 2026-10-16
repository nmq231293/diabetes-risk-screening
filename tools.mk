# Day 4b one-off jobs in the pinned trainer image. Use `make -f tools.mk <target>`,
# or add the line `include tools.mk` at the end of Makefile.
.PHONY: trainer refreeze reserialize bundle bundle-check test-eval clinical-checks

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
