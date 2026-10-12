.PHONY: test test-api run docker-build docker-run up down

PY ?= python
IMAGE ?= diabetes-risk-screening:dev

test:
	$(PY) -m pytest -q

test-api:
	$(PY) -m pytest -q tests/test_api_mapper.py tests/test_api_service.py tests/test_api_roundtrip.py

run:
	$(PY) -m uvicorn diabetes_risk.api.main:app --app-dir src --reload --port 7860

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 7860:7860 -v "$(CURDIR)/models:/app/models:ro" $(IMAGE)

up:
	docker compose up --build

down:
	docker compose down
