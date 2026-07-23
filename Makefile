.PHONY: setup data train drift pipeline test api docker-up docker-down

setup:
	python3.12 -m venv .venv || python3 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
	cp -n .env.example .env || true

data:
	. .venv/bin/activate && python scripts/generate_data.py

train:
	. .venv/bin/activate && python -m src.train

drift:
	. .venv/bin/activate && python -m src.monitor

pipeline:
	. .venv/bin/activate && python scripts/run_pipeline.py

test:
	. .venv/bin/activate && pytest

api:
	. .venv/bin/activate && uvicorn src.api.main:app --reload --port 8000

docker-up:
	docker compose up --build

docker-down:
	docker compose down
