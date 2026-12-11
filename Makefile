SAFE := tools/safe-run.sh
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: setup data lint test check train gate serve drift

setup:
	uv sync --all-extras
	pre-commit install

data:
	uv run python tools/fetch_data.py

lint:
	uv run ruff check . && uv run ruff format --check . && uv run mypy

test:
	$(SAFE) uv run pytest -n 2

check: lint test
	gitleaks detect --no-banner
	trivy fs --scanners vuln,misconfig,secret --severity HIGH,CRITICAL .

train:
	$(SAFE) uv run python -m churnlens.train --trials 40

gate:
	$(SAFE) uv run python -m churnlens.gate --trials 20

serve:
	uv run uvicorn churnlens.serving:app_from_env --factory --port 8000

# make drift WEEK=data/current/price-rise.csv
drift:
	$(SAFE) uv run python -m churnlens.drift --current $(WEEK) --out reports
