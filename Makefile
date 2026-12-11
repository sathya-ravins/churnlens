SAFE := tools/safe-run.sh
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: setup data lint test check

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
