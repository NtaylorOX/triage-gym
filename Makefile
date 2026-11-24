.PHONY: install check hooks traces

install:
	uv sync

# Local CI: run before every push (GitHub Actions is not used for now).
check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

hooks:
	uv run pre-commit install

# Browse Inspect logs: `inspect view` for transcripts; `make traces` imports logs/ into MLflow (needs --extra tracking).
traces:
	uv run --extra tracking python -m triage_gym.evals.tracing mlflow logs
	uv run --extra tracking mlflow ui --backend-store-uri sqlite:///mlruns.db
