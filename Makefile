.PHONY: install check hooks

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
