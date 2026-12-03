.DEFAULT_GOAL := help
.PHONY: help install hooks lock lock-check test test-watch cov lint format typecheck check outdated upgrade serve tui clean

# Extra flags for uv (e.g. UV_FLAGS=--system-certs behind a TLS-inspecting proxy)
UV_FLAGS ?=
PY := .venv/bin/python
SRC := pdf_rag tests eval

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## Create .venv and install the project with dev extras
	uv sync --extra dev $(UV_FLAGS)

hooks: ## Install git hooks (lefthook: lint+format+types on commit, tests on push)
	uv sync --extra dev --extra hooks $(UV_FLAGS)
	.venv/bin/lefthook install

lock: ## Refresh uv.lock after editing pyproject.toml
	uv lock $(UV_FLAGS)

lock-check: ## Fail if uv.lock is out of sync with pyproject.toml
	uv lock --check $(UV_FLAGS)

test: ## Run the test suite
	$(PY) -m pytest tests/ -q

test-watch: ## Re-run tests on file changes (no coverage)
	.venv/bin/ptw tests/ -- -q

cov: ## Tests with branch coverage; fails under the floor
	$(PY) -m pytest tests/ -q --cov --cov-report=term-missing --cov-fail-under=75

lint: ## ruff check + format check + ty (no changes made)
	.venv/bin/ruff check $(SRC)
	.venv/bin/ruff format --check $(SRC)
	.venv/bin/ty check pdf_rag

format: ## Auto-fix lint issues and format
	.venv/bin/ruff check --fix $(SRC)
	.venv/bin/ruff format $(SRC)

typecheck: ## Type check pdf_rag with ty (also part of `lint`)
	.venv/bin/ty check pdf_rag

check: lock-check lint test ## Lock + lint + tests

outdated: ## List outdated packages
	uv pip list --outdated --python $(PY) $(UV_FLAGS)

upgrade: ## Upgrade all dependencies within pyproject constraints, then re-sync
	uv lock --upgrade $(UV_FLAGS)
	uv sync --extra dev $(UV_FLAGS)

serve: ## Start the HTTP server
	.venv/bin/pedro serve

tui: ## Start the interactive TUI
	.venv/bin/pedro

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
