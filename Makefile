.PHONY: help install lock test cov lint check bench diagrams clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Sync locked Python environment
	uv sync --locked

lock: ## Update uv.lock from pyproject.toml
	uv lock

test: ## Run unittest test suite
	uv run --frozen python -m unittest discover -s tests -v

cov: ## Run test suite with coverage report
	uv run --frozen pytest --cov=fonia --cov-report=term-missing

lint: ## Run Ruff lint/format checks and ty type check
	uv run --frozen ruff check fonia tests
	uv run --frozen ruff format --check fonia tests
	uv run --frozen ty check fonia

check: lint test ## Run all quality gates and tests

bench: ## Run performance benchmark suite (override AUDIO=... if needed)
	uv run --frozen python -m fonia.bench run $(if $(AUDIO),--audio "$(AUDIO)",)

diagrams: ## Render architecture PNG plates and check layout integrity
	$(MAKE) -C docs/architecture diagrams
	$(MAKE) -C docs/architecture check

clean: ## Remove local caches and coverage artifacts
	rm -rf .ruff_cache .pytest_cache .coverage *.egg-info
