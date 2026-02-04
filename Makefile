.PHONY: help install sync dev test test-v test-cov lint format clean run chat build

# Default target
help:
	@echo "Tiny Agent Development Commands"
	@echo "================================"
	@echo ""
	@echo "Setup:"
	@echo "  make install     Install production dependencies"
	@echo "  make dev         Install all dependencies including dev"
	@echo "  make sync        Sync dependencies (update lockfile)"
	@echo ""
	@echo "Testing:"
	@echo "  make test        Run tests"
	@echo "  make test-v      Run tests with verbose output"
	@echo "  make test-cov    Run tests with coverage report"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint        Run linter (ruff)"
	@echo "  make format      Format code (ruff)"
	@echo "  make check       Run all checks (lint + test)"
	@echo ""
	@echo "Run:"
	@echo "  make chat        Start interactive chat"
	@echo "  make run PROMPT=\"...\"  Run single prompt"
	@echo ""
	@echo "Build:"
	@echo "  make build       Build package"
	@echo "  make clean       Remove build artifacts"

# Setup
install:
	uv sync --no-dev

dev:
	uv sync --dev

sync:
	uv sync --dev

# Testing
test:
	uv run pytest

test-v:
	uv run pytest -v

test-cov:
	uv run pytest --cov=tiny_agent --cov-report=term-missing

# Code Quality
lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

check: lint test

# Run
chat:
	uv run tiny-agent chat

run:
ifdef PROMPT
	uv run tiny-agent run "$(PROMPT)"
else
	@echo "Usage: make run PROMPT=\"your prompt here\""
	@exit 1
endif

# Build
build:
	uv build

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf src/*.egg-info/
	rm -rf .pytest_cache/
	rm -rf .ruff_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
