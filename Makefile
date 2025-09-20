.PHONY: format check lint install-dev

# Format code with black and isort
format:
	black --line-length 120 .
	isort --profile black --line-length 120 .

# Check formatting without making changes
check:
	black --line-length 120 --check .
	isort --profile black --line-length 120 --check-only .

# Lint code
lint:
	flake8 --max-line-length=120 --extend-ignore=E203,W503 .

# Install development dependencies
install-dev:
	conda env update -f environment.yml
	pip install pre-commit
	pre-commit install

# Run all checks
all: format lint

help:
	@echo "Available commands:"
	@echo "  format     - Format code with black and isort"
	@echo "  check      - Check if code is formatted correctly"
	@echo "  lint       - Lint code with flake8"
	@echo "  install-dev - Install development dependencies and pre-commit hooks"
	@echo "  all        - Format and lint code"
