.PHONY: install test lint format report-html report-pdf report clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest tests/

lint:
	ruff check src tests scripts

format:
	black src tests scripts
	ruff check src tests scripts --fix

report-html:
	quarto render report/report.qmd --to html

report-pdf:
	quarto render report/report.qmd --to pdf

report: report-html report-pdf

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type d -name ".quarto" -exec rm -rf {} +
