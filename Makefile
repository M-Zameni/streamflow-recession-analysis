.PHONY: install dev-install sample run fast test lint clean

install:
	pip install -r requirements.txt

dev-install:
	pip install -e ".[dev]"

sample:
	python main.py --input-dir data/sample --results-dir results_sample --fast --keep-cycle-plots

run:
	python main.py --input-dir data/input --results-dir results

fast:
	python main.py --input-dir data/input --results-dir results --fast --keep-cycle-plots

test:
	pytest -v

lint:
	ruff check main.py src tests scripts

clean:
	rm -rf results_sample .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
