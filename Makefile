PY ?= python

.PHONY: setup lint test significance verify
setup:
	$(PY) -m pip install -r requirements-dev.txt
lint:
	ruff check scripts tests
test:
	pytest
significance:
	$(PY) scripts/significance.py
verify: lint test significance
	@git diff --exit-code results/significance.json && echo "results/significance.json is up to date"
