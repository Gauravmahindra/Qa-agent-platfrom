.PHONY: install lint typecheck test doctor

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests && ruff format --check src tests

typecheck:
	mypy src

test:
	pytest -m unit

doctor:
	python -m qa_platform.cli doctor