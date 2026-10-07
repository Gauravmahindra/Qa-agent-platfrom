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


.PHONY: init-db demo runs

init-db:
	python -m qa_platform.cli init-db

demo:
	python -m qa_platform.cli demo

runs:
	python -m qa_platform.cli runs


.PHONY: ingest serve

ingest:
	python -m qa_platform.cli ingest

serve:
	python -m qa_platform.cli serve


.PHONY: run-smoke
run-smoke:
	python -m qa_platform.cli run-tests --target ui --suite smoke


.PHONY: tools mcp-demo
tools:
	python -m qa_platform.cli tools

mcp-demo:
	python -m qa_platform.mcp_server.demo_client

.PHONY: eval eval-fast
eval:
	python -m qa_platform.cli eval all --gate

eval-fast:
	python -m qa_platform.cli eval all --no-judge --limit 5	


.PHONY: learn-status
learn-status:
	python -m qa_platform.cli learn pending && python -m qa_platform.cli learn status

.PHONY: migrate quality-report ci-local docker-up
migrate:
	python -m qa_platform.cli migrate

quality-report:
	python -m qa_platform.cli quality-report

ci-local:
	ruff check src tests && ruff format --check src tests && pytest -m unit && python -m qa_platform.cli eval execution --gate

docker-up:
	docker compose up -d --build	