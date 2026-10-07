FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# git: the execution layer uses worktrees. curl: the container health check.
RUN apt-get update && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable on purpose: prompts, datasets and migrations are found relative to this checkout.
RUN pip install -e ".[postgres,openai-compatible]"

COPY alembic.ini ./
COPY migrations ./migrations
COPY configs ./configs
COPY datasets ./datasets
COPY knowledge_base ./knowledge_base

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/.data /app/reports && chown -R app:app /app/.data /app/reports
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["python", "-m", "qa_platform.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]