# Agentic QA Platform

A vendor-neutral platform that answers questions about a product from its documents (RAG),
runs and maintains a Playwright + API automation suite through safe tools (agents + MCP),
and measures its own quality (evaluation, quality gates). Free and open source by default:
every paid provider plugs in through configuration.

## Architecture

```mermaid
flowchart TD
    UI[REST API / CLI / MCP clients] --> AG[Agent: LangGraph<br/>budgets, approval, checkpoints]
    UI --> RAG[Knowledge: RAG<br/>chunk, embed, hybrid search, cite]
    AG --> TR[Tool registry<br/>validate, allowlist, redact, trace]
    AG --> RAG
    TR --> MCP[MCP server]
    TR --> EX[Execution: git worktree sandbox]
    TR --> CH[Change service: draft, validate, apply branch]
    EX --> TARGET[(Target automation repo<br/>Playwright + API)]
    CH --> TARGET
    GW[Model gateway: Ollama, OpenAI-compatible, ...] --- AG
    GW --- RAG
    ALL[Tracing and storage<br/>runs, spans, feedback, eval results] --- AG
    EV[Evaluation: datasets, metrics, gates] --> ALL
    FB[Feedback to reviewed lessons] --> RAG
    EV --> REP[Quality report]
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && cp .env.example .env
ollama pull llama3.1:8b && ollama pull nomic-embed-text
python -m qa_platform.cli migrate --stamp      # or: migrate (fresh database)
python -m qa_platform.cli doctor
python -m qa_platform.cli ingest
python -m qa_platform.cli ask "What does a locked out user see?"
```

## Commands

| Goal | Command |
|---|---|
| Health check | `doctor` |
| Index documents | `ingest [--rebuild]` |
| Ask / debug retrieval | `ask "..."`, `search "..."` |
| Run the target tests safely | `run-tests --target ui --suite smoke --env qa` |
| Agent task / with a playbook | `agent "..."`, `agent --skill generate_tests "..."` |
| Review an agent's change | `proposal <id>` (then merge the branch yourself) |
| Evaluate | `eval all --gate`, `eval rag --no-judge` |
| Feedback loop | `feedback-add`, `learn pending/review/stage/check/release` |
| Reports | `quality-report`, `learn trend rag must_include` |
| Inspect any run | `runs`, `trace <run_id>` |
| API / MCP server | `serve`, `python -m qa_platform.mcp_server` |
| Database | `migrate`, `migrate --check` |

## Quality gates

| Layer | Gate | Needs an LLM |
|---|---|---|
| Static | ruff check and format | no |
| Unit | `pytest -m unit` | no |
| Migrations | Postgres upgrade plus models-vs-migrations drift test | no |
| Execution accuracy | Golden repo with known outcomes | no |
| Retrieval, RAG, agent | Thresholds plus baseline regression check | yes |
| Judge trust | Calibration against human labels | yes |

Thresholds live in `configs/eval/thresholds.toml` and baselines in `datasets/baselines/`.

## Safety model

- Tools take typed arguments checked against allowlists. There is no shell.
- Tests run in a throwaway git worktree with an allowlisted environment and a timeout.
- Agents propose changes as validated drafts. A human approves, and nothing is pushed or merged.
- Write tools are hidden from MCP unless explicitly enabled.
- Traces are redacted at the storage boundary.
- Learning needs review. Unreviewed feedback never changes behaviour.

## Operations

- **Deploy:** `docker compose up -d --build`, then `docker compose exec api python -m qa_platform.cli ingest`.
- **Upgrade:** pull, rebuild, and `migrate` runs before the API starts.
- **Change the embedding model:** the collection name includes the model, so re-ingest.
- **Back up:** Postgres dump plus a Qdrant snapshot. The knowledge base and datasets are in git.
- **Rotate the API key:** change `QAP_API_KEY` and restart the API.

## Extending

- A tool: add args and a handler in `tools/qa_tools.py`, then register it. It appears in the agent and MCP.
- A model provider: one `@register_chat` function in `gateway/llm.py`.
- A skill: a prompt file `configs/prompts/skill_<name>.v1.md` and its name in `SKILLS`.
- An evaluation case: one JSONL line in `datasets/`.
- A schema change: edit the models, then `alembic revision --autogenerate`.

## Known limits

Evaluation datasets are small. `run_tests` inside Docker needs a runner image that holds
the target repo's dependencies and browsers. The safety checks are guardrails, not a
sandbox against hostile code. There is one reviewer identity, and agent jobs run
synchronously inside API requests.