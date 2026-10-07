"""REST API. Run with:  python -m qa_platform.cli serve"""

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from qa_platform.agent.factory import get_agent_service
from qa_platform.agent.service import AgentService
from qa_platform.core.errors import ConfigurationError, QAPlatformError
from qa_platform.core.logging import configure_logging, get_logger
from qa_platform.core.settings import get_settings
from qa_platform.knowledge.factory import get_rag_service, get_retriever, get_store
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.rag import RagService
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.storage import repository as repo
from qa_platform.storage.db import init_db

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    s = get_settings()
    if s.env == "prod" and not s.api_key.get_secret_value():
        raise ConfigurationError("QAP_API_KEY must be set when QAP_ENV=prod")
    init_db()  # in production this refuses an un-migrated database
    yield


app = FastAPI(title="QA Agent Platform", version="0.3.0", lifespan=lifespan)


# ---------------------------------------------------------------- dependencies


def agent_dep() -> AgentService:
    return get_agent_service()


AgentDep = Annotated[AgentService, Depends(agent_dep)]
THREAD_ID = r"^[A-Za-z0-9_-]{1,64}$"


def rag_service() -> RagService:
    return get_rag_service()


def retriever_dep() -> HybridRetriever:
    return get_retriever()


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().api_key.get_secret_value()
    if not expected:
        return  # auth disabled (dev)
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


RagDep = Annotated[RagService, Depends(rag_service)]
RetrieverDep = Annotated[HybridRetriever, Depends(retriever_dep)]


# --------------------------------------------------------------------- schemas
class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_type: str | None = None


class CitationOut(BaseModel):
    index: int
    source: str
    heading: str
    snippet: str


class QueryResponse(BaseModel):
    run_id: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    warnings: list[str]


class ChunkOut(BaseModel):
    source: str
    source_type: str
    heading: str
    text: str
    score: float
    dense_rank: int | None
    keyword_rank: int | None


class IngestRequest(BaseModel):
    rebuild: bool = False


class IngestResponse(BaseModel):
    indexed: list[str]
    skipped: list[str]
    removed: list[str]
    chunks: int


class FeedbackRequest(BaseModel):
    run_id: str
    rating: Literal["accept", "reject", "correct"]
    comment: str | None = Field(default=None, max_length=2000)
    correction: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def _correction_needed(self) -> "FeedbackRequest":
        if self.rating == "correct" and not (self.correction or "").strip():
            raise ValueError("rating 'correct' needs a correction")
        return self


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=3, max_length=4000)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID)
    skill: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")


class AgentDecisionRequest(BaseModel):
    approve: bool
    reason: str | None = Field(default=None, max_length=500)


class AgentResultOut(BaseModel):
    run_id: str
    thread_id: str
    status: str
    answer: str
    steps: int
    stop_reason: str | None
    tool_calls: list[dict[str, Any]]
    pending_approval: dict[str, Any] | None


# ---------------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, int | str]:
    chunks = get_store().count()
    if chunks == 0:
        raise HTTPException(status_code=503, detail="Knowledge base is empty. Run ingest.")
    return {"status": "ready", "chunks": chunks}


v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@v1.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, service: RagDep) -> QueryResponse:
    result = service.ask(body.question, body.top_k, body.source_type)
    return QueryResponse(
        run_id=result.run_id,
        answer=result.answer,
        abstained=result.abstained,
        citations=[CitationOut(**asdict(c)) for c in result.citations],
        warnings=result.warnings,
    )


@v1.post("/search", response_model=list[ChunkOut])
def search(body: QueryRequest, retriever: RetrieverDep) -> list[ChunkOut]:
    """Retrieval only (no LLM). Use it to debug why an answer was good or bad."""
    chunks = retriever.retrieve(body.question, body.top_k, body.source_type)
    fields = ChunkOut.model_fields
    return [ChunkOut(**{k: v for k, v in asdict(c).items() if k in fields}) for c in chunks]


@v1.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(body: IngestRequest) -> IngestResponse:
    # Only the configured knowledge directory can be ingested. Never accept a path here.
    s = get_settings()
    report = ingest(
        get_store(),
        s.knowledge_dir,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        rebuild=body.rebuild,
    )
    return IngestResponse(**asdict(report))


@v1.post("/feedback")
def feedback(body: FeedbackRequest) -> dict[str, str]:
    if repo.find_run(body.run_id) is None:
        raise HTTPException(status_code=404, detail="Unknown run_id")
    feedback_id = repo.add_feedback(body.run_id, body.rating, body.comment, body.correction)
    return {"feedback_id": feedback_id, "review_status": "pending"}


@v1.post("/agent/run", response_model=AgentResultOut)
def agent_run(body: AgentRunRequest, agent: AgentDep) -> AgentResultOut:
    return AgentResultOut(**asdict(agent.run(body.task, body.thread_id, body.skill)))


@v1.post("/agent/{thread_id}/decision", response_model=AgentResultOut)
def agent_decision(
    thread_id: Annotated[str, PathParam(pattern=THREAD_ID)],
    body: AgentDecisionRequest,
    agent: AgentDep,
) -> AgentResultOut:
    return AgentResultOut(**asdict(agent.resume(thread_id, body.approve, body.reason)))


app.include_router(v1)


# ------------------------------------------------------------- error handling
@app.exception_handler(ConfigurationError)
async def configuration_error_handler(_: Request, exc: ConfigurationError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(QAPlatformError)
async def platform_error_handler(_: Request, exc: QAPlatformError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled_error", error=f"{type(exc).__name__}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal error. See server logs."})
