"""RAG service: retrieve -> grounded prompt -> LLM -> validated citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from qa_platform.core.prompts import load_prompt
from qa_platform.knowledge.models import RetrievedChunk
from qa_platform.observability.tracer import span, start_run

PROMPT_NAME = "rag_answer.v1"
NO_ANSWER = "I don't have enough information in the knowledge base to answer that."
_CITATION = re.compile(r"\[(\d+)\]")


class ChatLike(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> Any: ...


class RetrieverLike(Protocol):
    def retrieve(
        self, query: str, top_k: int | None = None, source_type: str | None = None
    ) -> list[RetrievedChunk]: ...


@dataclass
class Citation:
    index: int
    source: str
    heading: str
    snippet: str


@dataclass
class RagAnswer:
    run_id: str
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    abstained: bool = False
    warnings: list[str] = field(default_factory=list)


def build_context(chunks: list[RetrievedChunk], max_chars: int) -> tuple[str, list[RetrievedChunk]]:
    """Numbers the chunks [1], [2]... and stops before the context budget is exceeded."""
    parts: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0
    for chunk in chunks:
        header = f"[{len(used) + 1}] source: {chunk.source} | section: {chunk.heading or '-'}"
        block = f"{header}\n{chunk.text}"
        if used and total + len(block) > max_chars:
            break
        block = block[:max_chars]
        parts.append(block)
        used.append(chunk)
        total += len(block)
    return "\n\n".join(parts), used


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        ).strip()
    return str(content).strip()


class RagService:
    def __init__(
        self,
        retriever: RetrieverLike,
        llm: ChatLike,
        max_context_chars: int = 6000,
        prompt_name: str = PROMPT_NAME,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_context_chars = max_context_chars
        self.prompt_name = prompt_name

    def ask(
        self, question: str, top_k: int | None = None, source_type: str | None = None
    ) -> RagAnswer:
        with start_run("rag_query", input={"question": question}, tags=["rag"]) as run:
            chunks = self.retriever.retrieve(question, top_k, source_type)
            if not chunks:
                # No evidence: refuse without spending an LLM call.
                result = RagAnswer(run.id, question, NO_ANSWER, abstained=True)
            else:
                result = self._generate(run.id, question, chunks)
            run.set_output(
                {
                    "answer": result.answer,
                    "abstained": result.abstained,
                    "warnings": result.warnings,
                    "sources": [c.source for c in result.citations],
                }
            )
        return result

    def _generate(self, run_id: str, question: str, chunks: list[RetrievedChunk]) -> RagAnswer:
        context, used = build_context(chunks, self.max_context_chars)
        messages = [
            SystemMessage(content=load_prompt(self.prompt_name)),
            HumanMessage(content=f"<context>\n{context}\n</context>\n\nQuestion: {question}"),
        ]
        with span("node", "generate_answer"):
            text = _as_text(self.llm.invoke(messages).content)

        if NO_ANSWER.lower() in text.lower():
            return RagAnswer(run_id, question, text, retrieved=used, abstained=True)

        cited = sorted({int(n) for n in _CITATION.findall(text)})
        valid = [n for n in cited if 1 <= n <= len(used)]
        warnings = [
            f"answer cites [{n}] which is not in the context" for n in cited if n not in valid
        ]
        if not cited:
            warnings.append("answer has no citations")
        citations = [
            Citation(n, used[n - 1].source, used[n - 1].heading, used[n - 1].text[:200])
            for n in valid
        ]
        return RagAnswer(run_id, question, text, citations, used, False, warnings)
