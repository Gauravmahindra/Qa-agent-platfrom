import pytest

from qa_platform.core.prompts import load_prompt
from qa_platform.knowledge.ingest import ingest
from qa_platform.knowledge.rag import NO_ANSWER, PROMPT_NAME, RagService
from qa_platform.knowledge.retriever import HybridRetriever
from qa_platform.storage import repository as repo

pytestmark = pytest.mark.unit


@pytest.fixture
def indexed(db, store, kb_dir):
    ingest(store, kb_dir, chunk_size=800, chunk_overlap=120)
    return HybridRetriever(store, top_k=3)


def test_prompt_file_and_code_agree_on_the_refusal_sentence():
    assert NO_ANSWER in " ".join(load_prompt(PROMPT_NAME).split())


def test_answer_with_valid_citation(indexed, stub_llm):
    llm = stub_llm("A locked out user sees an error message [1].")
    result = RagService(indexed, llm).ask("What happens to locked out users?")

    assert not result.abstained
    assert [c.index for c in result.citations] == [1]
    assert result.warnings == []
    user_message = llm.calls[0][1].content
    assert "<context>" in user_message and "[1] source:" in user_message
    assert repo.find_run(result.run_id).kind == "rag_query"


def test_invalid_citation_is_flagged_not_trusted(indexed, stub_llm):
    result = RagService(indexed, stub_llm("Something [9].")).ask("locked out users")
    assert result.citations == []
    assert any("[9]" in w for w in result.warnings)


def test_uncited_answer_gets_a_warning(indexed, stub_llm):
    result = RagService(indexed, stub_llm("Plain answer.")).ask("locked out users")
    assert "answer has no citations" in result.warnings


def test_model_can_abstain(indexed, stub_llm):
    result = RagService(indexed, stub_llm(NO_ANSWER)).ask("What is the weather?")
    assert result.abstained
    assert result.warnings == []


def test_no_evidence_means_no_llm_call(db, store, stub_llm):
    llm = stub_llm("should never be used")
    result = RagService(HybridRetriever(store), llm).ask("anything at all")
    assert result.abstained
    assert result.answer == NO_ANSWER
    assert llm.calls == []
