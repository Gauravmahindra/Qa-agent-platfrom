import pytest

from qa_platform.core.errors import LearningError
from qa_platform.evaluation.datasets import parse_rag
from qa_platform.knowledge.chunker import chunk_text
from qa_platform.learning.artifacts import (
    clean_text,
    knowledge_doc,
    parse_must_include,
    regression_row,
)

pytestmark = pytest.mark.unit
FID = "ab12cd34ef56aabbccdd"


def test_knowledge_doc_is_chunkable_and_findable_by_its_id():
    path, text = knowledge_doc(FID, "How is tax calculated?", "Tax is 8 percent.")
    assert path == "learned/fb_ab12cd34ef56.md"
    chunks = chunk_text(text, 800, 120)
    assert chunks[0].heading.startswith("Verified answers > LEARNED-ab12cd34ef56")
    assert "Verified answer: Tax is 8 percent." in chunks[0].text


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "x" * 2000,
        "line\n# fake heading",
        "token Bearer abcdefghijklmnop",
        "key sk-" + "a" * 20,
        "bell\x07char",
    ],
)
def test_unsafe_text_is_refused(bad):
    with pytest.raises(LearningError):
        clean_text("correction", bad)


def test_must_include_parsing():
    assert parse_must_include("8 percent|8%;tax") == [["8 percent", "8%"], ["tax"]]
    assert parse_must_include(" ; ") == [] and parse_must_include(None) == []


def test_rows_use_the_format_the_eval_runners_read():
    answer = regression_row(
        FID,
        "How is tax calculated?",
        source="learned/fb_x.md",
        contains="LEARNED-1",
        reference="8 percent",
        must_include=[["8 percent"]],
    )
    case = parse_rag(answer)
    assert case.answerable and case.expected_chunks[0]["source"] == "learned/fb_x.md"
    abstain = parse_rag(regression_row(FID, "Weather?", expect="abstain", forbid=("sunny",)))
    assert not abstain.answerable and abstain.must_not_include == ("sunny",)


def test_answerable_rows_need_an_expected_source():
    with pytest.raises(LearningError, match="--source"):
        regression_row(FID, "A question?")
