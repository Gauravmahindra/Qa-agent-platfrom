import pytest

from qa_platform.core.errors import ConfigurationError
from qa_platform.knowledge.chunker import chunk_text

pytestmark = pytest.mark.unit

DOC = (
    "# Login\n\n## Locked users\nA locked out user sees an error.\n\n## Fields\nUsername required."
)


def test_chunks_carry_their_heading_path():
    chunks = chunk_text(DOC, 800, 100)
    by_heading = {c.heading: c for c in chunks}
    assert "Login > Locked users" in by_heading
    assert "locked out" in by_heading["Login > Locked users"].text


def test_header_only_pieces_are_dropped():
    assert all(c.text.strip() != "# Login" for c in chunk_text(DOC, 800, 100))


def test_long_sections_split_and_keep_heading_context():
    long_doc = "# Guide\n\n" + ("Step one is to open the page and wait. " * 30)
    chunks = chunk_text(long_doc, 200, 40)
    assert len(chunks) > 1
    assert all("Guide" in c.text for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ConfigurationError):
        chunk_text(DOC, 100, 100)


def test_chunking_is_deterministic():
    assert chunk_text(DOC, 300, 50) == chunk_text(DOC, 300, 50)
