"""Chunking."""

import pytest

from app.services.chunking import chunk_sections
from app.services.parsing import Section
from tests.conftest import FakeEmbedder

tokenize = FakeEmbedder().token_spans


def words(count: int) -> str:
    return " ".join(f"w{number}" for number in range(count))


def test_windows_overlap_and_cover_all_text() -> None:
    chunks = chunk_sections([Section(words(10))], tokenize, size=4, overlap=1)
    assert [chunk.content for chunk in chunks] == [
        "w0 w1 w2 w3",
        "w3 w4 w5 w6",
        "w6 w7 w8 w9",
    ]


def test_offsets_point_into_the_source() -> None:
    text = words(10)
    section = Section(text, has_offsets=True)
    for chunk in chunk_sections([section], tokenize, size=4, overlap=1):
        assert text[chunk.start_offset : chunk.end_offset] == chunk.content


def test_chunks_never_cross_sections() -> None:
    sections = [Section("one", page_number=1), Section("two", page_number=2)]
    chunks = chunk_sections(sections, tokenize)
    assert [(c.content, c.page_number) for c in chunks] == [("one", 1), ("two", 2)]


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_sections([], tokenize, size=4, overlap=4)
