"""Split sections into overlapping chunks measured in tokens."""

from collections.abc import Callable
from dataclasses import dataclass

from app.config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS
from app.services.parsing import Section

# Returns the (start, end) character offsets of every token in a text.
Tokenizer = Callable[[str], list[tuple[int, int]]]


@dataclass(frozen=True)
class Chunk:
    """A piece of text and where it came from."""

    content: str
    page_number: int | None
    section_title: str | None
    start_offset: int | None
    end_offset: int | None


def chunk_sections(
    sections: list[Section],
    tokenize: Tokenizer,
    size: int = CHUNK_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk each section separately so a chunk has one source location."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    chunks: list[Chunk] = []
    for section in sections:
        spans = tokenize(section.text)
        for first in range(0, len(spans), size - overlap):
            window = spans[first : first + size]
            start, end = window[0][0], window[-1][1]
            chunks.append(
                Chunk(
                    content=section.text[start:end],
                    page_number=section.page_number,
                    section_title=section.section_title,
                    start_offset=start if section.has_offsets else None,
                    end_offset=end if section.has_offsets else None,
                )
            )
            if first + size >= len(spans):
                break
    return chunks
