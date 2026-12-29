"""Score retrieval against passages labelled by a person."""

from dataclasses import dataclass

from app.rag.search import SearchResult


@dataclass(frozen=True)
class Label:
    """A passage that answers a question, and the file containing it."""

    file: str
    passage: str


def normalise(text: str) -> str:
    """Ignore case and line breaks when matching passages."""
    return " ".join(text.split()).casefold()


def matches(label: Label, content: str, filename: str) -> bool:
    """Whether a chunk from this file contains the labelled passage."""
    return filename == label.file and normalise(label.passage) in normalise(content)


def recall(labels: list[Label], results: list[SearchResult]) -> float:
    """Relevant passages found divided by all relevant passages."""
    if not labels:
        raise ValueError("a question needs at least one relevant passage")
    found = sum(
        any(
            matches(label, result.content, source.filename)
            for result in results
            for source in result.sources
        )
        for label in labels
    )
    return found / len(labels)
