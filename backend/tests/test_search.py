"""Hybrid search against personal_ai_test."""

import pytest
from sqlalchemy import update

from app.db import Document
from app.rag.scoring import Label, recall
from app.rag.search import search
from app.services.ingestion import ingest_document, register_document
from tests.conftest import FakeReranker


def add(sessions, embedder, name: str, content: str) -> None:
    data = content.encode()
    document, _ = register_document(sessions, name, data)
    ingest_document(sessions, embedder, document.id, data)


def test_any_keyword_matches(sessions, embedder) -> None:
    add(sessions, embedder, "a.txt", "The office closes at six.")
    add(sessions, embedder, "b.txt", "Bananas are yellow.")
    results = search(sessions, embedder, "When does the office open on Sunday?")
    assert results[0].sources[0].filename == "a.txt"
    assert results[0].text_rank == 1
    assert recall([Label("a.txt", "closes at six")], results) == 1.0


@pytest.mark.parametrize("status", ["pending", "processing", "failed"])
def test_only_indexed_documents(sessions, embedder, status: str) -> None:
    add(sessions, embedder, "a.txt", "secret plans")
    with sessions.begin() as session:
        session.execute(update(Document).values(status=status))
    assert search(sessions, embedder, "secret plans") == []


def test_identical_text_is_one_result_with_all_sources(sessions, embedder) -> None:
    add(sessions, embedder, "a.txt", "shared passage")
    # Different bytes, so a second document, but the same chunk text.
    add(sessions, embedder, "b.txt", "shared passage\n")
    [result] = search(sessions, embedder, "shared")
    assert {source.filename for source in result.sources} == {"a.txt", "b.txt"}


def test_limit_and_blank_query(sessions, embedder) -> None:
    for number in range(7):
        add(sessions, embedder, f"{number}.txt", f"report number {number}")
    assert len(search(sessions, embedder, "report")) == 5
    assert search(sessions, embedder, "   ") == []
    assert len(search(sessions, embedder, "the of and")) == 5  # vector only


def test_reranker_sees_all_candidates_before_the_cut(sessions, embedder) -> None:
    for number in range(7):
        add(sessions, embedder, f"{number}.txt", f"report number {number}")
    reranker = FakeReranker(favourite="number 6")
    assert "number 6" not in str(
        [result.content for result in search(sessions, embedder, "report")]
    )
    results = search(sessions, embedder, "report", reranker=reranker)
    assert len(reranker.seen) == 7
    assert len(results) == 5
    assert results[0].content == "report number 6"
    assert results[0].rerank_score == 1.0


def test_reranker_with_no_candidates(sessions, embedder) -> None:
    assert search(sessions, embedder, "anything", reranker=FakeReranker("x")) == []
