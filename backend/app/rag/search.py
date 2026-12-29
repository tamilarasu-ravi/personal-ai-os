"""Hybrid search over indexed documents."""

import logging
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import RRF_K, SEARCH_CANDIDATES, SEARCH_RESULTS
from app.db import Document, DocumentChunk
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.rerank import Reranker
from app.services.embedding import Embedder

logger = logging.getLogger(__name__)

# plainto_tsquery joins words with AND. Turn that into OR to match any keyword.
FULL_TEXT_SQL = text("""
    WITH query AS (
        SELECT replace(
            plainto_tsquery('english', :query)::text, '&', '|'
        )::tsquery AS terms
    )
    SELECT c.id
    FROM document_chunks AS c
    JOIN documents AS d ON d.id = c.document_id
    CROSS JOIN query
    WHERE d.status = 'indexed' AND c.search_vector @@ query.terms
    ORDER BY ts_rank_cd(c.search_vector, query.terms) DESC, c.id
    LIMIT :limit
""")


@dataclass(frozen=True)
class Source:
    """Where a passage can be found."""

    chunk_id: int
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    section_title: str | None
    start_offset: int | None
    end_offset: int | None


@dataclass
class SearchResult:
    """A ranked passage, its sources and the scores behind its position."""

    content: str
    rrf_score: float
    vector_similarity: float | None
    text_rank: int | None
    sources: list[Source] = field(default_factory=list)
    rerank_score: float | None = None


def search(
    sessions: sessionmaker[Session],
    embedder: Embedder,
    query: str,
    candidates: int = SEARCH_CANDIDATES,
    limit: int = SEARCH_RESULTS,
    k: int = RRF_K,
    reranker: Reranker | None = None,
) -> list[SearchResult]:
    """Return the best passages for a query, best first.

    With a reranker, every candidate is rescored before the list is cut.
    """
    if not query.strip():
        return []
    started = time.perf_counter()
    query_vector = embedder.embed_query(query)
    distance = DocumentChunk.embedding.cosine_distance(query_vector)

    with sessions() as session:
        nearest = session.execute(
            select(DocumentChunk.id, distance)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "indexed")
            .order_by(distance, DocumentChunk.id)
            .limit(candidates)
        ).all()
        similarities = {chunk_id: 1.0 - value for chunk_id, value in nearest}
        keyword_ids = session.scalars(
            FULL_TEXT_SQL, {"query": query, "limit": candidates}
        ).all()

        scores = reciprocal_rank_fusion([list(similarities), keyword_ids], k)
        rows = session.execute(
            select(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.id.in_(scores), Document.status == "indexed")
        ).all()

    text_ranks = {chunk_id: rank for rank, chunk_id in enumerate(keyword_ids, start=1)}
    results: dict[str, SearchResult] = {}
    for chunk, filename in sorted(
        rows, key=lambda row: (-scores[row[0].id], row[0].id)
    ):
        result = results.setdefault(
            chunk.content,
            SearchResult(
                content=chunk.content,
                rrf_score=scores[chunk.id],
                vector_similarity=similarities.get(chunk.id),
                text_rank=text_ranks.get(chunk.id),
            ),
        )
        result.sources.append(
            Source(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
            )
        )

    ranked = list(results.values())
    if reranker is not None:
        passages = [result.content for result in ranked]
        for result, score in zip(ranked, reranker.score(query, passages), strict=True):
            result.rerank_score = score
        # The sort is stable, so ties keep their fusion order.
        ranked.sort(key=lambda result: result.rerank_score, reverse=True)
    best = ranked[:limit]
    logger.info(
        "search took %.0fms, chunks %s",
        (time.perf_counter() - started) * 1000,
        [result.sources[0].chunk_id for result in best],
    )
    return best
