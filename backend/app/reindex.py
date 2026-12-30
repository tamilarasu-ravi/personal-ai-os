"""Rebuild chunks and embeddings from the stored files.

Run from backend/: python -m app.reindex
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session, sessionmaker

from app.config import UPLOAD_DIR, get_settings
from app.db import Document, create_session_factory
from app.services.embedding import BgeEmbedder, Embedder
from app.services.errors import IngestionError
from app.services.ingestion import replace_chunks
from app.services.storage import FileStore

logger = logging.getLogger(__name__)

LOCK_KEY = 7_041_001  # any fixed number; only reindex uses it
MISSING_MESSAGE = "The stored file is missing. Upload it again."


@dataclass
class ReindexReport:
    """Filenames grouped by what happened to them."""

    indexed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class AlreadyRunningError(RuntimeError):
    """Another reindex holds the lock."""


@contextmanager
def reindex_lock(sessions: sessionmaker[Session]) -> Iterator[None]:
    """Hold a PostgreSQL advisory lock for the duration of a reindex."""
    engine = sessions.kw["bind"]
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        if not conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": LOCK_KEY}):
            raise AlreadyRunningError("A reindex is already running.")
        try:
            yield
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK_KEY})


def reindex(
    sessions: sessionmaker[Session], embedder: Embedder, store: FileStore
) -> ReindexReport:
    """Rebuild every finished document. A failure keeps the existing data."""
    report = ReindexReport()
    with reindex_lock(sessions):
        with sessions() as session:
            documents = session.scalars(
                select(Document)
                .where(Document.status.in_(("indexed", "failed", "source_missing")))
                .order_by(Document.created_at)
            ).all()
        for document in documents:
            try:
                data = store.read(document.content_hash)
                if data is None:
                    _mark_missing(sessions, document)
                    report.missing.append(document.filename)
                    continue
                replace_chunks(
                    sessions, embedder, document.id, document.mime_type, data
                )
                report.indexed.append(document.filename)
            except IngestionError as error:
                logger.error("Reindex of %s failed: %s", document.id, error)
                report.failed.append(document.filename)
            except Exception as error:  # carry on with the other documents
                # Log the type only: messages can contain document content.
                logger.error(
                    "Reindex of %s failed: %s", document.id, type(error).__name__
                )
                report.failed.append(document.filename)
    return report


def _mark_missing(sessions: sessionmaker[Session], document: Document) -> None:
    """Hide the document from search but keep its chunks."""
    with sessions.begin() as session:
        session.execute(
            update(Document)
            .where(Document.id == document.id)
            .values(status="source_missing", error_message=MISSING_MESSAGE)
        )


def main() -> None:
    """Reindex everything and print a summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sessions = create_session_factory(get_settings().database_url)
    try:
        report = reindex(sessions, BgeEmbedder(), FileStore(UPLOAD_DIR))
    except AlreadyRunningError as error:
        raise SystemExit(str(error)) from error
    for label, names in (
        ("Reindexed", report.indexed),
        ("Missing file", report.missing),
        ("Failed", report.failed),
    ):
        print(f"{label}: {len(names)} {', '.join(names)}")
    if report.missing or report.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
