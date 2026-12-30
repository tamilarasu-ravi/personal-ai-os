"""Register uploads, process them and track their status."""

import hashlib
import logging
import uuid

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db import Document, DocumentChunk
from app.services.chunking import chunk_sections
from app.services.embedding import Embedder
from app.services.errors import IngestionError
from app.services.parsing import parse, validate_file
from app.services.storage import FileStore

logger = logging.getLogger(__name__)

INTERRUPTED_MESSAGE = "Processing was interrupted. Upload the file again."


def register_document(
    sessions: sessionmaker[Session],
    filename: str,
    data: bytes,
    store: FileStore | None = None,
) -> tuple[Document, bool]:
    """Store a new upload. Return it and whether it needs processing."""
    mime_type = validate_file(filename, data)
    content_hash = hashlib.sha256(data).hexdigest()
    # Saved before the row, so a row never exists without its file. Saving a
    # duplicate again restores a missing or damaged copy.
    if store:
        store.save(content_hash, data)
    by_hash = select(Document).where(Document.content_hash == content_hash)

    with sessions() as session:
        document = session.scalar(by_hash.with_for_update())
        if document is None:
            document = Document(
                filename=filename,
                content_hash=content_hash,
                mime_type=mime_type,
                file_size=len(data),
            )
            session.add(document)
        elif document.status in ("failed", "source_missing"):
            document.status = "pending"
            document.error_message = None
            document.filename = filename
            document.mime_type = mime_type
        else:
            return document, False

        try:
            session.commit()
        except IntegrityError:  # the same file was uploaded at the same moment
            session.rollback()
            return session.scalars(by_hash).one(), False
        session.refresh(document)
        return document, True


def ingest_document(
    sessions: sessionmaker[Session],
    embedder: Embedder,
    document_id: uuid.UUID,
    data: bytes,
) -> None:
    """Parse, chunk, embed and store one document."""
    try:
        with sessions() as session:
            document = session.get(Document, document_id)
            if document is None:
                return
            document.status = "processing"
            mime_type = document.mime_type
            session.commit()

        replace_chunks(sessions, embedder, document_id, mime_type, data)
    except IngestionError as error:
        _mark_failed(sessions, document_id, str(error))
    except Exception as error:  # a background task must never leave it processing
        # Log the type only: messages can contain document content.
        logger.error("Ingestion of %s failed: %s", document_id, type(error).__name__)
        _mark_failed(sessions, document_id, "Unexpected error while processing.")


def replace_chunks(
    sessions: sessionmaker[Session],
    embedder: Embedder,
    document_id: uuid.UUID,
    mime_type: str,
    data: bytes,
) -> None:
    """Build new chunks, then swap them in and mark the document indexed.

    Nothing is changed unless parsing and embedding both succeed.
    """
    chunks = chunk_sections(parse(mime_type, data), embedder.token_spans)
    if not chunks:
        raise IngestionError("No text found.")
    vectors = embedder.embed_documents([chunk.content for chunk in chunks])

    with sessions.begin() as session:
        document = session.get(Document, document_id, with_for_update=True)
        if document is None:  # deleted while processing
            return
        session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        session.add_all(
            DocumentChunk(
                document_id=document_id,
                chunk_index=index,
                content=chunk.content,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                embedding=vector,
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        )
        document.status = "indexed"
        document.error_message = None


def recover_interrupted(sessions: sessionmaker[Session]) -> int:
    """Fail documents left unfinished by a restart. Assumes one server process."""
    with sessions.begin() as session:
        result = session.execute(
            update(Document)
            .where(Document.status.in_(("pending", "processing")))
            .values(status="failed", error_message=INTERRUPTED_MESSAGE)
        )
        return result.rowcount


def _mark_failed(
    sessions: sessionmaker[Session], document_id: uuid.UUID, message: str
) -> None:
    with sessions.begin() as session:
        session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status="failed", error_message=message)
        )
