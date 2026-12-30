"""Upload, list and delete documents."""

import logging
import uuid
from datetime import datetime
from pathlib import PurePath

from fastapi import (
    APIRouter,
    BackgroundTasks,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from app.config import MAX_FILE_BYTES
from app.db import Document
from app.services.errors import (
    EmptyFileError,
    FileTooLargeError,
    IngestionError,
    UnsupportedFileError,
)
from app.services.ingestion import ingest_document, register_document

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

ERROR_STATUS: dict[type[IngestionError], int] = {
    EmptyFileError: 400,
    FileTooLargeError: 413,
    UnsupportedFileError: 415,
}


class DocumentResponse(BaseModel):
    """Public view of a document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    mime_type: str
    file_size: int
    status: str
    error_message: str | None
    created_at: datetime


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    file: UploadFile,
    request: Request,
    response: Response,
    background: BackgroundTasks,
) -> Document:
    """Accept a file (202), or return the existing document (200)."""
    state = request.app.state
    data = file.file.read(MAX_FILE_BYTES + 1)
    filename = PurePath(file.filename or "").name
    try:
        document, needs_processing = register_document(
            state.sessions, filename, data, state.store
        )
    except IngestionError as error:
        raise HTTPException(ERROR_STATUS.get(type(error), 400), str(error)) from error

    if needs_processing:
        background.add_task(
            ingest_document, state.sessions, state.embedder, document.id, data
        )
    else:
        response.status_code = status.HTTP_200_OK
    return document


@router.get("", response_model=list[DocumentResponse])
def list_documents(request: Request) -> list[Document]:
    """List documents, newest first."""
    with request.app.state.sessions() as session:
        query = select(Document).order_by(Document.created_at.desc())
        return list(session.scalars(query))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, request: Request) -> None:
    """Delete a document, its chunks and its stored file."""
    with request.app.state.sessions.begin() as session:
        document = session.get(Document, document_id)
        if document is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
        content_hash = document.content_hash
        session.delete(document)
    try:
        request.app.state.store.delete(content_hash)
    except OSError as error:  # the document is already gone
        logger.warning("Could not remove a stored file: %s", type(error).__name__)
