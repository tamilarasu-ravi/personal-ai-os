"""Stored files and reindexing."""

import hashlib

import pytest
from sqlalchemy import select

from app.db import Document, DocumentChunk
from app.reindex import AlreadyRunningError, reindex, reindex_lock
from app.services.errors import IngestionError
from tests.test_documents_api import upload

DATA = b"hello world"
HASH = hashlib.sha256(DATA).hexdigest()


def state(sessions) -> tuple[str, list[str]]:
    with sessions() as session:
        status = session.scalar(select(Document.status))
        chunks = session.scalars(select(DocumentChunk.content)).all()
    return status, list(chunks)


def test_upload_stores_and_delete_removes(client, store) -> None:
    document_id = upload(client, data=DATA).json()["id"]
    assert store.read(HASH) == DATA
    client.delete(f"/documents/{document_id}")
    assert store.read(HASH) is None
    assert list(store.root.iterdir()) == []


def test_duplicate_upload_restores_missing_file(client, store) -> None:
    upload(client, data=DATA)
    store.delete(HASH)
    assert upload(client, data=DATA).status_code == 200
    assert store.read(HASH) == DATA


def test_damaged_file_is_rejected(store) -> None:
    store.save(HASH, b"something else")
    with pytest.raises(IngestionError):
        store.read(HASH)


def test_reindex_rebuilds_chunks(client, sessions, embedder, store) -> None:
    upload(client, data=DATA)
    report = reindex(sessions, embedder, store)
    assert report.indexed == ["a.txt"]
    assert state(sessions) == ("indexed", ["hello world"])


def test_failed_reindex_keeps_data(client, sessions, embedder, store) -> None:
    upload(client, data=DATA)
    embedder.fail = True
    assert reindex(sessions, embedder, store).failed == ["a.txt"]
    assert state(sessions) == ("indexed", ["hello world"])


def test_missing_file_is_hidden_then_restored(
    client, sessions, embedder, store
) -> None:
    upload(client, data=DATA)
    store.delete(HASH)
    assert reindex(sessions, embedder, store).missing == ["a.txt"]
    assert state(sessions) == ("source_missing", ["hello world"])
    assert upload(client, data=DATA).status_code == 202
    assert state(sessions) == ("indexed", ["hello world"])


def test_only_one_reindex_at_a_time(sessions, embedder, store) -> None:
    with reindex_lock(sessions), pytest.raises(AlreadyRunningError):
        reindex(sessions, embedder, store)
    assert reindex(sessions, embedder, store).indexed == []
