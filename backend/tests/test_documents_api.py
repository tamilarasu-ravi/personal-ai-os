"""API and ingestion tests against personal_ai_test."""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.db import Document, DocumentChunk
from app.services.ingestion import (
    ingest_document,
    recover_interrupted,
    register_document,
)
from tests.conftest import FakeEmbedder


def upload(client: TestClient, name: str = "a.txt", data: bytes = b"hello world"):
    return client.post("/documents", files={"file": (name, data)})


def chunk_count(sessions: sessionmaker[Session]) -> int:
    with sessions() as session:
        return session.scalar(select(func.count(DocumentChunk.id)))


def test_upload_is_indexed(client: TestClient, sessions) -> None:
    response = upload(client)
    assert (response.status_code, response.json()["status"]) == (202, "pending")
    [document] = client.get("/documents").json()
    assert document["status"] == "indexed"
    assert chunk_count(sessions) == 1


def test_identical_file_is_not_duplicated(client: TestClient, sessions) -> None:
    first = upload(client)
    second = upload(client, name="renamed.txt")
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert len(client.get("/documents").json()) == 1
    assert chunk_count(sessions) == 1


def test_failure_then_retry(
    client: TestClient, embedder: FakeEmbedder, sessions
) -> None:
    embedder.fail = True
    upload(client)
    [failed] = client.get("/documents").json()
    assert failed["status"] == "failed"
    assert "model crashed" not in failed["error_message"]
    assert chunk_count(sessions) == 0

    embedder.fail = False
    retried = upload(client)
    assert (retried.status_code, retried.json()["id"]) == (202, failed["id"])
    assert client.get("/documents").json()[0]["status"] == "indexed"


def test_malformed_pdf(client: TestClient) -> None:
    assert upload(client, "a.pdf", b"nope").status_code == 415
    assert upload(client, "b.pdf", b"%PDF-1.4 broken").status_code == 202
    [document] = client.get("/documents").json()
    assert document["status"] == "failed"


def test_delete_removes_chunks(client: TestClient, sessions) -> None:
    document_id = upload(client).json()["id"]
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert chunk_count(sessions) == 0
    assert client.delete(f"/documents/{uuid.uuid4()}").status_code == 404


def test_deleted_before_processing_is_ignored(sessions, embedder) -> None:
    document, _ = register_document(sessions, "a.txt", b"hello")
    with sessions.begin() as session:
        session.delete(session.get(Document, document.id))
    ingest_document(sessions, embedder, document.id, b"hello")
    assert chunk_count(sessions) == 0


def test_restart_recovery(sessions) -> None:
    document, _ = register_document(sessions, "a.txt", b"hello")
    assert recover_interrupted(sessions) == 1
    with sessions() as session:
        assert session.get(Document, document.id).status == "failed"


def test_health_and_other_websites_blocked(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post(
        "/documents",
        files={"file": ("a.txt", b"x")},
        headers={"Origin": "https://evil.example"},
    )
    assert response.status_code == 403
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400
