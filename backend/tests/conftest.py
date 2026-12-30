"""Fixtures: a fake embedder and a separate test database."""

import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session, sessionmaker

from app.db import create_session_factory
from app.main import create_app
from app.services.storage import FileStore

TEST_DATABASE = "personal_ai_test"
BACKEND = Path(__file__).resolve().parent.parent


class FakeEmbedder:
    """Deterministic stand-in so tests need no model download."""

    def __init__(self) -> None:
        self.fail = False

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in re.finditer(r"\S+", text)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("model crashed")
        return [[1.0] + [0.0] * 383 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0] + [0.0] * 383


class FakeReranker:
    """Prefers passages containing a chosen word."""

    def __init__(self, favourite: str) -> None:
        self.favourite = favourite
        self.seen: list[str] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.seen = passages
        return [1.0 if self.favourite in passage else 0.0 for passage in passages]


@pytest.fixture(scope="session")
def database_url() -> str:
    """Create and migrate the test database."""
    base = os.environ.get("DATABASE_URL")
    if not base:
        pytest.skip("DATABASE_URL is not set; load .env to run database tests")
    url = make_url(base).set(database=TEST_DATABASE)

    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        query = text("SELECT 1 FROM pg_database WHERE datname = :name")
        if not connection.scalar(query, {"name": TEST_DATABASE}):
            connection.execute(text(f"CREATE DATABASE {TEST_DATABASE}"))
    admin.dispose()

    test_url = url.render_as_string(hide_password=False)
    config = Config()
    config.set_main_option("script_location", str(BACKEND / "migrations"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", test_url)
        command.upgrade(config, "head")
    return test_url


@pytest.fixture
def sessions(database_url: str) -> Iterator[sessionmaker[Session]]:
    """A session factory on an empty test database."""
    factory = create_session_factory(database_url)
    with factory.begin() as session:
        session.execute(text("TRUNCATE documents CASCADE"))
    yield factory
    factory.kw["bind"].dispose()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path: Path) -> FileStore:
    return FileStore(tmp_path / "uploads")


@pytest.fixture
def client(
    database_url: str,
    sessions: sessionmaker[Session],
    embedder: FakeEmbedder,
    store: FileStore,
) -> Iterator[TestClient]:
    app = create_app(database_url, embedder, store.root)
    with TestClient(app, base_url="http://127.0.0.1") as test_client:
        yield test_client
