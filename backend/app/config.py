"""Application settings."""

import os
from dataclasses import dataclass
from pathlib import Path

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
MAX_FILE_BYTES = 20 * 1024 * 1024
CHUNK_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SEARCH_CANDIDATES = 20
SEARCH_RESULTS = 5
RRF_K = 60
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ALLOWED_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
ALLOWED_HOSTS = ("localhost", "127.0.0.1")


@dataclass(frozen=True)
class Settings:
    """Settings read from the environment."""

    database_url: str


def get_settings() -> Settings:
    """Load settings, failing clearly when a value is missing."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set. Load your .env file first.")
    return Settings(database_url=database_url)
