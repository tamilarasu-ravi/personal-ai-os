"""Local embeddings with BGE."""

import os
import threading
from typing import Any, Protocol

from app.config import EMBEDDING_MODEL, QUERY_PREFIX

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class Embedder(Protocol):
    """What ingestion needs from an embedding model."""

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return character offsets of each token."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return one normalised vector per text."""

    def embed_query(self, query: str) -> list[float]:
        """Return the normalised vector for a search query."""


class BgeEmbedder:
    """BGE model, loaded on first use and used by one thread at a time."""

    def __init__(self) -> None:
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL)
        return self._model

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return character offsets of each token."""
        with self._lock:
            encoded = self._load().tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )
        return [(start, end) for start, end in encoded["offset_mapping"]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return one normalised vector per text."""
        with self._lock:
            vectors = self._load().encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Return the normalised vector for a search query."""
        return self.embed_documents([QUERY_PREFIX + query])[0]
