"""Reorder search candidates with a local cross-encoder."""

import os
import threading
from typing import Any, Protocol

from app.config import RERANKER_MODEL

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class Reranker(Protocol):
    """What search needs from a reranking model."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage; higher is better."""


class CrossEncoderReranker:
    """Cross-encoder, loaded on first use and used by one thread at a time."""

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage; higher is better."""
        if not passages:
            return []
        with self._lock:
            scores = self._load().predict([(query, passage) for passage in passages])
        return [float(value) for value in scores]
