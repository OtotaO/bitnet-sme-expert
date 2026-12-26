"""Cross-encoder rerank stage.

BGE-Reranker-v2-m3 is the 2026 safe default per the BEIR/MTEB landscape: small
(~568M params), multilingual, well-tested, and runs on CPU acceptably for
top-k≈30. Lazy-imported so the rest of the app doesn't pull torch at startup.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from .base import Document

logger = logging.getLogger(__name__)

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
# Query plus passage, in tokens. Chunks are ~800 characters, so this is ample, and it
# bounds the cost of one oversized chunk.
MAX_PAIR_TOKENS = 512


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, docs: Sequence[Document], top_k: int) -> list[Document]: ...


class BGEReranker:
    """Cross-encoder reranker. Constructs the underlying model lazily."""

    def __init__(self, model_name: str = DEFAULT_RERANKER, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _ensure_model(self) -> Any:
        with self._load_lock:  # questions run in threads; load the weights once
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info("rag.reranker.load", extra={"model": self.model_name})
                self._model = CrossEncoder(
                    self.model_name, device=self.device, max_length=MAX_PAIR_TOKENS
                )
        return self._model

    def rerank(self, query: str, docs: Sequence[Document], top_k: int = 5) -> list[Document]:
        if not docs:
            return []
        model = self._ensure_model()
        scores = model.predict([(query, d.text) for d in docs], show_progress_bar=False)
        scored = sorted(zip(docs, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [
            Document(text=d.text, score=float(s), source=d.source, metadata=d.metadata)
            for d, s in scored[:top_k]
        ]


class IdentityReranker:
    """Passthrough — preserves ANN ordering. Used in tests and as the
    ``RAG_RERANK=0`` opt-out."""

    def rerank(self, query: str, docs: Sequence[Document], top_k: int = 5) -> list[Document]:
        return list(docs)[:top_k]
