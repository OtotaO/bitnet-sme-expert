"""Embedding callable for BGE-M3.

Lazy-imports ``sentence_transformers`` so the rest of the app starts cleanly without
the ``[rag]`` extra installed. Returns dense float vectors; BGE-M3 also
produces sparse + multi-vector outputs, but for v1 we let LanceDB's built-in
FTS handle sparse and stick to dense vectors for the ANN side.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-m3"


@runtime_checkable
class Embedder(Protocol):
    """Embeds a batch of strings to ``list[list[float]]``. Stateless from
    the caller's perspective; backends may cache the loaded model internally."""

    def __call__(self, texts: Sequence[str]) -> list[list[float]]: ...


class BGEM3Embedder:
    """BGE-M3 dense embedder. Heavy; load once and reuse."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _ensure_model(self) -> Any:
        with self._load_lock:  # questions run in threads; load the weights once
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("rag.embedder.load", extra={"model": self.model_name})
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._ensure_model()
        vectors = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


def deterministic_stub_embedder(dim: int = 8) -> Callable[[Sequence[str]], list[list[float]]]:
    """A hashing-based stub embedder for tests — no model download required."""
    import hashlib

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [(b - 128) / 128.0 for b in digest[:dim]]
            out.append(vec)
        return out

    return _embed
