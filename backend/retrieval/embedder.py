"""Local dense embedding wrapper using SentenceTransformers (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import asyncio
import logging
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbedderError(RuntimeError):
    """Raised when embedding model initialization or inference fails."""


class LocalEmbedder:
    """Thread-safe async wrapper around a local SentenceTransformer embedding model."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model: SentenceTransformer | None = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                logger.info("Loading embedding model '%s' on device '%s'", self.model_name, self.device)
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as exc:
                raise EmbedderError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def _encode_sync(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vectors, dtype=np.float32)
            return arr.tolist()
        except Exception as exc:
            raise EmbedderError(f"Embedding generation failed: {exc}") from exc

    async def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a sequence of document passages asynchronously."""
        return await asyncio.to_thread(self._encode_sync, list(texts), batch_size)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query asynchronously."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbedderError("Cannot embed an empty query string.")
        vectors = await asyncio.to_thread(self._encode_sync, [cleaned], 1)
        return vectors[0]