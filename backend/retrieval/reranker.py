"""Local Cross-Encoder reranker with normalized probability/relevance scoring."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Sequence

import numpy as np
from sentence_transformers import CrossEncoder

from backend.retrieval.fusion import FusedCandidate

logger = logging.getLogger(__name__)


class RerankerError(RuntimeError):
    """Raised when cross-encoder model loading or scoring fails."""


def _sigmoid(x: float) -> float:
    clamped = max(-50.0, min(50.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


class CrossEncoderReranker:
    """Scores (query, candidate_text) pairs using a local HuggingFace CrossEncoder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: CrossEncoder | None = None

    def _load_model(self) -> CrossEncoder:
        if self._model is None:
            try:
                logger.info("Loading cross-encoder reranker '%s' on '%s'", self.model_name, self.device)
                self._model = CrossEncoder(self.model_name, device=self.device)
            except Exception as exc:
                raise RerankerError(
                    f"Failed to load reranker model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def _score_pairs_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        model = self._load_model()
        try:
            raw_scores = model.predict(pairs, show_progress_bar=False)
            arr = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
            return [round(_sigmoid(float(val)), 6) for val in arr]
        except Exception as exc:
            raise RerankerError(f"Cross-encoder scoring failed: {exc}") from exc

    async def rerank(
        self,
        query: str,
        candidates: Sequence[FusedCandidate],
        top_k: int = 5,
    ) -> list[tuple[FusedCandidate, float]]:
        """Rerank fused candidates and return (candidate, rerank_score) pairs."""
        if not candidates or top_k <= 0:
            return []

        pairs = [(query, cand.text) for cand in candidates]
        scores = await asyncio.to_thread(self._score_pairs_sync, pairs)

        scored = list(zip(candidates, scores))
        scored.sort(key=lambda item: (-item[1], -item[0].rrf_score))
        return scored[:top_k]