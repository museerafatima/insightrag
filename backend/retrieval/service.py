"""High-level retrieval service executing dense + BM25 search, RRF, reranking, and gating."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from backend.retrieval.bm25_store import BM25Hit, BM25Store
from backend.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from backend.retrieval.qdrant_store import DenseHit, QdrantVectorStore
from backend.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RetrievalCandidate:
    """Final candidate chunk with pre-rerank and post-rerank diagnostics."""

    citation_id: str
    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    rrf_score: float
    rerank_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_inspector_dict(self) -> dict[str, Any]:
        """Serialize candidate metadata and scores for the Retrieval Inspector UI."""
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_filename": self.source_filename,
            "chunk_index": self.chunk_index,
            "section_heading": self.section_heading,
            "page_number": self.page_number,
            "text": self.text,
            "dense_score": self.dense_score,
            "dense_rank": self.dense_rank,
            "bm25_score": self.bm25_score,
            "bm25_rank": self.bm25_rank,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
        }


@dataclass(slots=True)
class EvidenceGateResult:
    """Decision from evaluating whether retrieved chunks have sufficient evidence."""

    is_sufficient: bool
    reason: str
    top_rerank_score: float | None
    top_dense_score: float | None


@dataclass(slots=True)
class RetrievalDiagnostics:
    """Timing and candidate counts across retrieval stages."""

    dense_hits_count: int
    bm25_hits_count: int
    fused_candidates_count: int
    reranked_count: int
    dense_search_ms: float
    bm25_search_ms: float
    fusion_ms: float
    rerank_ms: float
    total_retrieval_ms: float


@dataclass(slots=True)
class RetrievalResult:
    """Complete output of a hybrid retrieval pass."""

    query: str
    chunks: list[RetrievalCandidate]
    all_reranked_candidates: list[RetrievalCandidate]
    evidence_gate: EvidenceGateResult
    diagnostics: RetrievalDiagnostics


def evaluate_evidence_gate(
    candidates: list[RetrievalCandidate],
    min_rerank_score: float = 0.25,
    min_dense_score: float = 0.45,
) -> EvidenceGateResult:
    """Determine if retrieved evidence is strong enough to answer reliably."""
    if not candidates:
        return EvidenceGateResult(
            is_sufficient=False,
            reason="No matching policy chunks were retrieved.",
            top_rerank_score=None,
            top_dense_score=None,
        )

    top_rerank = max(c.rerank_score for c in candidates)
    dense_scores = [c.dense_score for c in candidates if c.dense_score is not None]
    top_dense = max(dense_scores) if dense_scores else None

    if top_rerank < min_rerank_score:
        return EvidenceGateResult(
            is_sufficient=False,
            reason=(
                f"Top cross-encoder rerank score ({top_rerank:.4f}) is below "
                f"threshold ({min_rerank_score:.4f})."
            ),
            top_rerank_score=top_rerank,
            top_dense_score=top_dense,
        )

    if top_dense is not None and top_dense < min_dense_score and top_rerank < (min_rerank_score + 0.15):
        return EvidenceGateResult(
            is_sufficient=False,
            reason=(
                f"Top dense similarity ({top_dense:.4f}) is below threshold "
                f"({min_dense_score:.4f}) with moderate rerank score ({top_rerank:.4f})."
            ),
            top_rerank_score=top_rerank,
            top_dense_score=top_dense,
        )

    return EvidenceGateResult(
        is_sufficient=True,
        reason="Evidence meets minimum relevance thresholds.",
        top_rerank_score=top_rerank,
        top_dense_score=top_dense,
    )


class RetrievalService:
    """Orchestrates parallel dense + BM25 retrieval, RRF fusion, reranking, and gating."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        bm25_store: BM25Store,
        reranker: CrossEncoderReranker,
        dense_top_k: int = 15,
        bm25_top_k: int = 15,
        rrf_k: int = 60,
        rerank_candidates_k: int = 12,
        final_top_k: int = 5,
        min_rerank_score: float = 0.25,
        min_dense_score: float = 0.45,
    ) -> None:
        self._vector_store = vector_store
        self._bm25_store = bm25_store
        self._reranker = reranker
        self._dense_top_k = dense_top_k
        self._bm25_top_k = bm25_top_k
        self._rrf_k = rrf_k
        self._rerank_candidates_k = rerank_candidates_k
        self._final_top_k = final_top_k
        self._min_rerank_score = min_rerank_score
        self._min_dense_score = min_dense_score

    async def _timed_dense(self, query: str) -> tuple[list[DenseHit], float]:
        start = time.perf_counter()
        hits = await self._vector_store.search(query=query, top_k=self._dense_top_k)
        return hits, (time.perf_counter() - start) * 1000.0

    async def _timed_bm25(self, query: str) -> tuple[list[BM25Hit], float]:
        start = time.perf_counter()
        hits = await self._bm25_store.search(query=query, top_k=self._bm25_top_k)
        return hits, (time.perf_counter() - start) * 1000.0

    async def retrieve(self, query: str) -> RetrievalResult:
        """Run hybrid retrieval, RRF fusion, cross-encoder reranking, and evidence gating."""
        total_start = time.perf_counter()

        (dense_hits, dense_ms), (bm25_hits, bm25_ms) = await asyncio.gather(
            self._timed_dense(query),
            self._timed_bm25(query),
        )

        fusion_start = time.perf_counter()
        fused: list[FusedCandidate] = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            rrf_k=self._rrf_k,
        )
        fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

        rerank_start = time.perf_counter()
        shortlisted = fused[: self._rerank_candidates_k]
        reranked_pairs = await self._reranker.rerank(
            query=query,
            candidates=shortlisted,
            top_k=max(self._final_top_k, len(shortlisted)),
        )
        rerank_ms = (time.perf_counter() - rerank_start) * 1000.0

        all_candidates: list[RetrievalCandidate] = []
        for idx, (cand, r_score) in enumerate(reranked_pairs, start=1):
            all_candidates.append(
                RetrievalCandidate(
                    citation_id=f"C{idx}",
                    chunk_id=cand.chunk_id,
                    document_id=cand.document_id,
                    source_filename=cand.source_filename,
                    chunk_index=cand.chunk_index,
                    text=cand.text,
                    rrf_score=cand.rrf_score,
                    rerank_score=r_score,
                    dense_score=cand.dense_score,
                    dense_rank=cand.dense_rank,
                    bm25_score=cand.bm25_score,
                    bm25_rank=cand.bm25_rank,
                    section_heading=cand.section_heading,
                    page_number=cand.page_number,
                    metadata=dict(cand.metadata),
                )
            )

        selected_chunks = all_candidates[: self._final_top_k]
        gate = evaluate_evidence_gate(
            candidates=selected_chunks,
            min_rerank_score=self._min_rerank_score,
            min_dense_score=self._min_dense_score,
        )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        diagnostics = RetrievalDiagnostics(
            dense_hits_count=len(dense_hits),
            bm25_hits_count=len(bm25_hits),
            fused_candidates_count=len(fused),
            reranked_count=len(all_candidates),
            dense_search_ms=round(dense_ms, 2),
            bm25_search_ms=round(bm25_ms, 2),
            fusion_ms=round(fusion_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            total_retrieval_ms=round(total_ms, 2),
        )

        logger.info(
            "Retrieval complete (dense=%d, bm25=%d, fused=%d, gate_ok=%s, total=%.1fms)",
            len(dense_hits),
            len(bm25_hits),
            len(fused),
            gate.is_sufficient,
            total_ms,
        )

        return RetrievalResult(
            query=query,
            chunks=selected_chunks,
            all_reranked_candidates=all_candidates,
            evidence_gate=gate,
            diagnostics=diagnostics,
        )