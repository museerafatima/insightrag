"""Reciprocal Rank Fusion (RRF) combining dense vector and BM25 lexical rankings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.retrieval.bm25_store import BM25Hit
from backend.retrieval.qdrant_store import DenseHit


@dataclass(slots=True)
class FusedCandidate:
    """Candidate chunk merged across dense and BM25 retrievers via RRF."""

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def reciprocal_rank_fusion(
    dense_hits: list[DenseHit],
    bm25_hits: list[BM25Hit],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[FusedCandidate]:
    """Fuse ranked dense and BM25 lists using RRF: sum(weight / (rrf_k + rank))."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    merged: dict[str, FusedCandidate] = {}

    for rank_idx, d_hit in enumerate(dense_hits, start=1):
        contribution = dense_weight / float(rrf_k + rank_idx)
        existing = merged.get(d_hit.chunk_id)
        if existing is None:
            merged[d_hit.chunk_id] = FusedCandidate(
                chunk_id=d_hit.chunk_id,
                document_id=d_hit.document_id,
                source_filename=d_hit.source_filename,
                chunk_index=d_hit.chunk_index,
                text=d_hit.text,
                rrf_score=contribution,
                dense_score=d_hit.score,
                dense_rank=rank_idx,
                section_heading=d_hit.section_heading,
                page_number=d_hit.page_number,
                metadata=dict(d_hit.metadata),
            )
        else:
            existing.rrf_score += contribution
            existing.dense_score = d_hit.score
            existing.dense_rank = rank_idx
            if not existing.text and d_hit.text:
                existing.text = d_hit.text

    for rank_idx, b_hit in enumerate(bm25_hits, start=1):
        contribution = bm25_weight / float(rrf_k + rank_idx)
        existing = merged.get(b_hit.chunk_id)
        if existing is None:
            merged[b_hit.chunk_id] = FusedCandidate(
                chunk_id=b_hit.chunk_id,
                document_id=b_hit.document_id,
                source_filename=b_hit.source_filename,
                chunk_index=b_hit.chunk_index,
                text=b_hit.text,
                rrf_score=contribution,
                bm25_score=b_hit.score,
                bm25_rank=rank_idx,
                section_heading=b_hit.section_heading,
                page_number=b_hit.page_number,
                metadata=dict(b_hit.metadata),
            )
        else:
            existing.rrf_score += contribution
            existing.bm25_score = b_hit.score
            existing.bm25_rank = rank_idx
            if not existing.text and b_hit.text:
                existing.text = b_hit.text

    fused_list = sorted(
        merged.values(),
        key=lambda c: (
            -c.rrf_score,
            -(c.dense_score if c.dense_score is not None else -1.0),
            -(c.bm25_score if c.bm25_score is not None else -1.0),
        ),
    )
    for item in fused_list:
        item.rrf_score = round(item.rrf_score, 6)

    return fused_list