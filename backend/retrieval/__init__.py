"""Hybrid retrieval, fusion, reranking, and evidence gating package."""

from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.embedder import LocalEmbedder
from backend.retrieval.fusion import reciprocal_rank_fusion
from backend.retrieval.qdrant_store import QdrantVectorStore
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.service import (
    EvidenceGateResult,
    RetrievalCandidate,
    RetrievalDiagnostics,
    RetrievalResult,
    RetrievalService,
    evaluate_evidence_gate,
)

__all__ = [
    "BM25Store",
    "CrossEncoderReranker",
    "EvidenceGateResult",
    "LocalEmbedder",
    "QdrantVectorStore",
    "RetrievalCandidate",
    "RetrievalDiagnostics",
    "RetrievalResult",
    "RetrievalService",
    "evaluate_evidence_gate",
    "reciprocal_rank_fusion",
]