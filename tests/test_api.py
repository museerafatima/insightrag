"""Integration tests for FastAPI endpoints using mocked retrieval and LLM services."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.dependencies import SessionMemoryStore
from backend.api.main import app
from backend.config.settings import Settings
from backend.generation.llm_client import TokenUsage
from backend.generation.rewriter import RewriteResult
from backend.generation.service import GenerationService
from backend.ingestion.chunker import StructureAwareChunker
from backend.ingestion.pipeline import IngestionPipeline
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.service import (
    EvidenceGateResult,
    RetrievalCandidate,
    RetrievalDiagnostics,
    RetrievalResult,
)


class FakeVectorStore:
    def __init__(self) -> None:
        self.upserted_count = 0
        self.deleted_ids: list[str] = []

    async def ensure_collection(self) -> None:
        return None

    async def upsert_chunks(self, chunks: list) -> int:
        self.upserted_count += len(chunks)
        return len(chunks)

    async def delete_document(self, document_id: str) -> None:
        self.deleted_ids.append(document_id)

    async def health_check(self) -> bool:
        return True

    def close(self) -> None:
        return None


class FakeRetrievalService:
    def __init__(self, sufficient: bool = True) -> None:
        self.sufficient = sufficient

    async def retrieve(self, query: str) -> RetrievalResult:
        cand = RetrievalCandidate(
            citation_id="C1",
            chunk_id="doc_test_c0000",
            document_id="doc_test",
            source_filename="pto_policy.md",
            chunk_index=0,
            text="Employees receive 20 days of paid time off per year.",
            rrf_score=0.0325,
            rerank_score=0.92 if self.sufficient else 0.05,
            dense_score=0.84 if self.sufficient else 0.21,
            dense_rank=1,
            bm25_score=5.2,
            bm25_rank=1,
            section_heading="Paid Time Off",
            page_number=1,
        )
        gate = EvidenceGateResult(
            is_sufficient=self.sufficient,
            reason="Evidence meets minimum relevance thresholds."
            if self.sufficient
            else "Top rerank score below threshold.",
            top_rerank_score=cand.rerank_score,
            top_dense_score=cand.dense_score,
        )
        diag = RetrievalDiagnostics(
            dense_hits_count=1,
            bm25_hits_count=1,
            fused_candidates_count=1,
            reranked_count=1,
            dense_search_ms=4.1,
            bm25_search_ms=0.8,
            fusion_ms=0.2,
            rerank_ms=11.5,
            total_retrieval_ms=16.6,
        )
        return RetrievalResult(
            query=query,
            chunks=[cand] if self.sufficient else [],
            all_reranked_candidates=[cand],
            evidence_gate=gate,
            diagnostics=diag,
        )


class FakeRewriter:
    async def rewrite(self, question: str, history: list) -> RewriteResult:
        return RewriteResult(
            original_query=question,
            rewritten_query=question,
            was_rewritten=False,
            latency_ms=0.0,
            usage=TokenUsage(),
        )


class FakeLLMClient:
    async def stream_complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[tuple[str, TokenUsage | None, float | None]]:
        yield "Employees receive 20 days ", None, None
        yield "of paid time off [C1].", None, None
        yield "", TokenUsage(prompt_tokens=120, completion_tokens=12, total_tokens=132), 25.0

    async def close(self) -> None:
        return None


class DummyContainer:
    def __init__(self, tmp_path: Path, sufficient: bool = True) -> None:
        self.settings = Settings(
            data_dir=tmp_path,
            upload_dir=tmp_path / "uploads",
            bm25_index_path=tmp_path / "bm25.pkl",
            qdrant_local_path=tmp_path / "qdrant",
        )
        self.bm25_store = BM25Store(index_path=self.settings.bm25_index_path)
        self.vector_store = FakeVectorStore()
        self.ingestion_pipeline = IngestionPipeline(
            chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            upload_dir=self.settings.upload_dir,
            max_upload_size_bytes=self.settings.max_upload_size_bytes,
        )
        self.generation_service = GenerationService(
            retrieval_service=FakeRetrievalService(sufficient=sufficient),  # type: ignore[arg-type]
            rewriter=FakeRewriter(),  # type: ignore[arg-type]
            llm_client=FakeLLMClient(),  # type: ignore[arg-type]
            domain_assistant_role=self.settings.domain_assistant_role,
            refusal_message=self.settings.refusal_message,
        )
        self.session_store = SessionMemoryStore(max_turns=6)


def test_health_upload_list_delete_flow(tmp_path: Path) -> None:
    app.state.container = DummyContainer(tmp_path, sufficient=True)
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    upload_res = client.post(
        "/documents/upload",
        files={"file": ("pto_policy.md", b"# Paid Time Off\n\nEmployees get 20 PTO days.", "text/markdown")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]

    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == 1
    assert docs_res.json()[0]["source_filename"] == "pto_policy.md"

    del_res = client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_chat_stream_returns_tokens_and_inspector(tmp_path: Path) -> None:
    app.state.container = DummyContainer(tmp_path, sufficient=True)
    client = TestClient(app)

    with client.stream(
        "POST",
        "/chat/stream",
        json={"question": "How much PTO do I get?", "session_id": "s1"},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: metadata" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "[C1]" in body


def test_chat_stream_refuses_when_evidence_weak(tmp_path: Path) -> None:
    app.state.container = DummyContainer(tmp_path, sufficient=False)
    client = TestClient(app)

    with client.stream(
        "POST",
        "/chat/stream",
        json={"question": "What is the company stock ticker?", "session_id": "s2"},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: refusal" in body
    assert '"refused": true' in body