"""Application container, lifespan management, and bounded in-memory session store."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field

from backend.config.settings import Settings, get_settings
from backend.generation.llm_client import OpenAICompatibleClient
from backend.generation.rewriter import QueryRewriter
from backend.generation.service import ChatTurn, GenerationService
from backend.ingestion.chunker import StructureAwareChunker
from backend.ingestion.pipeline import IngestionPipeline
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.embedder import LocalEmbedder
from backend.retrieval.qdrant_store import QdrantVectorStore
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


class SessionMemoryStore:
    """Thread-safe bounded per-session conversation memory."""

    def __init__(self, max_turns: int = 6, max_sessions: int = 256) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._lock = asyncio.Lock()
        self._sessions: dict[str, deque[ChatTurn]] = {}

    async def get_history(self, session_id: str | None) -> list[ChatTurn]:
        if not session_id:
            return []
        async with self._lock:
            buf = self._sessions.get(session_id)
            return list(buf) if buf else []

    async def append_exchange(
        self,
        session_id: str | None,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if not session_id or self._max_turns <= 0:
            return
        async with self._lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    oldest_key = next(iter(self._sessions))
                    del self._sessions[oldest_key]
                self._sessions[session_id] = deque(maxlen=self._max_turns * 2)

            buf = self._sessions[session_id]
            buf.append(ChatTurn(role="user", content=user_message))
            buf.append(ChatTurn(role="assistant", content=assistant_message))


@dataclass(slots=True)
class AppContainer:
    """Holds initialized services for the lifetime of the FastAPI process."""

    settings: Settings
    embedder: LocalEmbedder
    bm25_store: BM25Store
    vector_store: QdrantVectorStore
    reranker: CrossEncoderReranker
    retrieval_service: RetrievalService
    ingestion_pipeline: IngestionPipeline
    llm_client: OpenAICompatibleClient
    rewriter: QueryRewriter
    generation_service: GenerationService
    session_store: SessionMemoryStore
    _extra_clients: list[OpenAICompatibleClient] = field(default_factory=list)

    async def startup(self) -> None:
        self.settings.ensure_directories()
        await self.vector_store.ensure_collection()
        logger.info(
            "InsightRAG initialized for domain '%s' (qdrant_local=%s, collection=%s)",
            self.settings.domain_name,
            self.settings.qdrant_use_local,
            self.settings.qdrant_collection_name,
        )

    async def shutdown(self) -> None:
        for client in self._extra_clients:
            await client.close()
        await self.llm_client.close()
        self.vector_store.close()
        logger.info("InsightRAG resources cleaned up.")


def build_app_container(settings: Settings | None = None) -> AppContainer:
    """Construct all modular services from Pydantic Settings."""
    cfg = settings or get_settings()

    embedder = LocalEmbedder(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        normalize_embeddings=True,
    )
    bm25_store = BM25Store(index_path=cfg.bm25_index_path)
    qdrant_api_key = cfg.qdrant_api_key.get_secret_value() if cfg.qdrant_api_key else None

    vector_store = QdrantVectorStore(
        embedder=embedder,
        collection_name=cfg.qdrant_collection_name,
        vector_size=cfg.embedding_dimension,
        use_local=cfg.qdrant_use_local,
        local_path=cfg.qdrant_local_path,
        host=cfg.qdrant_host,
        port=cfg.qdrant_port,
        api_key=qdrant_api_key,
    )

    reranker = CrossEncoderReranker(
        model_name=cfg.reranker_model,
        device=cfg.reranker_device,
    )

    retrieval_service = RetrievalService(
        vector_store=vector_store,
        bm25_store=bm25_store,
        reranker=reranker,
        dense_top_k=cfg.dense_top_k,
        bm25_top_k=cfg.bm25_top_k,
        rrf_k=cfg.rrf_k,
        rerank_candidates_k=cfg.rerank_candidates_k,
        final_top_k=cfg.final_top_k,
        min_rerank_score=cfg.min_rerank_score,
        min_dense_score=cfg.min_dense_score,
    )

    chunker = StructureAwareChunker(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    ingestion_pipeline = IngestionPipeline(
        chunker=chunker,
        vector_store=vector_store,
        bm25_store=bm25_store,
        upload_dir=cfg.upload_dir,
        max_upload_size_bytes=cfg.max_upload_size_bytes,
    )

    api_key_str = cfg.llm_api_key.get_secret_value()
    llm_client = OpenAICompatibleClient(
        base_url=cfg.llm_base_url,
        api_key=api_key_str,
        model=cfg.llm_model,
        temperature=cfg.llm_temperature,
        max_tokens=cfg.llm_max_tokens,
        timeout_seconds=cfg.llm_timeout_seconds,
    )

    extra_clients: list[OpenAICompatibleClient] = []
    if cfg.llm_rewrite_model != cfg.llm_model:
        rewrite_client = OpenAICompatibleClient(
            base_url=cfg.llm_base_url,
            api_key=api_key_str,
            model=cfg.llm_rewrite_model,
            temperature=0.0,
            max_tokens=128,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
        extra_clients.append(rewrite_client)
    else:
        rewrite_client = llm_client

    rewriter = QueryRewriter(
        llm_client=rewrite_client,
        domain_name=cfg.domain_name,
        rewrite_model=cfg.llm_rewrite_model,
        enabled=cfg.enable_query_rewrite,
        max_history_turns=cfg.max_history_turns,
    )

    generation_service = GenerationService(
        retrieval_service=retrieval_service,
        rewriter=rewriter,
        llm_client=llm_client,
        domain_assistant_role=cfg.domain_assistant_role,
        refusal_message=cfg.refusal_message,
        max_history_turns=cfg.max_history_turns,
    )

    session_store = SessionMemoryStore(max_turns=cfg.max_history_turns)

    return AppContainer(
        settings=cfg,
        embedder=embedder,
        bm25_store=bm25_store,
        vector_store=vector_store,
        reranker=reranker,
        retrieval_service=retrieval_service,
        ingestion_pipeline=ingestion_pipeline,
        llm_client=llm_client,
        rewriter=rewriter,
        generation_service=generation_service,
        session_store=session_store,
        _extra_clients=extra_clients,
    )