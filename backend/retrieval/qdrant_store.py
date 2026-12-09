"""Qdrant vector store using embedded on-disk mode (no Docker, no server)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.ingestion.chunker import DocumentChunk
from backend.retrieval.embedder import LocalEmbedder

logger = logging.getLogger(__name__)


class QdrantStoreError(RuntimeError):
    """Raised when Qdrant initialization, upsert, search, or deletion fails."""


@dataclass(slots=True)
class DenseHit:
    """Dense vector search hit from Qdrant."""

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    score: float
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _chunk_id_to_point_uuid(chunk_id: str) -> str:
    """Convert any string chunk_id into a deterministic UUIDv5 for Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class QdrantVectorStore:
    """Manages collection setup, chunk embedding, dense search, and document cleanup."""

    def __init__(
        self,
        embedder: LocalEmbedder,
        collection_name: str,
        vector_size: int = 384,
        use_local: bool = True,
        local_path: Path = Path("./data/qdrant_storage"),
        host: str = "localhost",
        port: int = 6333,
        api_key: str | None = None,
    ) -> None:
        # use_local, host, port and api_key are accepted so existing callers
        # keep working, but this version always runs embedded.
        self._embedder = embedder
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.local_path = Path(local_path or "./data/qdrant_storage")
        self._client: QdrantClient | None = None
        self._lock = asyncio.Lock()

    def _get_client_sync(self) -> QdrantClient:
        if self._client is None:
            try:
                self.local_path.mkdir(parents=True, exist_ok=True)
                logger.info("Initializing local on-disk Qdrant client at '%s'", self.local_path)
                self._client = QdrantClient(path=str(self.local_path))
            except Exception as exc:
                raise QdrantStoreError(f"Failed to open local Qdrant: {exc}") from exc
        return self._client

    def _ensure_collection_sync(self, client: QdrantClient) -> None:
        try:
            collections_resp = client.get_collections()
            existing_names = {col.name for col in collections_resp.collections}
            if self.collection_name not in existing_names:
                logger.info(
                    "Creating Qdrant collection '%s' (dim=%s, metric=COSINE)",
                    self.collection_name,
                    self.vector_size,
                )
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE,
                    ),
                )
        except QdrantStoreError:
            raise
        except Exception as exc:
            raise QdrantStoreError(
                f"Failed ensuring Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    async def ensure_collection(self) -> None:
        """Ensure target collection exists in Qdrant."""
        async with self._lock:
            def _op() -> None:
                client = self._get_client_sync()
                self._ensure_collection_sync(client)

            await asyncio.to_thread(_op)

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed chunks with local BGE model and upsert points into Qdrant."""
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        vectors = await self._embedder.embed_documents(texts)
        if len(vectors) != len(chunks):
            raise QdrantStoreError("Embedding count did not match chunk count.")

        async with self._lock:
            def _upsert_op() -> None:
                client = self._get_client_sync()
                self._ensure_collection_sync(client)
                points = [
                    PointStruct(
                        id=_chunk_id_to_point_uuid(chunk.chunk_id),
                        vector=vec,
                        payload=chunk.to_payload(),
                    )
                    for chunk, vec in zip(chunks, vectors)
                ]
                client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )

            await asyncio.to_thread(_upsert_op)

        logger.info("Upserted %d chunks into Qdrant collection '%s'", len(chunks), self.collection_name)
        return len(chunks)

    async def delete_document(self, document_id: str) -> None:
        """Delete all vector points belonging to document_id."""
        async with self._lock:
            def _delete_op() -> None:
                client = self._get_client_sync()
                self._ensure_collection_sync(client)
                doc_filter = Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                )
                client.delete(
                    collection_name=self.collection_name,
                    points_selector=doc_filter,
                    wait=True,
                )

            await asyncio.to_thread(_delete_op)

    async def search(self, query: str, top_k: int = 15) -> list[DenseHit]:
        """Embed query and retrieve top_k nearest chunks by cosine similarity."""
        if top_k <= 0 or not query.strip():
            return []

        query_vector = await self._embedder.embed_query(query)

        async with self._lock:
            def _search_op() -> list[DenseHit]:
                client = self._get_client_sync()
                self._ensure_collection_sync(client)
                response = client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=top_k,
                    with_payload=True,
                )
                hits: list[DenseHit] = []
                for point in response.points:
                    payload = point.payload or {}
                    hits.append(
                        DenseHit(
                            chunk_id=str(payload.get("chunk_id", point.id)),
                            document_id=str(payload.get("document_id", "")),
                            source_filename=str(payload.get("source_filename", "unknown")),
                            chunk_index=int(payload.get("chunk_index", 0)),
                            text=str(payload.get("text", "")),
                            score=float(point.score if point.score is not None else 0.0),
                            section_heading=payload.get("section_heading"),
                            page_number=payload.get("page_number"),
                            metadata=dict(payload.get("metadata") or {}),
                        )
                    )
                return hits

            return await asyncio.to_thread(_search_op)

    async def health_check(self) -> bool:
        """Verify Qdrant connectivity and collection readiness."""
        async with self._lock:
            def _check() -> bool:
                try:
                    client = self._get_client_sync()
                    self._ensure_collection_sync(client)
                    return True
                except Exception as exc:
                    logger.warning("Qdrant health check failed: %s", exc)
                    return False

            return await asyncio.to_thread(_check)

    def close(self) -> None:
        """Close the Qdrant client cleanly if initialized."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                logger.warning("Error closing Qdrant client: %s", exc)
            finally:
                self._client = None