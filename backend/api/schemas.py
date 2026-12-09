"""Pydantic v2 request and response schemas for InsightRAG API endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HistoryTurnInput(BaseModel):
    """Client-supplied conversation turn for stateless or session-augmented chat."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatStreamRequest(BaseModel):
    """Payload for streaming chat with optional session ID and prior conversation turns."""

    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128)
    history: list[HistoryTurnInput] = Field(default_factory=list, max_length=40)


class DocumentInfo(BaseModel):
    """Metadata summary for an indexed HR policy document."""

    document_id: str
    source_filename: str
    chunk_count: int
    char_count: int


class UploadDocumentResponse(BaseModel):
    """Response returned after ingesting and indexing a document."""

    document_id: str
    source_filename: str
    chunks_created: int
    total_characters: int
    sections_parsed: int
    elapsed_ms: float
    warnings: list[str] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document from vector and lexical stores."""

    document_id: str
    deleted: bool
    bm25_chunks_removed: int


class HealthResponse(BaseModel):
    """Service readiness and component status payload."""

    status: Literal["ok", "degraded"]
    app_name: str
    domain_name: str
    qdrant_healthy: bool
    bm25_chunks_indexed: int
    llm_model: str
    embedding_model: str
    reranker_model: str