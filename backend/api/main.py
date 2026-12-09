"""FastAPI application entrypoint exposing health, document management, and SSE chat routes."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.api.dependencies import AppContainer, build_app_container
from backend.api.schemas import (
    ChatStreamRequest,
    DeleteDocumentResponse,
    DocumentInfo,
    HealthResponse,
    UploadDocumentResponse,
)
from backend.config.settings import get_settings
from backend.generation.service import ChatTurn
from backend.ingestion.parsers import DocumentParseError, SUPPORTED_EXTENSIONS
from backend.retrieval.qdrant_store import QdrantStoreError

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    """Format an event and JSON payload according to Server-Sent Events protocol."""
    serialized = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {serialized}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container = build_app_container(settings)
    app.state.container = container
    await container.startup()
    try:
        yield
    finally:
        await container.shutdown()


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=f"Modular RAG API for {settings.domain_name}",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_container(request: Request) -> AppContainer:
    container: AppContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        container = build_app_container(get_settings())
        request.app.state.container = container
    return container


@app.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    container = _get_container(request)
    qdrant_ok = await container.vector_store.health_check()
    return HealthResponse(
        status="ok" if qdrant_ok else "degraded",
        app_name=container.settings.app_name,
        domain_name=container.settings.domain_name,
        qdrant_healthy=qdrant_ok,
        bm25_chunks_indexed=container.bm25_store.chunk_count,
        llm_model=container.settings.llm_model,
        embedding_model=container.settings.embedding_model,
        reranker_model=container.settings.reranker_model,
    )


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents(request: Request) -> list[DocumentInfo]:
    container = _get_container(request)
    docs = container.bm25_store.list_documents()
    return [DocumentInfo(**doc) for doc in docs]


@app.post(
    "/documents/upload",
    response_model=UploadDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> UploadDocumentResponse:
    container = _get_container(request)
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{ext or 'none'}'. "
                f"Allowed extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            ),
        )

    raw_bytes = await file.read()
    try:
        result = await container.ingestion_pipeline.ingest_bytes(
            content=raw_bytes,
            filename=filename,
        )
    except DocumentParseError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except QdrantStoreError as exc:
        logger.exception("Vector store error during document upload")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector index unavailable: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error ingesting '%s'", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest document due to an internal error.",
        ) from exc

    return UploadDocumentResponse(
        document_id=result.document_id,
        source_filename=result.source_filename,
        chunks_created=result.chunks_created,
        total_characters=result.total_characters,
        sections_parsed=result.sections_parsed,
        elapsed_ms=result.elapsed_ms,
        warnings=result.warnings,
    )


@app.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(request: Request, document_id: str) -> DeleteDocumentResponse:
    container = _get_container(request)
    clean_id = document_id.strip()
    if not clean_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document_id.")

    try:
        await container.vector_store.delete_document(clean_id)
        removed = await container.bm25_store.delete_document(clean_id)
    except QdrantStoreError as exc:
        logger.exception("Failed deleting document '%s' from Qdrant", clean_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed deleting document from vector store: {exc}",
        ) from exc

    return DeleteDocumentResponse(
        document_id=clean_id,
        deleted=removed > 0,
        bm25_chunks_removed=removed,
    )


@app.post("/chat/stream")
async def chat_stream(request: Request, payload: ChatStreamRequest) -> StreamingResponse:
    container = _get_container(request)
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty.",
        )

    session_history = await container.session_store.get_history(payload.session_id)
    explicit_history = [
        ChatTurn(role=turn.role, content=turn.content) for turn in payload.history
    ]
    combined_history = session_history if session_history else explicit_history

    async def event_generator() -> AsyncIterator[str]:
        final_answer = ""
        try:
            async for event in container.generation_service.stream_answer(
                question=question,
                history=combined_history,
            ):
                if event.event_type == "done":
                    final_answer = str(event.data.get("answer", ""))
                yield _format_sse(event.event_type, event.data)

            if final_answer and payload.session_id:
                await container.session_store.append_exchange(
                    session_id=payload.session_id,
                    user_message=question,
                    assistant_message=final_answer,
                )
        except Exception as exc:
            logger.exception("Unhandled error during SSE chat stream")
            yield _format_sse("error", {"message": f"Stream failed: {exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )