"""End-to-end ingestion pipeline orchestrating parsing, chunking, and indexing."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from backend.ingestion.chunker import DocumentChunk, StructureAwareChunker
from backend.ingestion.parsers import DocumentParseError, parse_document

logger = logging.getLogger(__name__)


class VectorIndexWriter(Protocol):
    """Protocol for dense vector store indexing."""

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> int: ...


class LexicalIndexWriter(Protocol):
    """Protocol for lexical BM25 index updates."""

    async def add_chunks(self, chunks: list[DocumentChunk]) -> int: ...


@dataclass(slots=True)
class IngestionResult:
    """Summary returned after ingesting a single document."""

    document_id: str
    source_filename: str
    chunks_created: int
    total_characters: int
    stored_file_path: str
    elapsed_ms: float
    sections_parsed: int = 0
    warnings: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Coordinates file persistence, structure-aware chunking, and dual indexing."""

    def __init__(
        self,
        chunker: StructureAwareChunker,
        vector_store: VectorIndexWriter,
        bm25_store: LexicalIndexWriter,
        upload_dir: Path,
        max_upload_size_bytes: int,
    ) -> None:
        self._chunker = chunker
        self._vector_store = vector_store
        self._bm25_store = bm25_store
        self._upload_dir = upload_dir
        self._max_upload_size_bytes = max_upload_size_bytes

    async def ingest_bytes(self, content: bytes, filename: str) -> IngestionResult:
        """Validate, parse, chunk, save, and index an uploaded document."""
        start = time.perf_counter()

        if len(content) > self._max_upload_size_bytes:
            max_mb = self._max_upload_size_bytes / (1024 * 1024)
            raise DocumentParseError(
                f"File '{filename}' exceeds maximum allowed size of {max_mb:.1f} MB."
            )

        parsed = await asyncio.to_thread(parse_document, content, filename)
        document_id = self._chunker.make_document_id(filename, content)
        chunks = await asyncio.to_thread(self._chunker.chunk_document, parsed, document_id)

        if not chunks:
            raise DocumentParseError(f"Document '{filename}' produced zero chunks after processing.")

        self._upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        stored_path = self._upload_dir / f"{document_id}_{safe_name}"
        await asyncio.to_thread(stored_path.write_bytes, content)

        await self._vector_store.upsert_chunks(chunks)
        await self._bm25_store.add_chunks(chunks)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "Ingested '%s' as %s: %d chunks in %.1f ms",
            filename,
            document_id,
            len(chunks),
            elapsed_ms,
        )

        return IngestionResult(
            document_id=document_id,
            source_filename=filename,
            chunks_created=len(chunks),
            total_characters=parsed.total_characters,
            stored_file_path=str(stored_path),
            elapsed_ms=round(elapsed_ms, 2),
            sections_parsed=len(parsed.sections),
        )