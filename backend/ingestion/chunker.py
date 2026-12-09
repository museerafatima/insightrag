"""Structure-aware text chunker with rich provenance metadata."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from backend.ingestion.parsers import ParsedDocument, ParsedSection

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class DocumentChunk:
    """A single indexed chunk ready for dense and lexical retrieval."""

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    content_hash: str
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """Serialize chunk text and metadata into a Qdrant/BM25 payload dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_filename": self.source_filename,
            "chunk_index": self.chunk_index,
            "section_heading": self.section_heading,
            "page_number": self.page_number,
            "content_hash": self.content_hash,
            "text": self.text,
            "metadata": self.metadata,
        }


class StructureAwareChunker:
    """Splits parsed sections into bounded chunks while preserving headings and context."""

    def __init__(self, chunk_size: int = 750, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def compute_sha256(text: str) -> str:
        """Compute deterministic SHA-256 hex digest for chunk content."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def make_document_id(source_filename: str, raw_bytes: bytes) -> str:
        """Compute deterministic document ID from filename and file bytes."""
        digest = hashlib.sha256(f"{source_filename}:".encode("utf-8") + raw_bytes).hexdigest()
        return f"doc_{digest[:16]}"

    def _split_long_block(self, block: str, max_len: int) -> list[str]:
        """Split a block exceeding max_len at sentence or word boundaries."""
        if len(block) <= max_len:
            return [block]

        sentences = _SENTENCE_SPLIT_RE.split(block)
        pieces: list[str] = []
        current = ""

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_len:
                if current:
                    pieces.append(current.strip())
                    current = ""
                words = sent.split()
                word_buf = ""
                for word in words:
                    candidate = f"{word_buf} {word}".strip() if word_buf else word
                    if len(candidate) <= max_len:
                        word_buf = candidate
                    else:
                        if word_buf:
                            pieces.append(word_buf)
                        word_buf = word[:max_len]
                if word_buf:
                    current = word_buf
            else:
                candidate = f"{current} {sent}".strip() if current else sent
                if len(candidate) <= max_len:
                    current = candidate
                else:
                    if current:
                        pieces.append(current.strip())
                    current = sent

        if current:
            pieces.append(current.strip())
        return pieces

    def _chunk_section(self, section: ParsedSection) -> list[str]:
        """Chunk a single ParsedSection respecting paragraph and sentence boundaries."""
        heading_prefix = f"[{section.section_heading}]\n" if section.section_heading else ""
        effective_limit = max(100, self.chunk_size - len(heading_prefix))

        paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]
        raw_units: list[str] = []
        for para in paragraphs:
            raw_units.extend(self._split_long_block(para, effective_limit))

        windows: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        expanded_units: list[str] = []
        step = max(1, effective_limit - max(0, self.chunk_overlap))
        for unit in raw_units:
            u = unit.strip()
            if not u:
                continue
            if len(u) <= effective_limit:
                expanded_units.append(u)
            else:
                start = 0
                while start < len(u):
                    part = u[start : start + effective_limit].strip()
                    if part:
                        expanded_units.append(part)
                    if start + effective_limit >= len(u):
                        break
                    start += step

        for unit in expanded_units:
            unit_len = len(unit) + (2 if current_parts else 0)
            if current_parts and current_len + unit_len > effective_limit:
                windows.append("\n\n".join(current_parts))
                if self.chunk_overlap > 0:
                    tail = windows[-1][-self.chunk_overlap :].strip()[:effective_limit]
                    current_parts = [tail] if tail else []
                    current_len = len(tail) if tail else 0
                else:
                    current_parts = []
                    current_len = 0

            current_parts.append(unit)
            current_len += len(unit) + (2 if len(current_parts) > 1 else 0)

        if current_parts:
            windows.append("\n\n".join(current_parts))

        results: list[str] = []
        for win in windows:
            combined = f"{heading_prefix}{win}".strip()
            if len(combined) > self.chunk_size:
                combined = combined[: self.chunk_size].strip()
            if combined:
                results.append(combined)
        return results

    def chunk_document(self, document: ParsedDocument, document_id: str) -> list[DocumentChunk]:
        """Convert a ParsedDocument into ordered DocumentChunk items with metadata."""
        chunks: list[DocumentChunk] = []
        global_index = 0

        for sec_idx, section in enumerate(document.sections):
            section_texts = self._chunk_section(section)
            for text in section_texts:
                content_hash = self.compute_sha256(text)
                chunk_id = f"{document_id}_c{global_index:04d}"
                chunk_meta: dict[str, Any] = {
                    "file_extension": document.file_extension,
                    "section_index": sec_idx,
                    "char_length": len(text),
                    **section.extra_metadata,
                }
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        source_filename=document.source_filename,
                        chunk_index=global_index,
                        text=text,
                        content_hash=content_hash,
                        section_heading=section.section_heading,
                        page_number=section.page_number,
                        metadata=chunk_meta,
                    )
                )
                global_index += 1

        logger.info(
            "Chunked '%s' (doc_id=%s) into %d chunks (size=%d, overlap=%d)",
            document.source_filename,
            document_id,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks