"""Persistent BM25 lexical index with disk serialization and document deletion."""

from __future__ import annotations

import asyncio
import logging
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "will", "with",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize text into lowercase lexical tokens for BM25 indexing and search."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered if filtered else tokens


@dataclass(slots=True)
class BM25Record:
    """Stored chunk record and pre-tokenized terms inside the BM25 index."""

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    content_hash: str
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens: list[str] = field(default_factory=list)


@dataclass(slots=True)
class BM25Hit:
    """Lexical search result item."""

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: int
    text: str
    score: float
    section_heading: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Store:
    """Thread-safe BM25Okapi index persisted to disk via atomic pickle replacement."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._lock = asyncio.Lock()
        self._records: list[BM25Record] = []
        self._bm25: BM25Okapi | None = None
        self._load_if_exists()

    def _rebuild_index(self) -> None:
        if self._records:
            corpus = [rec.tokens for rec in self._records]
            self._bm25 = BM25Okapi(corpus)
        else:
            self._bm25 = None

    def _save_sync(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.index_path.with_suffix(f"{self.index_path.suffix}.tmp")
        payload = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "source_filename": r.source_filename,
                "chunk_index": r.chunk_index,
                "text": r.text,
                "content_hash": r.content_hash,
                "section_heading": r.section_heading,
                "page_number": r.page_number,
                "metadata": r.metadata,
                "tokens": r.tokens,
            }
            for r in self._records
        ]
        with temp_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(self.index_path)

    def _load_if_exists(self) -> None:
        if not self.index_path.exists():
            return
        try:
            with self.index_path.open("rb") as fh:
                raw_items = pickle.load(fh)
            if not isinstance(raw_items, list):
                logger.warning("Ignoring malformed BM25 index file at %s", self.index_path)
                return
            self._records = [
                BM25Record(
                    chunk_id=str(item["chunk_id"]),
                    document_id=str(item["document_id"]),
                    source_filename=str(item["source_filename"]),
                    chunk_index=int(item["chunk_index"]),
                    text=str(item["text"]),
                    content_hash=str(item["content_hash"]),
                    section_heading=item.get("section_heading"),
                    page_number=item.get("page_number"),
                    metadata=dict(item.get("metadata") or {}),
                    tokens=list(item.get("tokens") or tokenize_for_bm25(str(item["text"]))),
                )
                for item in raw_items
            ]
            self._rebuild_index()
            logger.info("Loaded %d chunks into BM25 index from %s", len(self._records), self.index_path)
        except Exception as exc:
            logger.error("Failed loading BM25 index from %s: %s", self.index_path, exc)
            self._records = []
            self._bm25 = None

    @property
    def chunk_count(self) -> int:
        return len(self._records)

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate indexed document metadata from BM25 records."""
        grouped: dict[str, dict[str, Any]] = {}
        for rec in self._records:
            entry = grouped.get(rec.document_id)
            if entry is None:
                grouped[rec.document_id] = {
                    "document_id": rec.document_id,
                    "source_filename": rec.source_filename,
                    "chunk_count": 1,
                    "char_count": len(rec.text),
                }
            else:
                entry["chunk_count"] += 1
                entry["char_count"] += len(rec.text)
        return sorted(grouped.values(), key=lambda x: x["source_filename"].lower())

    async def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert chunks into the BM25 index and persist to disk."""
        if not chunks:
            return 0
        async with self._lock:
            by_id: dict[str, BM25Record] = {rec.chunk_id: rec for rec in self._records}
            for chunk in chunks:
                by_id[chunk.chunk_id] = BM25Record(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source_filename=chunk.source_filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    content_hash=chunk.content_hash,
                    section_heading=chunk.section_heading,
                    page_number=chunk.page_number,
                    metadata=dict(chunk.metadata),
                    tokens=tokenize_for_bm25(f"{chunk.section_heading or ''} {chunk.text}"),
                )
            self._records = sorted(
                by_id.values(),
                key=lambda r: (r.document_id, r.chunk_index),
            )
            self._rebuild_index()
            await asyncio.to_thread(self._save_sync)
            return len(chunks)

    async def delete_document(self, document_id: str) -> int:
        """Remove all chunks belonging to document_id and persist the updated index."""
        async with self._lock:
            before = len(self._records)
            self._records = [r for r in self._records if r.document_id != document_id]
            removed = before - len(self._records)
            if removed > 0:
                self._rebuild_index()
                await asyncio.to_thread(self._save_sync)
            return removed

    async def search(self, query: str, top_k: int = 15) -> list[BM25Hit]:
        """Search the BM25 index for top_k matching chunks."""
        if top_k <= 0 or not query.strip():
            return []
        async with self._lock:
            if not self._bm25 or not self._records:
                return []
            query_tokens = tokenize_for_bm25(query)
            if not query_tokens:
                return []
            scores = self._bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda idx: float(scores[idx]),
                reverse=True,
            )[:top_k]

            hits: list[BM25Hit] = []
            for idx in ranked_indices:
                score = float(scores[idx])
                if score <= 0.0:
                    continue
                rec = self._records[idx]
                hits.append(
                    BM25Hit(
                        chunk_id=rec.chunk_id,
                        document_id=rec.document_id,
                        source_filename=rec.source_filename,
                        chunk_index=rec.chunk_index,
                        text=rec.text,
                        score=score,
                        section_heading=rec.section_heading,
                        page_number=rec.page_number,
                        metadata=dict(rec.metadata),
                    )
                )
            return hits