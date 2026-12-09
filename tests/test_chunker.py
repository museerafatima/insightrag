"""Unit tests for document parsing and structure-aware chunking."""

from __future__ import annotations

import pytest

from backend.ingestion.chunker import StructureAwareChunker
from backend.ingestion.parsers import DocumentParseError, parse_document


def test_parse_markdown_preserves_headings() -> None:
    md_bytes = (
        "# Annual Leave Policy\n\n"
        "Full-time employees accrue 20 days of paid annual leave per calendar year.\n\n"
        "## Carryover Rules\n\n"
        "Up to 5 unused leave days may be carried over into Q1 of the following year.\n"
    ).encode("utf-8")

    parsed = parse_document(md_bytes, "leave_policy.md")
    assert parsed.source_filename == "leave_policy.md"
    assert parsed.file_extension == ".md"
    assert len(parsed.sections) == 2
    assert parsed.sections[0].section_heading == "Annual Leave Policy"
    assert parsed.sections[1].section_heading == "Carryover Rules"


def test_parse_rejects_empty_or_unsupported_file() -> None:
    with pytest.raises(DocumentParseError):
        parse_document(b"", "empty.txt")

    with pytest.raises(DocumentParseError):
        parse_document(b"some content", "archive.zip")


def test_chunker_assigns_deterministic_ids_and_respects_size() -> None:
    text = (
        "# Remote Work Policy\n\n"
        + "Employees working remotely must maintain core hours from 10:00 AM to 4:00 PM. " * 25
    ).encode("utf-8")

    parsed = parse_document(text, "remote_work.md")
    chunker = StructureAwareChunker(chunk_size=300, chunk_overlap=50)
    doc_id = chunker.make_document_id("remote_work.md", text)
    chunks = chunker.chunk_document(parsed, doc_id)

    assert len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.section_heading == "Remote Work Policy" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)