"""Structure-aware parsers for PDF, DOCX, TXT, and MD files."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z0-9][A-Z0-9\s&/:-]{3,80}$")
_NUMBERED_SECTION_RE = re.compile(r"^(?:Section\s+)?\d+(?:\.\d+)*[.)]?\s+[A-Z][A-Za-z0-9\s,&/-]{2,80}$")


@dataclass(slots=True)
class ParsedSection:
    """A structural block extracted from a parsed document."""

    text: str
    section_heading: str | None = None
    page_number: int | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    """Normalized representation of a parsed source file."""

    source_filename: str
    file_extension: str
    sections: list[ParsedSection]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_characters(self) -> int:
        return sum(len(sec.text) for sec in self.sections)


class DocumentParseError(ValueError):
    """Raised when a document cannot be parsed or is unsupported."""


def _normalize_whitespace(text: str) -> str:
    """Clean excessive blank lines and trailing spaces while preserving paragraph breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
        else:
            blank_count = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _infer_heading(line: str) -> str | None:
    """Detect markdown headings or clear policy section headers."""
    md_match = _MD_HEADING_RE.match(line)
    if md_match:
        return md_match.group(2).strip()
    if len(line) <= 90 and not line.endswith((".", ",", ";", ":")):
        if _ALL_CAPS_HEADING_RE.match(line) or _NUMBERED_SECTION_RE.match(line):
            return line.strip()
    return None


def _split_text_into_sections(
    raw_text: str,
    page_number: int | None = None,
    initial_heading: str | None = None,
) -> list[ParsedSection]:
    """Group paragraphs under the most recent detected section heading."""
    normalized = _normalize_whitespace(raw_text)
    if not normalized:
        return []

    sections: list[ParsedSection] = []
    current_heading = initial_heading
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = "\n\n".join(buffer).strip()
            if joined:
                sections.append(
                    ParsedSection(
                        text=joined,
                        section_heading=current_heading,
                        page_number=page_number,
                    )
                )
            buffer.clear()

    for paragraph in normalized.split("\n\n"):
        para = paragraph.strip()
        if not para:
            continue

        lines = para.splitlines()
        first_line_heading = _infer_heading(lines[0])
        if first_line_heading and len(lines) == 1:
            flush_buffer()
            current_heading = first_line_heading
        elif first_line_heading and len(lines) > 1:
            flush_buffer()
            current_heading = first_line_heading
            remainder = "\n".join(lines[1:]).strip()
            if remainder:
                buffer.append(remainder)
                flush_buffer()
        else:
            buffer.append(para)

    flush_buffer()
    return sections


def _parse_txt_or_md(content: bytes, filename: str, ext: str) -> ParsedDocument:
    """Parse plain text or Markdown bytes into structured sections."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1", errors="replace")
        logger.warning("Decoded %s using latin-1 fallback", filename)

    sections = _split_text_into_sections(text, page_number=None)
    if not sections:
        raise DocumentParseError(f"No readable text found in '{filename}'.")

    return ParsedDocument(
        source_filename=filename,
        file_extension=ext,
        sections=sections,
        metadata={"section_count": len(sections)},
    )


def _parse_pdf(content: bytes, filename: str) -> ParsedDocument:
    """Parse PDF bytes page-by-page using pypdf."""
    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open PDF '{filename}': {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise DocumentParseError(f"PDF '{filename}' is password-protected.")
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(f"Unable to decrypt PDF '{filename}': {exc}") from exc

    sections: list[ParsedSection] = []
    active_heading: str | None = None

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Failed extracting page %d from '%s': %s", page_idx, filename, exc)
            continue

        page_sections = _split_text_into_sections(
            page_text,
            page_number=page_idx,
            initial_heading=active_heading,
        )
        for sec in page_sections:
            if sec.section_heading:
                active_heading = sec.section_heading
            sections.append(sec)

    if not sections:
        raise DocumentParseError(f"No extractable text found in PDF '{filename}'.")

    return ParsedDocument(
        source_filename=filename,
        file_extension=".pdf",
        sections=sections,
        metadata={"page_count": len(reader.pages), "section_count": len(sections)},
    )


def _parse_docx(content: bytes, filename: str) -> ParsedDocument:
    """Parse DOCX bytes preserving headings, paragraphs, and table rows."""
    try:
        doc = DocxDocument(BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open DOCX '{filename}': {exc}") from exc

    sections: list[ParsedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = "\n\n".join(buffer).strip()
            if joined:
                sections.append(
                    ParsedSection(
                        text=joined,
                        section_heading=current_heading,
                        page_number=None,
                    )
                )
            buffer.clear()

    for para in doc.paragraphs:
        text = re.sub(r"\s+", " ", para.text).strip()
        if not text:
            continue

        style_name = (para.style.name if para.style and para.style.name else "").lower()
        if "heading" in style_name or "title" in style_name:
            flush_buffer()
            current_heading = text
        else:
            inferred = _infer_heading(text)
            if inferred and len(text) <= 80:
                flush_buffer()
                current_heading = inferred
            else:
                buffer.append(text)

    flush_buffer()

    for table_idx, table in enumerate(doc.tables, start=1):
        row_lines: list[str] = []
        for row in table.rows:
            cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
            non_empty = [c for c in cells if c]
            if non_empty:
                row_lines.append(" | ".join(non_empty))
        if row_lines:
            sections.append(
                ParsedSection(
                    text="\n".join(row_lines),
                    section_heading=current_heading or f"Table {table_idx}",
                    page_number=None,
                    extra_metadata={"content_type": "table", "table_index": table_idx},
                )
            )

    if not sections:
        raise DocumentParseError(f"No readable content found in DOCX '{filename}'.")

    return ParsedDocument(
        source_filename=filename,
        file_extension=".docx",
        sections=sections,
        metadata={"section_count": len(sections), "table_count": len(doc.tables)},
    )


def parse_document(content: bytes, filename: str) -> ParsedDocument:
    """Parse a document's raw bytes based on its file extension."""
    if not content:
        raise DocumentParseError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported_str = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentParseError(
            f"Unsupported file extension '{ext or 'none'}' for '{filename}'. "
            f"Supported formats: {supported_str}."
        )

    if ext in {".txt", ".md"}:
        parsed = _parse_txt_or_md(content, filename, ext)
    elif ext == ".pdf":
        parsed = _parse_pdf(content, filename)
    else:
        parsed = _parse_docx(content, filename)

    logger.info(
        "Parsed '%s' (%s) into %d sections (%d chars)",
        filename,
        ext,
        len(parsed.sections),
        parsed.total_characters,
    )
    return parsed