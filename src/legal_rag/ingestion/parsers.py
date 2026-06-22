"""
ingestion/parsers.py
----------------------
Multi-parser abstraction for legal contract PDFs.

Adapted from rag-eval-lab-develop/parsers/{base,pdf_parser}.py.
Only the PDF parsers were carried over — rag-eval-lab's HTML/markdown
parsers aren't relevant here since contracts arrive as PDFs.

Why two PDF parsers?
---------------------
  PyMuPDF (fitz)   — fast, good for clean single-column text.
  pdfplumber       — slower, but much better at preserving table
                      structure and multi-column layouts, which matters
                      for contracts with payment schedules, fee tables,
                      and exhibits.

Output format changed from the original (list of page dicts) to a single
concatenated document string + page-boundary metadata. This is because
the legal_chunker needs to see clause boundaries that often span pages
(e.g. a indemnification clause starting on page 3 and continuing onto
page 4) — chunking per-page like the original would silently cut clauses
in half at page boundaries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ParsedDocument:
    """Standardized parser output — one per source file."""

    text: str                              # full document text, concatenated across pages
    source_path: str
    parser_name: str
    page_boundaries: list[int] = field(default_factory=list)  # char offset where each page starts
    page_count: int = 0


class BaseParser(ABC):
    """Base class for all contract parsers."""

    name: str = "base"

    @abstractmethod
    def parse(self, file_path: str | Path) -> ParsedDocument:
        """Parse a PDF file into a ParsedDocument."""
        raise NotImplementedError


class PyMuPDFParser(BaseParser):
    """Fast parser, best for clean single-column contracts."""

    name = "pymupdf"

    def parse(self, file_path: str | Path) -> ParsedDocument:
        import fitz  # PyMuPDF

        file_path = str(file_path)
        text_parts: list[str] = []
        page_boundaries: list[int] = []
        offset = 0

        try:
            doc = fitz.open(file_path)
            for page in doc:
                page_text = page.get_text("text").strip()
                page_boundaries.append(offset)
                text_parts.append(page_text)
                offset += len(page_text) + 1  # +1 for the join separator
            page_count = len(doc)
            doc.close()
        except Exception as e:
            logger.error("PyMuPDF failed to parse %s: %s", file_path, e)
            return ParsedDocument(text="", source_path=file_path, parser_name=self.name)

        full_text = "\n".join(text_parts)
        return ParsedDocument(
            text=full_text,
            source_path=file_path,
            parser_name=self.name,
            page_boundaries=page_boundaries,
            page_count=page_count,
        )


class PDFPlumberParser(BaseParser):
    """Slower but better at tables and multi-column layouts — recommended
    default for contracts with exhibits, fee schedules, or payment tables."""

    name = "pdfplumber"

    def parse(self, file_path: str | Path) -> ParsedDocument:
        import pdfplumber

        file_path = str(file_path)
        text_parts: list[str] = []
        page_boundaries: list[int] = []
        offset = 0

        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = (page.extract_text() or "").strip()
                    page_boundaries.append(offset)
                    text_parts.append(page_text)
                    offset += len(page_text) + 1
                page_count = len(pdf.pages)
        except Exception as e:
            logger.error("pdfplumber failed to parse %s: %s", file_path, e)
            return ParsedDocument(text="", source_path=file_path, parser_name=self.name)

        full_text = "\n".join(text_parts)
        return ParsedDocument(
            text=full_text,
            source_path=file_path,
            parser_name=self.name,
            page_boundaries=page_boundaries,
            page_count=page_count,
        )


_PARSERS: dict[str, type[BaseParser]] = {
    "pymupdf": PyMuPDFParser,
    "pdfplumber": PDFPlumberParser,
}


def get_parser(name: str) -> BaseParser:
    """Factory — get_parser('pdfplumber') or get_parser('pymupdf')."""
    if name not in _PARSERS:
        raise ValueError(f"Unknown parser '{name}'. Available: {list(_PARSERS.keys())}")
    return _PARSERS[name]()


def parse_with_both(file_path: str | Path) -> dict[str, ParsedDocument]:
    """
    Parse the same file with both parsers — used by the eval dashboard
    (Phase 7) to compare extraction quality side by side.
    """
    return {
        "pymupdf": PyMuPDFParser().parse(file_path),
        "pdfplumber": PDFPlumberParser().parse(file_path),
    }