"""
ingestion/legal_chunker.py
-----------------------------
Clause-aware chunking for legal contracts.

Why not generic recursive/fixed-size chunking?
-------------------------------------------------
A fixed-size or recursive-character chunker (e.g. split every 512 tokens)
will frequently cut a clause in half — e.g. the indemnification clause's
trigger condition ends up in chunk N while its liability cap ends up in
chunk N+1. For legal text this is worse than for general prose, because:

  1. Clauses are the unit of legal meaning. A retrieved half-clause can
     misrepresent an obligation (e.g. retrieving "the Licensee shall
     indemnify the Licensor" without the carve-outs that follow it).
  2. Citation matters. The pipeline (Phase 6) needs to cite "Section 8.2"
     in its answer — that's only possible if chunks carry section
     identity, which a sliding window over raw characters doesn't.

How it works
-------------
  1. Detect clause/section boundaries using legal document structure
     patterns: "Section 4.2", "Article III", "§ 7", "8.1 Termination",
     numbered/lettered sub-clauses.
  2. Each chunk = one clause (or a contiguous run of short clauses that
     together stay under chunk_size).
  3. Clauses longer than chunk_size get split with overlap, but RETAIN
     their section number in metadata — so even a split clause is still
     citable to the correct section.
  4. Chunks below min_chunk_size (e.g. a bare heading with no body text)
     are merged into the next chunk rather than discarded, so no section
     identity is silently lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


# Matches the START of a new clause/section. Order matters — more specific
# patterns first. Captures the section identifier in group(1) where possible.
_SECTION_PATTERNS: list[re.Pattern[str]] = [
    # "Section 4.2", "Section 4.2.1", "SECTION 4.2 -"
    re.compile(r"^\s*(Section\s+\d+(?:\.\d+)*)\b[\.\:\-\s]*", re.IGNORECASE | re.MULTILINE),
    # "Article III", "ARTICLE 4", "Article IV."
    re.compile(r"^\s*(Article\s+[IVXLCDM\d]+)\b[\.\:\-\s]*", re.IGNORECASE | re.MULTILINE),
    # "§ 7", "§7.2", "§ 12.1.3"
    re.compile(r"^\s*(§\s*\d+(?:\.\d+)*)\b[\.\:\-\s]*", re.MULTILINE),
    # "8.1 Termination", "12.3.2 Confidentiality" — sub-numbered clause with title
    re.compile(r"^\s*(\d+(?:\.\d+){1,3})\s+[A-Z][a-zA-Z ]{2,60}[\.\:\-]?\s*$", re.MULTILINE),
    # "1. Definitions", "2 Protection of Confidential Information", "11. Governing Law."
    # Plain-numbered sections (no "Section" keyword) — dominant style in NDAs.
    # Dot after number is optional ("2 Protection..." is valid in many templates).
    # Anchored on the colon/period AFTER the title rather than end-of-line,
    # so it matches even when body text starts on the same line as the heading
    # e.g. "3. Onus. Auditor shall have the burden..." still matches "3".
    # Title chars exclude . and : so the match stops at the first punctuation.
    re.compile(
        r"^\s*(\d{1,2})\.?\s+([A-Z][a-zA-Z ,\-]{1,60})[\.\:\-]",
        re.MULTILINE,
    ),
]

# Pattern for detecting Exhibit/Schedule/Appendix boundaries — these are
# usually large standalone blocks (price tables, SOWs) that should NOT be
# merged with the main body even if short.
_EXHIBIT_PATTERN = re.compile(
    r"^\s*(Exhibit\s+[A-Z\d]+|Schedule\s+[A-Z\d]+|Appendix\s+[A-Z\d]+)\b",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class LegalChunk:
    """A single chunk with clause-level metadata for citation."""

    text: str
    section_id: str | None          # e.g. "Section 4.2", "Article III", None if unidentified
    chunk_index: int                # position in the document
    char_start: int
    char_end: int
    is_split_clause: bool = False   # True if this is a fragment of a clause too long for one chunk
    metadata: dict = field(default_factory=dict)


class LegalChunker:
    """
    Clause-aware chunker for contract text.

    Parameters
    ----------
    chunk_size      : target max chunk size in characters (approximates tokens
                       at ~4 chars/token; configurable, default suits 512-token target)
    chunk_overlap   : overlap in characters when a clause must be split
    min_chunk_size  : chunks below this get merged forward rather than
                       emitted standalone (avoids orphan headings)
    """

    def __init__(
        self,
        chunk_size: int = 2000,      # ~512 tokens at 4 chars/token average
        chunk_overlap: int = 250,    # ~64 tokens
        min_chunk_size: int = 200,   # ~50 tokens
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str, source_path: str = "") -> list[LegalChunk]:
        """Split contract text into clause-aware chunks."""
        if not text or not text.strip():
            return []

        boundaries = self._find_boundaries(text)
        raw_segments = self._split_at_boundaries(text, boundaries)
        merged = self._merge_short_segments(raw_segments)
        chunks = self._finalize_chunks(merged, source_path)

        logger.info(
            "Chunked %s -> %d chunks (%d clause boundaries detected)",
            source_path or "<text>", len(chunks), len(boundaries),
        )
        return chunks

    # ── Boundary detection ──────────────────────────────────────────────────

    def _find_boundaries(self, text: str) -> list[tuple[int, str]]:
        """
        Find all (char_offset, section_id) pairs where a new clause starts.
        Deduplicates overlapping matches from different patterns, keeping
        the first (most specific) match at each position.
        """
        found: dict[int, str] = {}

        for pattern in _SECTION_PATTERNS:
            for match in pattern.finditer(text):
                pos = match.start()
                if pos not in found:
                    # group(1) is always the section identifier across all patterns.
                    # The plain-numbered pattern has a second group (title text)
                    # which we don't need for the section_id.
                    section_id = match.group(1).strip()
                    found[pos] = section_id

        for match in _EXHIBIT_PATTERN.finditer(text):
            pos = match.start()
            if pos not in found:
                found[pos] = match.group(1).strip()

        return sorted(found.items())

    # ── Segmentation ──────────────────────────────────────────────────────────

    def _split_at_boundaries(
        self, text: str, boundaries: list[tuple[int, str]]
    ) -> list[tuple[str, str | None, int, int]]:
        """Returns list of (segment_text, section_id, char_start, char_end)."""
        if not boundaries:
            # No clause structure detected at all — fall back to a single
            # segment; _finalize_chunks will size-split it below.
            return [(text, None, 0, len(text))]

        segments: list[tuple[str, str | None, int, int]] = []

        # Preamble before the first detected section (e.g. recitals, "WHEREAS" clauses)
        first_pos = boundaries[0][0]
        if first_pos > 0:
            preamble = text[:first_pos].strip()
            if preamble:
                segments.append((preamble, None, 0, first_pos))

        for i, (pos, section_id) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            segment_text = text[pos:end].strip()
            if segment_text:
                segments.append((segment_text, section_id, pos, end))

        return segments

    def _merge_short_segments(
        self, segments: list[tuple[str, str | None, int, int]]
    ) -> list[tuple[str, str | None, int, int]]:
        """Merge segments below min_chunk_size into the NEXT segment, so a
        bare heading ('8. Termination' with no body before the next section)
        doesn't become an orphan chunk with no useful retrieval content."""
        if not segments:
            return []

        merged: list[tuple[str, str | None, int, int]] = []
        carry_text = ""
        carry_section = None
        carry_start = None

        for text, section_id, start, end in segments:
            if carry_text:
                text = carry_text + "\n" + text
                start = carry_start
                section_id = carry_section or section_id
                carry_text = ""

            if len(text) < self.min_chunk_size:
                carry_text = text
                carry_section = section_id
                carry_start = start
                continue

            merged.append((text, section_id, start, end))

        if carry_text:
            # Trailing short segment with nothing after it — attach to the
            # previous chunk rather than dropping it.
            if merged:
                prev_text, prev_section, prev_start, _ = merged[-1]
                merged[-1] = (prev_text + "\n" + carry_text, prev_section, prev_start, end)
            else:
                merged.append((carry_text, carry_section, carry_start, end))

        return merged

    def _finalize_chunks(
        self, segments: list[tuple[str, str | None, int, int]], source_path: str
    ) -> list[LegalChunk]:
        """Size-split any segment that exceeds chunk_size, preserving section_id
        on every resulting fragment so citations remain accurate."""
        chunks: list[LegalChunk] = []
        idx = 0

        for text, section_id, start, end in segments:
            if len(text) <= self.chunk_size:
                chunks.append(LegalChunk(
                    text=text, section_id=section_id, chunk_index=idx,
                    char_start=start, char_end=end,
                    metadata={"source_path": source_path},
                ))
                idx += 1
                continue

            # Clause too long for one chunk — split with overlap, but every
            # fragment keeps the SAME section_id so it's still citable.
            pos = 0
            first = True
            while pos < len(text):
                fragment = text[pos : pos + self.chunk_size]
                chunks.append(LegalChunk(
                    text=fragment, section_id=section_id, chunk_index=idx,
                    char_start=start + pos, char_end=start + pos + len(fragment),
                    is_split_clause=not first,
                    metadata={"source_path": source_path},
                ))
                idx += 1
                first = False
                pos += self.chunk_size - self.chunk_overlap

        return chunks


def chunk_document(
    text: str,
    source_path: str = "",
    chunk_size: int = 2000,
    chunk_overlap: int = 250,
    min_chunk_size: int = 200,
) -> list[LegalChunk]:
    """Convenience function — chunk_document(text) without instantiating LegalChunker."""
    chunker = LegalChunker(chunk_size, chunk_overlap, min_chunk_size)
    return chunker.chunk(text, source_path)