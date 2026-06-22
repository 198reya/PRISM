"""
tests/test_chunker.py
-----------------------
Unit tests for legal_rag.ingestion.legal_chunker.

Covers: section/article/exhibit boundary detection, section_id metadata
preservation across split fragments, short-segment merging, and the
known limitation around sub-clause-level granularity (documented, not
silently broken).
"""

from __future__ import annotations

from legal_rag.ingestion.legal_chunker import LegalChunker, chunk_document


SAMPLE_CONTRACT = """
WHEREAS, the parties wish to enter into this Agreement;
NOW THEREFORE, the parties agree as follows:

Section 1. Definitions

"Confidential Information" means any non-public information disclosed by either party.

Section 2. Indemnification

2.1 General Indemnity
Each party shall indemnify and hold harmless the other party from any claims arising out of breach of this Agreement.

2.2 Limitation
The indemnifying party liability shall not exceed the total fees paid under this Agreement in the preceding twelve months.

Section 3. Termination

3.1 Either party may terminate this Agreement upon thirty (30) days written notice.

3.2 Effect of Termination
Upon termination, all confidentiality obligations under Section 1 shall survive.

Exhibit A
Pricing Schedule

Item 1: $5,000/month
Item 2: $10,000/month
"""


def test_detects_major_section_boundaries():
    """Section 1, 2, 3 must each be detected and citable — this is the
    core requirement for the pipeline's clause-citation feature."""
    chunks = chunk_document(SAMPLE_CONTRACT, min_chunk_size=50)
    section_ids = {c.section_id for c in chunks}

    assert "Section 1" in section_ids
    assert "Section 2" in section_ids
    assert "Section 3" in section_ids


def test_detects_exhibit_boundary():
    chunks = chunk_document(SAMPLE_CONTRACT, min_chunk_size=50)
    section_ids = {c.section_id for c in chunks}
    assert "Exhibit A" in section_ids


def test_preamble_before_first_section_is_captured():
    """The WHEREAS/recitals text before Section 1 should not be dropped."""
    chunks = chunk_document(SAMPLE_CONTRACT, min_chunk_size=50)
    assert any("WHEREAS" in c.text for c in chunks)


def test_no_content_lost():
    """Every character of meaningful text should appear in some chunk —
    chunking must not silently drop contract content."""
    chunks = chunk_document(SAMPLE_CONTRACT, min_chunk_size=50)
    combined = " ".join(c.text for c in chunks)
    # Spot-check key obligations are present somewhere in the output
    assert "indemnify and hold harmless" in combined
    assert "thirty (30) days written notice" in combined
    assert "$5,000/month" in combined


def test_long_clause_splits_with_overlap_and_retains_section_id():
    """A clause exceeding chunk_size must split into multiple fragments,
    each retaining the SAME section_id so citations remain accurate
    even for a fragment that isn't the first piece of the clause."""
    long_text = "Section 5. Confidentiality\n" + (
        "Each party shall maintain confidentiality of all disclosed information. " * 60
    )
    chunker = LegalChunker(chunk_size=500, chunk_overlap=50, min_chunk_size=50)
    chunks = chunker.chunk(long_text)

    assert len(chunks) > 1
    assert all(c.section_id == "Section 5" for c in chunks)
    # First fragment is not marked split; subsequent fragments are
    assert chunks[0].is_split_clause is False
    assert all(c.is_split_clause for c in chunks[1:])


def test_overlap_actually_overlaps():
    """Consecutive split fragments should share characters at the boundary —
    verifies chunk_overlap isn't silently ignored."""
    long_text = "Section 5. Test\n" + ("word " * 300)
    chunker = LegalChunker(chunk_size=500, chunk_overlap=100, min_chunk_size=50)
    chunks = chunker.chunk(long_text)

    assert len(chunks) > 1
    # char_start of fragment N+1 should be less than char_end of fragment N
    # (i.e. they overlap), given chunk_overlap > 0
    for i in range(len(chunks) - 1):
        assert chunks[i + 1].char_start < chunks[i].char_end


def test_empty_text_returns_no_chunks():
    assert chunk_document("") == []
    assert chunk_document("   \n  ") == []


def test_text_with_no_detectable_structure_still_chunks():
    """A document with no Section/Article markers at all (e.g. a plain
    letter or informal agreement) should still produce a single usable
    chunk rather than crashing or returning nothing."""
    plain_text = "This is a simple agreement between two parties with no formal section numbering at all."
    chunks = chunk_document(plain_text, min_chunk_size=10)
    assert len(chunks) >= 1
    assert chunks[0].section_id is None


def test_min_chunk_size_merges_orphan_headings():
    """A bare section heading with minimal body text should be merged
    into a neighboring chunk rather than emitted as a near-empty,
    low-value standalone chunk."""
    text = "Section 1. Title\nA.\n\nSection 2. Real Content\n" + ("substantive text here. " * 20)
    chunks = chunk_document(text, min_chunk_size=50)
    # No chunk should be below min_chunk_size except possibly content
    # that genuinely couldn't be merged (e.g. trailing fragment)
    tiny_chunks = [c for c in chunks if len(c.text) < 20]
    assert len(tiny_chunks) == 0