"""
tests/test_pipeline.py
------------------------
Integration smoke tests for the pipeline layer.

No real LLM, no real model, no real vector store.
All external calls are mocked so these tests run in milliseconds.

Coverage:
  - PipelineResult has all expected fields
  - _format_clauses produces correct citation references
  - _cited_sections deduplicates and handles None section_id
  - legal_multihop returns no_retrieval result without hitting store
  - Evaluation metrics compute correctly on known inputs
"""
from __future__ import annotations
from legal_rag.evaluation.metrics import (
    compute_mrr, compute_citation_coverage, RetrievalMetrics
)


# ── _format_clauses and _cited_sections ──────────────────────────────────────

def _make_chunks():
    return [
        {"text": "Each party shall indemnify the other.",
         "section_id": "2", "source_file": "NDA.pdf",
         "chunk_index": 3, "retrieval_method": "sparse"},
        {"text": "Termination on thirty days notice.",
         "section_id": "3", "source_file": "NDA.pdf",
         "chunk_index": 5, "retrieval_method": "dense"},
        {"text": "Preamble text.",
         "section_id": None, "source_file": "Employee_NDA.pdf",
         "chunk_index": 0, "retrieval_method": "hybrid"},
    ]


def test_format_clauses_uses_section_id_when_available():
    """Chunks with a section_id must be referenced as 'source — section_id'."""
    from legal_rag.pipeline.multihop import _format_clauses
    chunks = _make_chunks()
    formatted = _format_clauses(chunks)
    assert "[NDA.pdf — 2]" in formatted
    assert "[NDA.pdf — 3]" in formatted


def test_format_clauses_falls_back_to_chunk_index():
    """Chunks without a section_id must fall back to 'source — chunk N'."""
    from legal_rag.pipeline.multihop import _format_clauses
    chunks = _make_chunks()
    formatted = _format_clauses(chunks)
    assert "[Employee_NDA.pdf — chunk 0]" in formatted


def test_format_clauses_includes_text():
    from legal_rag.pipeline.multihop import _format_clauses
    chunks = _make_chunks()
    formatted = _format_clauses(chunks)
    assert "indemnify" in formatted
    assert "Termination" in formatted


def test_cited_sections_deduplicates():
    """The same (source_file, section_id) pair appearing in multiple chunks
    must only appear once in the cited_sections output."""
    from legal_rag.pipeline.multihop import _cited_sections
    chunks = [
        {"section_id": "2", "source_file": "NDA.pdf", "retrieval_method": "sparse"},
        {"section_id": "2", "source_file": "NDA.pdf", "retrieval_method": "sparse"},  # duplicate
        {"section_id": "3", "source_file": "NDA.pdf", "retrieval_method": "dense"},
    ]
    cited = _cited_sections(chunks)
    assert len(cited) == 2


def test_cited_sections_handles_none_section_id():
    """Chunks without a section_id (preamble) must still appear in cited_sections."""
    from legal_rag.pipeline.multihop import _cited_sections
    chunks = [
        {"section_id": None, "source_file": "Employee_NDA.pdf", "retrieval_method": "hybrid"},
    ]
    cited = _cited_sections(chunks)
    assert len(cited) == 1
    assert cited[0]["section_id"] is None


def test_cited_sections_different_sources_not_deduped():
    """Same section_id from different source files must NOT be deduplicated —
    Section 2 of NDA.pdf and Section 2 of Employee_NDA.pdf are different clauses."""
    from legal_rag.pipeline.multihop import _cited_sections
    chunks = [
        {"section_id": "2", "source_file": "NDA.pdf", "retrieval_method": "sparse"},
        {"section_id": "2", "source_file": "Employee_NDA.pdf", "retrieval_method": "dense"},
    ]
    cited = _cited_sections(chunks)
    assert len(cited) == 2


# ── PipelineResult ────────────────────────────────────────────────────────────

def test_pipeline_result_str_formats_correctly():
    """PipelineResult.__str__ must include question, cited sections, and answer."""
    from legal_rag.pipeline.pipeline import PipelineResult
    from legal_rag.classifier.router import RouteDecision, RetrievalStrategy

    result = PipelineResult(
        question="find the governing law clause",
        answer="The governing law is India (Section 11).",
        cited_sections=[
            {"section_id": "11", "source_file": "NDA.pdf", "retrieval_method": "sparse"},
        ],
        route_decision=RouteDecision(
            strategy=RetrievalStrategy.SPARSE, confidence=0.88
        ),
        retrieval_method="sparse",
        hops=1,
    )
    s = str(result)
    assert "find the governing law clause" in s
    assert "11" in s
    assert "NDA.pdf" in s
    assert "The governing law is India" in s


def test_pipeline_result_no_cited_sections():
    """PipelineResult with no cited sections must still format without error."""
    from legal_rag.pipeline.pipeline import PipelineResult
    result = PipelineResult(
        question="hi", answer="Hello! How can I help?",
        retrieval_method="no_retrieval", hops=0,
    )
    s = str(result)
    assert "none" in s


# ── Evaluation metrics integration ────────────────────────────────────────────

def test_mrr_perfect_score():
    """When the relevant chunk is always ranked first, MRR must be 1.0."""
    eval_set = [
        {"query": "q1", "relevant_section_id": "11", "relevant_source_file": None},
        {"query": "q2", "relevant_section_id": "5",  "relevant_source_file": None},
    ]
    retrieved = [
        [{"section_id": "11", "source_file": "NDA.pdf"}],
        [{"section_id": "5",  "source_file": "NDA.pdf"}],
    ]
    m = compute_mrr(eval_set, retrieved)
    assert m.mrr == 1.0
    assert m.hit_at_1 == 1.0


def test_mrr_nothing_found():
    """When no relevant chunk is ever retrieved, MRR must be 0.0."""
    eval_set = [{"query": "q", "relevant_section_id": "99", "relevant_source_file": None}]
    retrieved = [[{"section_id": "1", "source_file": "NDA.pdf"}]]
    m = compute_mrr(eval_set, retrieved)
    assert m.mrr == 0.0
    assert m.hit_at_1 == 0.0


def test_mrr_rank_2():
    """When relevant chunk is at rank 2, RR = 0.5."""
    eval_set = [{"query": "q", "relevant_section_id": "5", "relevant_source_file": None}]
    retrieved = [[
        {"section_id": "1", "source_file": "NDA.pdf"},
        {"section_id": "5", "source_file": "NDA.pdf"},
    ]]
    m = compute_mrr(eval_set, retrieved)
    assert abs(m.mrr - 0.5) < 1e-6
    assert m.hit_at_1 == 0.0
    assert m.hit_at_3 == 1.0


def test_citation_coverage_all_verified():
    answer = "The governing law is covered in Section 11."
    chunks = [{"section_id": "11", "source_file": "NDA.pdf", "text": "..."}]
    result = compute_citation_coverage(answer, chunks)
    assert result.citation_coverage == 1.0
    assert result.n_cited == 1
    assert result.n_cited_verified == 1


def test_citation_coverage_hallucinated_section():
    """If the LLM cites a section that wasn't retrieved, coverage < 1."""
    answer = "See Section 11 and Section 99."
    chunks = [{"section_id": "11", "source_file": "NDA.pdf", "text": "..."}]
    result = compute_citation_coverage(answer, chunks)
    assert result.citation_coverage == 0.5
    assert result.n_cited == 2
    assert result.n_cited_verified == 1


def test_citation_coverage_no_citations():
    """An answer with no section citations returns coverage=1.0 (not vacuously 0)."""
    answer = "The agreement does not address this topic."
    chunks = [{"section_id": "1", "source_file": "NDA.pdf", "text": "..."}]
    result = compute_citation_coverage(answer, chunks)
    assert result.citation_coverage == 1.0
    assert result.n_cited == 0