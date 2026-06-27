"""
tests/test_adaptive_retriever.py
-----------------------------------
Unit tests for AdaptiveRetriever.

Uses a mock LegalVectorStore — no real FAISS/BM25 index needed.
Tests that the correct store method is called for each RouteDecision
strategy, that no_retrieval returns an empty list, and that retrieval
errors degrade gracefully to hybrid fallback.
"""
from __future__ import annotations
from unittest.mock import MagicMock, patch
import pytest
from legal_rag.classifier.router import RouteDecision, RetrievalStrategy
from legal_rag.retrieval.adaptive import AdaptiveRetriever


def _mock_store(chunks=None):
    """Build a mock LegalVectorStore that returns specified chunks from all search methods."""
    if chunks is None:
        chunks = [
            {"text": "indemnification clause text", "section_id": "2",
             "source_file": "NDA.pdf", "retrieval_method": "sparse"},
            {"text": "governing law clause text", "section_id": "11",
             "source_file": "NDA.pdf", "retrieval_method": "sparse"},
        ]
    store = MagicMock()
    store.search_sparse.return_value = chunks
    store.search_dense.return_value = chunks
    store.search_hybrid.return_value = chunks
    store.is_empty = False
    store.chunk_count = len(chunks)
    return store


def _decision(strategy: str, confidence=0.90, fallback=False):
    return RouteDecision(
        strategy=RetrievalStrategy(strategy),
        confidence=confidence,
        fallback=fallback,
    )


# ── Strategy dispatch ─────────────────────────────────────────────────────────

def test_sparse_decision_calls_search_sparse():
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    retriever.retrieve("find the indemnification clause", _decision("sparse"))
    store.search_sparse.assert_called_once_with("find the indemnification clause", 5)
    store.search_dense.assert_not_called()
    store.search_hybrid.assert_not_called()


def test_dense_decision_calls_search_dense():
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    retriever.retrieve("what protection does the agreement provide", _decision("dense"))
    store.search_dense.assert_called_once_with("what protection does the agreement provide", 5)
    store.search_sparse.assert_not_called()
    store.search_hybrid.assert_not_called()


def test_hybrid_decision_calls_search_hybrid():
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    retriever.retrieve("compare liability clauses", _decision("hybrid"))
    store.search_hybrid.assert_called_once_with("compare liability clauses", 5)
    store.search_sparse.assert_not_called()
    store.search_dense.assert_not_called()


def test_fallback_decision_still_calls_search_hybrid():
    """A fallback RouteDecision (strategy=hybrid, fallback=True) should
    still dispatch to search_hybrid — strategy is what matters for dispatch."""
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    retriever.retrieve("some query", _decision("hybrid", confidence=0.35, fallback=True))
    store.search_hybrid.assert_called_once()


def test_no_retrieval_returns_empty_list():
    """no_retrieval strategy must return [] without touching the store."""
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    result = retriever.retrieve("hi", _decision("no_retrieval"))
    assert result == []
    store.search_sparse.assert_not_called()
    store.search_dense.assert_not_called()
    store.search_hybrid.assert_not_called()


# ── Results passthrough ───────────────────────────────────────────────────────

def test_returned_chunks_include_retrieval_method():
    """Each returned chunk must have a retrieval_method field set by the store."""
    chunks = [{"text": "clause text", "section_id": "2",
               "source_file": "NDA.pdf", "retrieval_method": "sparse"}]
    store = _mock_store(chunks)
    retriever = AdaptiveRetriever(store, top_k=5)
    result = retriever.retrieve("find the indemnification clause", _decision("sparse"))
    assert len(result) == 1
    assert result[0]["retrieval_method"] == "sparse"
    assert result[0]["section_id"] == "2"


def test_section_metadata_passes_through():
    """section_id and source_file from Phase 4 ingestion must flow
    through retrieval unchanged so the pipeline can cite them."""
    chunks = [
        {"text": "...", "section_id": "11", "source_file": "NDA.pdf",
         "retrieval_method": "sparse", "is_split_clause": False},
    ]
    store = _mock_store(chunks)
    retriever = AdaptiveRetriever(store, top_k=5)
    result = retriever.retrieve("find governing law", _decision("sparse"))
    assert result[0]["section_id"] == "11"
    assert result[0]["source_file"] == "NDA.pdf"


# ── Error handling ────────────────────────────────────────────────────────────

def test_sparse_error_falls_back_to_hybrid():
    """If search_sparse() raises, the retriever must fall back to
    search_hybrid() rather than propagating the exception."""
    store = _mock_store()
    store.search_sparse.side_effect = RuntimeError("BM25 index corrupted")
    retriever = AdaptiveRetriever(store, top_k=5)

    result = retriever.retrieve("find the indemnification clause", _decision("sparse"))
    # Should not raise — should fall back to hybrid
    store.search_hybrid.assert_called_once()
    assert isinstance(result, list)


def test_dense_error_falls_back_to_hybrid():
    store = _mock_store()
    store.search_dense.side_effect = RuntimeError("FAISS index error")
    retriever = AdaptiveRetriever(store, top_k=5)
    result = retriever.retrieve("what protection is provided", _decision("dense"))
    store.search_hybrid.assert_called_once()
    assert isinstance(result, list)


def test_total_failure_returns_empty_list():
    """If both the primary strategy AND the hybrid fallback fail,
    retrieve() must return [] rather than raising."""
    store = _mock_store()
    store.search_sparse.side_effect = RuntimeError("primary failed")
    store.search_hybrid.side_effect = RuntimeError("fallback also failed")
    retriever = AdaptiveRetriever(store, top_k=5)
    result = retriever.retrieve("find the indemnification clause", _decision("sparse"))
    assert result == []


# ── top_k parameter ───────────────────────────────────────────────────────────

def test_top_k_passed_to_store():
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=3)
    retriever.retrieve("find the indemnification clause", _decision("sparse"))
    store.search_sparse.assert_called_once_with("find the indemnification clause", 3)


def test_batch_retrieve_returns_list_of_lists():
    store = _mock_store()
    retriever = AdaptiveRetriever(store, top_k=5)
    queries = ["find clause A", "find clause B"]
    decisions = [_decision("sparse"), _decision("dense")]
    results = retriever.retrieve_batch(queries, decisions)
    assert len(results) == 2
    assert isinstance(results[0], list)
    assert isinstance(results[1], list)