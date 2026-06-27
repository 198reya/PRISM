"""
tests/test_router.py
----------------------
Unit tests for ConfidenceRouter. All tests use a mock predictor —
no real DeBERTa checkpoint needed.
"""
from __future__ import annotations
from unittest.mock import MagicMock
import pytest
from legal_rag.classifier.router import ConfidenceRouter, RetrievalStrategy, RouteDecision


def _make_predictor(label="sparse", confidence=0.90):
    pred = MagicMock()
    pred.label = label
    pred.confidence = confidence
    pred.scores = {label: confidence}
    pred.latency_ms = 5.0
    predictor = MagicMock()
    predictor.predict.return_value = pred
    batch = MagicMock()
    batch.predictions = [pred]
    predictor.predict_batch.return_value = batch
    return predictor


def _router(label="sparse", confidence=0.90, threshold=0.70):
    return ConfidenceRouter(_make_predictor(label, confidence), threshold)


# ── No-retrieval heuristic ────────────────────────────────────────────────────

@pytest.mark.parametrize("query", [
    "hi", "hello there", "hey can you help", "good morning",
    "what is a contract", "what is a warranty", "what's an NDA",
    "define indemnification", "definition of liability", "can you help me",
])
def test_heuristic_no_retrieval_patterns(query):
    router = _router()
    decision = router.route(query)
    assert decision.strategy == RetrievalStrategy.NO_RETRIEVAL
    assert decision.confidence == 1.0
    assert decision.fallback is False
    router._predictor.predict.assert_not_called()


@pytest.mark.parametrize("query", [
    "find the indemnification clause",
    "what happens after the agreement ends",
    "compare liability caps across the two agreements",
    "does the contract require return of confidential information",
])
def test_non_no_retrieval_queries_reach_classifier(query):
    router = _router(label="sparse", confidence=0.90)
    router.route(query)
    router._predictor.predict.assert_called_once()


# ── Confidence threshold ──────────────────────────────────────────────────────

def test_high_confidence_keeps_classifier_label():
    router = _router(label="sparse", confidence=0.85, threshold=0.70)
    decision = router.route("find the indemnification clause")
    assert decision.strategy == RetrievalStrategy.SPARSE
    assert decision.confidence == 0.85
    assert decision.fallback is False


def test_low_confidence_overrides_to_hybrid():
    router = _router(label="sparse", confidence=0.45, threshold=0.70)
    decision = router.route("find the indemnification clause")
    assert decision.strategy == RetrievalStrategy.HYBRID
    assert decision.fallback is True
    assert decision.reason is not None
    assert "0.45" in decision.reason


def test_confidence_at_threshold_does_not_fallback():
    """Boundary: confidence == threshold should NOT trigger fallback (strictly less-than check)."""
    router = _router(label="dense", confidence=0.70, threshold=0.70)
    decision = router.route("what protection does the agreement provide")
    assert decision.strategy == RetrievalStrategy.DENSE
    assert decision.fallback is False


def test_dense_label_high_confidence():
    router = _router(label="dense", confidence=0.82)
    decision = router.route("what protection does the agreement provide")
    assert decision.strategy == RetrievalStrategy.DENSE
    assert decision.fallback is False


def test_hybrid_label_high_confidence():
    router = _router(label="hybrid", confidence=0.75)
    decision = router.route("compare termination rights across both agreements")
    assert decision.strategy == RetrievalStrategy.HYBRID
    assert decision.fallback is False


# ── RouteDecision fields ──────────────────────────────────────────────────────

def test_route_decision_is_immutable():
    decision = RouteDecision(strategy=RetrievalStrategy.SPARSE, confidence=0.90)
    with pytest.raises((AttributeError, TypeError)):
        decision.strategy = RetrievalStrategy.DENSE  # type: ignore[misc]


def test_raw_scores_populated_when_classifier_called():
    router = _router(label="sparse", confidence=0.88)
    decision = router.route("find the governing law clause")
    assert "sparse" in decision.raw_scores


def test_heuristic_decision_has_empty_raw_scores():
    router = _router()
    decision = router.route("hi")
    assert decision.raw_scores == {}


# ── Batch routing ─────────────────────────────────────────────────────────────

def test_batch_routing_order_preserved():
    """Results must be in the same order as input queries."""
    pred = MagicMock()
    pred.label = "sparse"
    pred.confidence = 0.90
    pred.scores = {"sparse": 0.90}
    predictor = MagicMock()
    batch = MagicMock()
    batch.predictions = [pred, pred]
    predictor.predict_batch.return_value = batch
    router = ConfidenceRouter(predictor, confidence_threshold=0.70)

    queries = [
        "hi",                              # heuristic → no_retrieval
        "find the indemnification clause", # classifier → sparse
        "what is a warranty",             # heuristic → no_retrieval
        "compare liability caps",          # classifier → sparse
    ]
    decisions = router.route_batch(queries)

    assert len(decisions) == 4
    assert decisions[0].strategy == RetrievalStrategy.NO_RETRIEVAL
    assert decisions[1].strategy == RetrievalStrategy.SPARSE
    assert decisions[2].strategy == RetrievalStrategy.NO_RETRIEVAL
    assert decisions[3].strategy == RetrievalStrategy.SPARSE


def test_batch_all_heuristic_never_calls_classifier():
    predictor = MagicMock()
    router = ConfidenceRouter(predictor, confidence_threshold=0.70)
    decisions = router.route_batch(["hi", "hello", "what is a contract"])
    assert all(d.strategy == RetrievalStrategy.NO_RETRIEVAL for d in decisions)
    predictor.predict_batch.assert_not_called()


def test_batch_low_confidence_applies_fallback():
    pred = MagicMock()
    pred.label = "sparse"
    pred.confidence = 0.35
    pred.scores = {"sparse": 0.35}
    predictor = MagicMock()
    batch = MagicMock()
    batch.predictions = [pred]
    predictor.predict_batch.return_value = batch
    router = ConfidenceRouter(predictor, confidence_threshold=0.70)

    decisions = router.route_batch(["find the indemnification clause"])
    assert decisions[0].strategy == RetrievalStrategy.HYBRID
    assert decisions[0].fallback is True