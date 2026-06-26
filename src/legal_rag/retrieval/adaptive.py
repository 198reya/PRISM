"""
retrieval/adaptive.py
----------------------
The integration point between the classifier (Phase 3) and the retrieval
store (Phase 5) — this is the piece that makes the system "adaptive."

It takes a RouteDecision from ConfidenceRouter and dispatches to whichever
retrieval strategy the classifier selected:

    sparse       →  BM25 keyword search  (exact clause / term lookup)
    dense        →  FAISS semantic search (conceptual / interpretive queries)
    hybrid       →  RRF fusion            (comparative, multi-clause, fallback)
    no_retrieval →  empty list            (handled upstream — shouldn't reach here)

Design note: every retrieval call is wrapped in a try/except that falls
back to hybrid. This means a retrieval failure (e.g. corrupted BM25 index)
never surfaces as a hard crash — the system degrades gracefully to the
safest strategy instead.
"""

from __future__ import annotations

from legal_rag.classifier.router import RouteDecision, RetrievalStrategy
from legal_rag.retrieval.store import LegalVectorStore
from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


class AdaptiveRetriever:
    """
    Dispatches retrieval calls to sparse / dense / hybrid based on the
    RouteDecision produced by ConfidenceRouter.

    Parameters
    ----------
    store   : A built (or loaded) LegalVectorStore.
    top_k   : Number of chunks to retrieve per call.
    """

    def __init__(self, store: LegalVectorStore, top_k: int = 5) -> None:
        self._store = store
        self._top_k = top_k

    def retrieve(self, query: str, decision: RouteDecision) -> list[dict]:
        """
        Retrieve chunks using the strategy from the RouteDecision.

        Returns a list of chunk dicts, each enriched with:
          - retrieval_method  : "sparse" | "dense" | "hybrid"
          - section_id        : clause ID from the legal chunker (may be None)
          - source_file       : originating PDF filename
          - is_split_clause   : True if this chunk is a fragment of a long clause
        """
        strategy = decision.strategy

        if strategy == RetrievalStrategy.NO_RETRIEVAL:
            logger.info("[retriever] no_retrieval — skipping store lookup for %r", query[:60])
            return []

        logger.info(
            "[retriever] strategy=%s conf=%.2f fallback=%s | query=%r",
            strategy.value, decision.confidence, decision.fallback, query[:60],
        )

        try:
            if strategy == RetrievalStrategy.SPARSE:
                chunks = self._store.search_sparse(query, self._top_k)
            elif strategy == RetrievalStrategy.DENSE:
                chunks = self._store.search_dense(query, self._top_k)
            else:
                chunks = self._store.search_hybrid(query, self._top_k)

        except Exception as exc:
            logger.warning(
                "[retriever] %s retrieval failed (%s) — falling back to hybrid",
                strategy.value, exc,
            )
            try:
                chunks = self._store.search_hybrid(query, self._top_k)
                for c in chunks:
                    c["retrieval_method"] = "hybrid_fallback"
            except Exception as exc2:
                logger.error("[retriever] hybrid fallback also failed: %s", exc2)
                return []

        logger.info("[retriever] retrieved %d chunks", len(chunks))
        return chunks

    def retrieve_batch(
        self, queries: list[str], decisions: list[RouteDecision]
    ) -> list[list[dict]]:
        """Retrieve for multiple queries — used in evaluation."""
        return [
            self.retrieve(q, d)
            for q, d in zip(queries, decisions, strict=False)
        ]