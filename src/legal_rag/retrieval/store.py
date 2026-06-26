"""
retrieval/store.py
-------------------
BM25 + FAISS + RRF vector store for legal contract chunks.

Adapted from rag-template/src/vector_store.py

Key changes from the original
-------------------------------
  1.  Three distinct search methods (search_sparse / search_dense /
      search_hybrid) instead of a single combined search(). The adaptive
      retriever (adaptive.py) dispatches to whichever method the classifier
      chose — the original always used the hybrid path regardless of query
      type, which is exactly the behaviour this project is designed to
      improve on.

  2.  Chunks carry legal metadata (section_id, source_file, is_split_clause)
      from the Phase 4 ingestion pipeline. All search methods preserve and
      pass through this metadata so the pipeline can cite "Section 8.2" in
      answers rather than just a page number.

  3.  build_from_jsonl() loads the pre-built chunks.jsonl produced by
      scripts/ingest_contracts.py, embeds them, and indexes them in one call.
      The original required manual add() calls per batch.

  4.  save() / load() for the FAISS index so we don't re-embed on every run.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


class LegalVectorStore:
    """
    Dual-index store: FAISS for dense retrieval, BM25 for sparse retrieval,
    RRF fusion for hybrid. Each can be queried independently via the
    search_dense / search_sparse / search_hybrid methods.

    Parameters
    ----------
    embedding_model : sentence-transformers model name for dense embeddings.
    rrf_k           : RRF constant. Higher values de-emphasise rank gaps.
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ) -> None:
        self._model_name = embedding_model
        self._rrf_k = rrf_k
        self._embedder: SentenceTransformer | None = None

        self._index: faiss.Index | None = None           # dense FAISS index
        self._embeddings: np.ndarray | None = None       # stored for distance calcs
        self._bm25: BM25Okapi | None = None              # sparse index
        self._chunks: list[dict] = []                    # raw chunk dicts

    # ── Public: build / persist / load ───────────────────────────────────────

    def build_from_jsonl(self, jsonl_path: str | Path, batch_size: int = 64) -> None:
        """
        Load chunks.jsonl produced by scripts/ingest_contracts.py, embed
        their text, and build both the FAISS and BM25 indices.
        """
        jsonl_path = Path(jsonl_path)
        if not jsonl_path.exists():
            raise FileNotFoundError(
                f"{jsonl_path} not found. Run "
                "`python scripts/ingest_contracts.py` first (Phase 4)."
            )

        with open(jsonl_path, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]

        if not chunks:
            raise ValueError(f"{jsonl_path} is empty — nothing to index.")

        logger.info("Building index from %d chunks in %s", len(chunks), jsonl_path)

        embedder = self._get_embedder()
        texts = [c["text"] for c in chunks]

        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vecs = embedder.encode(batch, show_progress_bar=False, convert_to_numpy=True)
            all_embeddings.append(vecs.astype("float32"))
            logger.info("Embedded %d / %d chunks", min(start + batch_size, len(texts)), len(texts))

        embeddings = np.vstack(all_embeddings)

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(embeddings)
        self._embeddings = embeddings
        self._chunks = chunks

        tokenized = [t.lower().split() for t in texts]
        self._bm25 = BM25Okapi(tokenized)

        logger.info(
            "Index built: %d chunks | dim=%d | BM25 vocab=%d",
            len(chunks), dim, len(self._bm25.idf),
        )

    def save(self, index_dir: str | Path) -> None:
        """Persist FAISS index + BM25 + chunks to disk."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(index_dir / "faiss.index"))
        np.save(index_dir / "embeddings.npy", self._embeddings)
        with open(index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)
        with open(index_dir / "bm25.pkl", "wb") as f:
            pickle.dump(self._bm25, f)
        logger.info("Index saved → %s", index_dir)

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
    ) -> "LegalVectorStore":
        """Load a previously saved index from disk."""
        index_dir = Path(index_dir)
        store = cls(embedding_model=embedding_model, rrf_k=rrf_k)

        store._index = faiss.read_index(str(index_dir / "faiss.index"))
        store._embeddings = np.load(index_dir / "embeddings.npy")
        with open(index_dir / "chunks.pkl", "rb") as f:
            store._chunks = pickle.load(f)
        with open(index_dir / "bm25.pkl", "rb") as f:
            store._bm25 = pickle.load(f)

        logger.info("Index loaded from %s — %d chunks", index_dir, len(store._chunks))
        return store

    # ── Public: retrieval ─────────────────────────────────────────────────────

    def search_sparse(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        BM25 keyword retrieval — best for exact clause/term lookups.
        ("find the indemnification clause", "locate section 8.2")
        """
        self._assert_built()
        indices = self._sparse_ranked(query_text, min(top_k * 2, len(self._chunks)))
        return self._collect(indices[:top_k], method="sparse")

    def search_dense(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        FAISS semantic retrieval — best for conceptual / interpretive queries.
        ("what protection does the agreement give me if a supplier defaults")
        """
        self._assert_built()
        embedder = self._get_embedder()
        q_emb = embedder.encode([query_text], convert_to_numpy=True)[0]
        indices = self._dense_ranked(q_emb, min(top_k * 2, len(self._chunks)))
        return self._collect(indices[:top_k], method="dense")

    def search_hybrid(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        RRF fusion — best for comparative / multi-clause queries, and the
        safe fallback for low-confidence classifier decisions.
        """
        self._assert_built()
        embedder = self._get_embedder()
        q_emb = embedder.encode([query_text], convert_to_numpy=True)[0]

        n = min(top_k * 4, len(self._chunks))
        dense_ranked = self._dense_ranked(q_emb, n)
        sparse_ranked = self._sparse_ranked(query_text, n)
        fused = self._rrf(dense_ranked, sparse_ranked, k=self._rrf_k)

        indices = [idx for idx, _ in fused[:top_k]]
        return self._collect(indices, method="hybrid")

    # ── Convenience ──────────────────────────────────────────────────────────

    @property
    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    # ── Private: retrieval helpers ────────────────────────────────────────────

    def _dense_ranked(self, query_embedding: np.ndarray, n: int) -> list[int]:
        _, indices = self._index.search(
            query_embedding.reshape(1, -1).astype("float32"), n
        )
        return [int(i) for i in indices[0] if i != -1]

    def _sparse_ranked(self, query_text: str, n: int) -> list[int]:
        scores = self._bm25.get_scores(query_text.lower().split())
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

    @staticmethod
    def _rrf(*rank_lists: list[int], k: int = 60) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for ranked in rank_lists:
            for rank, idx in enumerate(ranked):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def _collect(self, indices: list[int], method: str) -> list[dict]:
        """Return chunk dicts enriched with retrieval_method field."""
        results = []
        for idx in indices:
            if 0 <= idx < len(self._chunks):
                chunk = dict(self._chunks[idx])
                chunk["retrieval_method"] = method
                results.append(chunk)
        return results

    def _assert_built(self) -> None:
        if self.is_empty or self._bm25 is None or self._index is None:
            raise RuntimeError(
                "Store is empty. Call build_from_jsonl() or load() first."
            )

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info("Loading embedding model: %s", self._model_name)
            self._embedder = SentenceTransformer(self._model_name)
        return self._embedder