"""
evaluation/metrics.py
-----------------------
Retrieval and answer quality metrics for the legal RAG pipeline.

Four metrics, each measuring a different thing:

  MRR (Mean Reciprocal Rank)
      For a set of queries with known relevant sections, measures how high
      in the ranked retrieval results the relevant section appears.
      MRR = 1/N * sum(1/rank_of_first_relevant_chunk)
      Score 1.0 = relevant chunk always retrieved first.
      Requires a labeled eval set (query → relevant section_id).

  Hit@K
      Binary: did the relevant section appear anywhere in top-K retrieved chunks?
      Hit@1 = strict (correct chunk must be first), Hit@5 = lenient.
      More interpretable than MRR for non-technical stakeholders.

  Faithfulness
      Did the LLM's answer stay grounded in the retrieved chunks?
      Scored 0–1 by asking the LLM to evaluate whether each claim in the
      answer can be traced to the provided context. Uses the same LLM as
      the pipeline so no extra dependency is needed.

  Citation Coverage
      Of the section IDs cited in the answer (e.g. "Section 4"), what
      fraction actually appeared in the retrieved chunks?
      Catches cases where the LLM hallucinated a citation.
      Score 1.0 = every cited section was actually retrieved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class RetrievalMetrics:
    """Aggregated retrieval metrics over an eval set."""
    mrr: float = 0.0
    hit_at_1: float = 0.0
    hit_at_3: float = 0.0
    hit_at_5: float = 0.0
    n_queries: int = 0
    per_query: list[dict] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"MRR={self.mrr:.3f} | "
            f"Hit@1={self.hit_at_1:.3f} | "
            f"Hit@3={self.hit_at_3:.3f} | "
            f"Hit@5={self.hit_at_5:.3f} | "
            f"n={self.n_queries}"
        )


@dataclass
class AnswerMetrics:
    """Answer quality metrics for a single pipeline result."""
    faithfulness: float = 0.0       # 0–1
    citation_coverage: float = 0.0  # 0–1
    n_cited: int = 0
    n_cited_verified: int = 0


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def compute_mrr(
    eval_set: list[dict],
    retrieved_results: list[list[dict]],
    k_values: list[int] | None = None,
) -> RetrievalMetrics:
    """
    Compute MRR and Hit@K over a labeled eval set.

    Parameters
    ----------
    eval_set : list of {query, relevant_section_id, relevant_source_file}
               The relevant_section_id is the ground-truth section that
               should appear in the top results for this query.
               relevant_source_file is optional — if None, any source matches.

    retrieved_results : parallel list of retrieved chunk lists, one per query.
                        Each chunk dict must have section_id and source_file keys.

    k_values : list of K values for Hit@K. Defaults to [1, 3, 5].
    """
    if k_values is None:
        k_values = [1, 3, 5]

    reciprocal_ranks: list[float] = []
    hits: dict[int, list[bool]] = {k: [] for k in k_values}
    per_query: list[dict] = []

    for item, retrieved in zip(eval_set, retrieved_results, strict=False):
        query = item["query"]
        rel_section = str(item["relevant_section_id"])
        rel_source = item.get("relevant_source_file")  # None = match any source

        # Find rank of first relevant chunk (1-indexed)
        first_rank = None
        for rank, chunk in enumerate(retrieved, start=1):
            section_match = str(chunk.get("section_id", "")) == rel_section
            source_match = (
                rel_source is None
                or chunk.get("source_file", "") == rel_source
            )
            if section_match and source_match:
                first_rank = rank
                break

        rr = 1.0 / first_rank if first_rank else 0.0
        reciprocal_ranks.append(rr)

        query_hits: dict[int, bool] = {}
        for k in k_values:
            hit = first_rank is not None and first_rank <= k
            hits[k].append(hit)
            query_hits[k] = hit

        per_query.append({
            "query": query,
            "relevant_section": rel_section,
            "first_rank": first_rank,
            "reciprocal_rank": rr,
            "hits": query_hits,
        })

    n = len(eval_set)
    mrr_score = sum(reciprocal_ranks) / n if n > 0 else 0.0
    hit_scores = {k: sum(hits[k]) / n if n > 0 else 0.0 for k in k_values}

    return RetrievalMetrics(
        mrr=mrr_score,
        hit_at_1=hit_scores.get(1, 0.0),
        hit_at_3=hit_scores.get(3, 0.0),
        hit_at_5=hit_scores.get(5, 0.0),
        n_queries=n,
        per_query=per_query,
    )


# ── Answer quality metrics ────────────────────────────────────────────────────

def compute_faithfulness(
    question: str,
    answer: str,
    retrieved_chunks: list[dict],
    llm_call_fn: "callable",
) -> float:
    """
    Ask the LLM to score whether the answer is grounded in the retrieved chunks.
    Returns a float 0–1.

    Parameters
    ----------
    llm_call_fn : callable(prompt: str, max_tokens: int) -> str
                  Thin wrapper around the pipeline's _call() function,
                  with client and model already bound.
    """
    if not answer or not retrieved_chunks:
        return 0.0

    context = "\n\n".join(
        c["text"][:500] for c in retrieved_chunks[:5]
    )

    prompt = f"""\
You are evaluating whether an AI-generated answer is faithfully grounded \
in the provided contract clauses.

Question: {question}

Retrieved contract clauses:
{context}

Generated answer:
{answer}

Score the faithfulness of the answer on a scale from 0 to 10:
- 10: Every claim in the answer is directly supported by the contract clauses
- 7-9: Most claims are supported; minor inferences present
- 4-6: Some claims are supported but others are not in the clauses
- 1-3: Many claims are not supported or contradict the clauses
- 0: Answer ignores the clauses entirely or is fabricated

Reply with only a single integer (0-10), nothing else."""

    try:
        reply = llm_call_fn(prompt, max_tokens=5)
        score = int(reply.strip())
        return min(max(score, 0), 10) / 10.0
    except (ValueError, Exception):
        return 0.0


def compute_citation_coverage(
    answer: str,
    retrieved_chunks: list[dict],
) -> AnswerMetrics:
    """
    Check what fraction of section IDs cited in the answer
    actually appeared in the retrieved chunks.

    Extracts section references from the answer text using regex
    (e.g. "Section 4", "Section 8.2", "(Section 3)").
    """
    # Extract section IDs from answer text
    cited_raw = re.findall(
        r"\bSection\s+(\d+(?:\.\d+)*)\b|\((\d+(?:\.\d+)*)\)",
        answer,
        flags=re.IGNORECASE,
    )
    cited_ids = {g1 or g2 for g1, g2 in cited_raw if g1 or g2}

    if not cited_ids:
        return AnswerMetrics(faithfulness=0.0, citation_coverage=1.0, n_cited=0, n_cited_verified=0)

    retrieved_section_ids = {
        str(c.get("section_id", ""))
        for c in retrieved_chunks
        if c.get("section_id")
    }

    verified = {sid for sid in cited_ids if sid in retrieved_section_ids}
    coverage = len(verified) / len(cited_ids) if cited_ids else 1.0

    return AnswerMetrics(
        citation_coverage=coverage,
        n_cited=len(cited_ids),
        n_cited_verified=len(verified),
    )


# ── Bundled eval run ──────────────────────────────────────────────────────────

def run_eval(
    pipeline: object,
    eval_set: list[dict],
    llm_call_fn: "callable | None" = None,
) -> dict:
    """
    Run the full evaluation suite against a labeled eval set.

    eval_set format: list of dicts with keys:
        query                : str
        relevant_section_id  : str   (e.g. "4", "11")
        relevant_source_file : str | None

    Returns a dict with retrieval_metrics, per_query_answer_metrics, and summary.
    """
    queries = [item["query"] for item in eval_set]
    all_retrieved: list[list[dict]] = []
    all_answers: list[str] = []
    answer_metrics: list[dict] = []

    for item in eval_set:
        result = pipeline.query(item["query"])
        chunks = []
        if result.route_decision:
            from legal_rag.retrieval.adaptive import AdaptiveRetriever
            retriever: AdaptiveRetriever = pipeline._retriever
            chunks = retriever.retrieve(item["query"], result.route_decision)
        all_retrieved.append(chunks)
        all_answers.append(result.answer)

        cit = compute_citation_coverage(result.answer, chunks)
        faith = (
            compute_faithfulness(item["query"], result.answer, chunks, llm_call_fn)
            if llm_call_fn else 0.0
        )
        cit.faithfulness = faith
        answer_metrics.append({
            "query": item["query"],
            "faithfulness": faith,
            "citation_coverage": cit.citation_coverage,
            "n_cited": cit.n_cited,
            "n_cited_verified": cit.n_cited_verified,
            "route": result.retrieval_method,
            "hops": result.hops,
        })

    retrieval = compute_mrr(eval_set, all_retrieved)
    avg_faithfulness = (
        sum(m["faithfulness"] for m in answer_metrics) / len(answer_metrics)
        if answer_metrics else 0.0
    )
    avg_citation_cov = (
        sum(m["citation_coverage"] for m in answer_metrics) / len(answer_metrics)
        if answer_metrics else 0.0
    )

    return {
        "retrieval": retrieval,
        "answer_metrics": answer_metrics,
        "summary": {
            "mrr": retrieval.mrr,
            "hit_at_1": retrieval.hit_at_1,
            "hit_at_3": retrieval.hit_at_3,
            "hit_at_5": retrieval.hit_at_5,
            "avg_faithfulness": avg_faithfulness,
            "avg_citation_coverage": avg_citation_cov,
            "n_queries": len(eval_set),
        },
    }