"""
pipeline/multihop.py
----------------------
Legal-aware multi-hop retrieval loop with clause citation tracking.

Adapted from rag-template/src/multihop.py

Key changes from the original
-------------------------------
  1.  Clause citation tracking: the original tracked (source, page) tuples.
      This version tracks (source_file, section_id, chunk_index) so the
      answer can cite "Section 8.2" rather than just "filename, p.3".

  2.  AdaptiveRetriever instead of a direct store.search() call. The
      retriever uses the RouteDecision to pick the right search method —
      the original always called store.search() which internally always
      ran hybrid. Subsequent hops in a multi-hop sequence use the original
      query's RouteDecision so retrieval strategy stays consistent across hops.

  3.  Sufficiency pre-check: before each follow-up LLM call, a lightweight
      integer-score check decides if context is already sufficient. Avoids
      unnecessary LLM calls on easy single-hop questions.

  4.  LLM provider abstraction: supports both OpenAI and Anthropic backends
      via a unified _call() helper. The original was OpenAI-only.

  5.  Legal-specific prompts from pipeline/prompts.py replace the generic ones.
"""

from __future__ import annotations

from legal_rag.classifier.router import RouteDecision
from legal_rag.pipeline.prompts import (
    MULTIHOP_FOLLOWUP,
    MULTIHOP_SYNTHESIS,
    NO_RETRIEVAL_RESPONSE,
    QUERY_REWRITE,
    SUFFICIENCY_CHECK,
)
from legal_rag.retrieval.adaptive import AdaptiveRetriever
from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


def _call(client: object, model: str, prompt: str, max_tokens: int = 256) -> str:
    """
    Unified LLM call — handles Groq, Ollama, Anthropic, OpenAI, and Gemini.

    Dispatch order:
      Gemini   → client.is_gemini sentinel → client.generate()
      Anthropic → hasattr(client, 'messages') → client.messages.create()
      Groq / Ollama / OpenAI → client.chat.completions.create()
    """
    # Gemini (google-generativeai)
    if getattr(client, "is_gemini", False):
        return client.generate(prompt, max_tokens=max_tokens)

    # Anthropic
    if hasattr(client, "messages"):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    # Groq / Ollama / OpenAI — all use the same chat completions API
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def _format_clauses(chunks: list[dict]) -> str:
    """
    Format retrieved chunks for inclusion in a prompt.
    Uses section_id for citation when available, falls back to file + chunk index.
    """
    lines = []
    for c in chunks:
        section = c.get("section_id")
        source = c.get("source_file", "unknown")
        if section:
            ref = f"{source} — {section}"
        else:
            ref = f"{source} — chunk {c.get('chunk_index', '?')}"
        lines.append(f"[{ref}]\n{c['text'][:800]}")  # cap per-chunk to avoid context overflow
    return "\n\n".join(lines)


def _cited_sections(chunks: list[dict]) -> list[dict]:
    """Extract unique (source_file, section_id) pairs for the answer metadata."""
    seen: set[tuple] = set()
    out = []
    for c in chunks:
        key = (c.get("source_file", ""), c.get("section_id", ""))
        if key not in seen:
            seen.add(key)
            out.append({
                "source_file": c.get("source_file", ""),
                "section_id": c.get("section_id"),
                "retrieval_method": c.get("retrieval_method", ""),
            })
    return out


def _sufficiency_score(
    client: object, model: str, question: str, chunks: list[dict]
) -> int:
    """
    Ask the LLM to rate 0–10 whether the retrieved clauses are sufficient.
    Returns 0 on any parse failure (conservative — keeps retrieving).
    """
    if not chunks:
        return 0
    prompt = SUFFICIENCY_CHECK.format(
        question=question, facts=_format_clauses(chunks)
    )
    try:
        reply = _call(client, model, prompt, max_tokens=5)
        return int(reply.strip())
    except (ValueError, Exception):
        return 0


def legal_multihop(
    question: str,
    retriever: AdaptiveRetriever,
    decision: RouteDecision,
    client: object,
    model: str,
    max_hops: int = 3,
    sufficiency_threshold: int = 7,
    synthesis_max_tokens: int = 1024,
    verbose: bool = False,
) -> dict:
    """
    Multi-hop retrieval loop for legal contract Q&A.

    Parameters
    ----------
    question              : The user's original question.
    retriever             : AdaptiveRetriever wrapping the vector store.
    decision              : RouteDecision from ConfidenceRouter — determines
                            which retrieval strategy (sparse/dense/hybrid) to
                            use on every hop.
    client                : OpenAI or Anthropic client instance.
    model                 : Model name to use for LLM calls.
    max_hops              : Maximum retrieval iterations before forcing synthesis.
    sufficiency_threshold : Sufficiency score (0–10) at which to stop early.
                            7 = "mostly sufficient, synthesise now."
    synthesis_max_tokens  : Max tokens for the final answer.

    Returns
    -------
    dict with keys:
        answer          : str — the final synthesised answer
        cited_sections  : list[dict] — unique (source_file, section_id) pairs cited
        hops            : int — number of retrieval iterations performed
        route_decision  : RouteDecision — the routing decision that was used
        retrieval_method: str — sparse | dense | hybrid | no_retrieval
    """
    from legal_rag.classifier.router import RetrievalStrategy

    # ── No-retrieval fast path ──────────────────────────────────────────────
    if decision.strategy == RetrievalStrategy.NO_RETRIEVAL:
        answer = _call(
            client, model,
            NO_RETRIEVAL_RESPONSE.format(question=question),
            max_tokens=512,
        )
        return {
            "answer": answer,
            "cited_sections": [],
            "hops": 0,
            "route_decision": decision,
            "retrieval_method": "no_retrieval",
        }

    # ── Rewrite query for retrieval ─────────────────────────────────────────
    search_query = _call(
        client, model,
        QUERY_REWRITE.format(question=question),
        max_tokens=64,
    )
    if verbose:
        logger.info("[multihop] rewritten query: %r", search_query)

    all_chunks: list[dict] = []
    seen_keys: set[tuple] = set()
    hops_done = 0

    for hop in range(1, max_hops + 1):
        hops_done = hop
        if verbose:
            logger.info("[multihop] hop %d | query: %r", hop, search_query)

        # Retrieve using the classifier's chosen strategy
        new_chunks = retriever.retrieve(search_query, decision)
        for c in new_chunks:
            key = (c.get("source_file"), c.get("section_id"), c.get("chunk_index"))
            if key not in seen_keys:
                all_chunks.append(c)
                seen_keys.add(key)

        # Check if we already have enough context to answer
        score = _sufficiency_score(client, model, question, all_chunks)
        if verbose:
            logger.info("[multihop] sufficiency score: %d/10", score)

        if score >= sufficiency_threshold or hop == max_hops:
            break

        # Ask LLM what follow-up query would fill the remaining gap
        follow_up = _call(
            client, model,
            MULTIHOP_FOLLOWUP.format(
                question=question,
                facts=_format_clauses(all_chunks),
            ),
            max_tokens=64,
        )
        if follow_up.strip().upper() == "DONE":
            if verbose:
                logger.info("[multihop] LLM signalled DONE at hop %d", hop)
            break

        # LLM sometimes responds "NO\n<query>" instead of just the query.
        # Strip any leading NO/YES line so only the actual query is used.
        lines = [l.strip() for l in follow_up.strip().splitlines() if l.strip()]
        if lines and lines[0].upper() in ("NO", "YES", "DONE"):
            lines = lines[1:]
        search_query = " ".join(lines) if lines else follow_up.strip()

    # ── Synthesise final answer ─────────────────────────────────────────────
    answer = _call(
        client, model,
        MULTIHOP_SYNTHESIS.format(
            question=question,
            facts=_format_clauses(all_chunks),
        ),
        max_tokens=synthesis_max_tokens,
    )

    return {
        "answer": answer,
        "cited_sections": _cited_sections(all_chunks),
        "hops": hops_done,
        "route_decision": decision,
        "retrieval_method": decision.strategy.value,
    }