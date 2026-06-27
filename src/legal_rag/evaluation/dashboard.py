"""
evaluation/dashboard.py
-------------------------
Streamlit evaluation dashboard for legal-adaptive-rag.

Adapted from rag-eval-lab-develop/app.py

Key additions over the original (which had no eval module at all)
------------------------------------------------------------------
  - Query interface shows RouteDecision badge (sparse / dense / hybrid /
    fallback) alongside the answer — makes the routing logic visible
  - Retrieved chunks displayed with section IDs and source files
  - Parser A/B comparison: upload a PDF and see pdfplumber vs pymupdf
    extraction quality side by side
  - Metrics panel: run the hand-labeled eval set and display
    MRR, Hit@K, faithfulness, citation coverage

Run with:
    streamlit run src/legal_rag/evaluation/dashboard.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Legal Adaptive RAG — Eval Dashboard",
    page_icon="⚖️",
    layout="wide",
)


# ── Route decision badge styling ──────────────────────────────────────────────
_ROUTE_COLORS = {
    "sparse":       "#2563EB",   # blue
    "dense":        "#7C3AED",   # purple
    "hybrid":       "#059669",   # green
    "no_retrieval": "#6B7280",   # grey
}

def _route_badge(strategy: str, confidence: float, fallback: bool) -> str:
    color = _ROUTE_COLORS.get(strategy, "#6B7280")
    fb = " ⚠ fallback" if fallback else ""
    return (
        f'<span style="background:{color};color:white;padding:3px 10px;'
        f'border-radius:12px;font-size:13px;font-weight:500;">'
        f'{strategy}{fb} ({confidence:.0%})</span>'
    )


# ── Session state ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline(config_path: str = "configs/pipeline_config.yaml") -> object:
    """Load the AdaptiveLegalRAG pipeline once and cache across reruns."""
    try:
        from legal_rag.pipeline.pipeline import AdaptiveLegalRAG
        return AdaptiveLegalRAG.from_config(config_path)
    except Exception as e:
        return None, str(e)


# ── Main layout ───────────────────────────────────────────────────────────────
st.title("⚖️ Legal Adaptive RAG — Evaluation Dashboard")

tab_query, tab_parser, tab_metrics = st.tabs([
    "💬 Query Interface", "🔍 Parser Comparison", "📊 Metrics"
])


# ═══════════════════════════════════════════════════════════════
# TAB 1: Query Interface
# ═══════════════════════════════════════════════════════════════
with tab_query:
    col_left, col_right = st.columns([3, 1])

    with col_left:
        st.subheader("Ask a question about your contracts")
        query = st.text_input(
            "Question",
            placeholder="e.g. what happens to confidential information after the agreement ends?",
            label_visibility="collapsed",
        )

    with col_right:
        st.markdown("<br>", unsafe_allow_html=True)
        verbose = st.checkbox("Verbose (show hop detail)", value=False)
        run_btn = st.button("▶ Run", type="primary", use_container_width=True)

    if run_btn and query:
        pipeline = load_pipeline()
        if isinstance(pipeline, tuple):
            st.error(f"Pipeline failed to load: {pipeline[1]}")
        else:
            with st.spinner("Routing → retrieving → generating..."):
                result = pipeline.query(query, verbose=verbose)

            # Route decision badge
            rd = result.route_decision
            if rd:
                st.markdown(
                    f"**Route:** {_route_badge(rd.strategy.value, rd.confidence, rd.fallback)}",
                    unsafe_allow_html=True,
                )
                if rd.fallback and rd.reason:
                    st.caption(f"ℹ {rd.reason}")

            st.markdown(f"**Hops:** {result.hops}")
            st.divider()

            # Answer
            st.subheader("Answer")
            st.info(result.answer)

            # Cited sections
            if result.cited_sections:
                st.subheader("Cited clauses")
                cols = st.columns(min(len(result.cited_sections), 4))
                for i, cite in enumerate(result.cited_sections):
                    with cols[i % len(cols)]:
                        section = cite.get("section_id") or "preamble"
                        source = cite.get("source_file", "")
                        method = cite.get("retrieval_method", "")
                        color = _ROUTE_COLORS.get(method, "#6B7280")
                        st.markdown(
                            f'<div style="border:1px solid {color};border-radius:8px;'
                            f'padding:8px 12px;margin:4px 0;">'
                            f'<b>Section {section}</b><br>'
                            f'<span style="font-size:12px;color:#6B7280;">{source}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )


# ═══════════════════════════════════════════════════════════════
# TAB 2: Parser Comparison
# ═══════════════════════════════════════════════════════════════
with tab_parser:
    st.subheader("Compare PDF parsers on a contract")
    st.caption(
        "Upload a PDF contract and see how pdfplumber vs pymupdf extract "
        "text and how the clause-aware chunker responds to each."
    )

    uploaded = st.file_uploader("Upload a PDF contract", type=["pdf"])

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        try:
            from legal_rag.ingestion.parsers import parse_with_both
            from legal_rag.ingestion.legal_chunker import chunk_document

            with st.spinner("Parsing with both parsers..."):
                results = parse_with_both(tmp_path)

            os.unlink(tmp_path)

            col_plumber, col_mupdf = st.columns(2)

            for col, parser_name in [(col_plumber, "pdfplumber"), (col_mupdf, "pymupdf")]:
                doc = results[parser_name]
                chunks = chunk_document(doc.text, source_path=uploaded.name)
                boundaries = [c for c in chunks if c.section_id]

                with col:
                    st.markdown(f"### {parser_name}")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Characters", f"{len(doc.text):,}")
                    m2.metric("Chunks", len(chunks))
                    m3.metric("Boundaries detected", len(boundaries))

                    st.markdown("**Detected section IDs:**")
                    section_ids = [c.section_id for c in chunks if c.section_id]
                    st.write(", ".join(section_ids) if section_ids else "none detected")

                    with st.expander("Preview extracted text (first 800 chars)"):
                        st.text(doc.text[:800])

                    with st.expander(f"All {len(chunks)} chunks"):
                        for c in chunks:
                            sid = c.section_id or "preamble"
                            st.markdown(
                                f"**[{c.chunk_index}] {sid}** "
                                f"({'split' if c.is_split_clause else 'whole'}, "
                                f"{len(c.text)} chars)"
                            )
                            st.text(c.text[:200])
                            st.divider()

        except Exception as e:
            st.error(f"Parser comparison failed: {e}")


# ═══════════════════════════════════════════════════════════════
# TAB 3: Metrics
# ═══════════════════════════════════════════════════════════════
with tab_metrics:
    st.subheader("Pipeline evaluation metrics")

    eval_path = Path("data/redteam/eval_set.json")
    default_eval = [
        {"query": "find the governing law clause",
         "relevant_section_id": "11", "relevant_source_file": "NondisclosureAgreement.pdf"},
        {"query": "what are the exceptions to confidentiality obligations",
         "relevant_section_id": "5", "relevant_source_file": "NondisclosureAgreement.pdf"},
        {"query": "return of confidential information after termination",
         "relevant_section_id": "3", "relevant_source_file": "Basic-Non-Disclosure-Agreement.pdf"},
        {"query": "what is the notice period for termination",
         "relevant_section_id": "4", "relevant_source_file": "Basic-Non-Disclosure-Agreement.pdf"},
        {"query": "indemnification and remedies for breach",
         "relevant_section_id": "6", "relevant_source_file": "NondisclosureAgreement.pdf"},
        {"query": "non solicitation obligations after agreement ends",
         "relevant_section_id": "18", "relevant_source_file": "NondisclosureAgreement.pdf"},
    ]

    st.info(
        "Running metrics requires querying the pipeline once per eval example. "
        "This takes ~15-30 seconds depending on LLM latency."
    )

    if st.button("▶ Run evaluation", type="primary"):
        pipeline = load_pipeline()
        if isinstance(pipeline, tuple):
            st.error(f"Pipeline failed to load: {pipeline[1]}")
        else:
            from legal_rag.evaluation.metrics import compute_mrr, compute_citation_coverage

            all_retrieved = []
            all_answers_meta = []

            progress = st.progress(0, text="Running eval queries...")

            for i, item in enumerate(default_eval):
                progress.progress((i + 1) / len(default_eval), text=f"Query {i+1}/{len(default_eval)}: {item['query'][:50]}...")
                result = pipeline.query(item["query"])
                chunks = pipeline._retriever.retrieve(
                    item["query"], result.route_decision
                ) if result.route_decision else []
                all_retrieved.append(chunks)

                cit = compute_citation_coverage(result.answer, chunks)
                all_answers_meta.append({
                    "query": item["query"],
                    "answer": result.answer,
                    "route": result.retrieval_method,
                    "hops": result.hops,
                    "citation_coverage": cit.citation_coverage,
                    "n_cited": cit.n_cited,
                    "conf": result.route_decision.confidence if result.route_decision else 0,
                    "fallback": result.route_decision.fallback if result.route_decision else False,
                })

            progress.empty()

            retrieval = compute_mrr(default_eval, all_retrieved)

            # Summary metrics
            st.subheader("Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MRR", f"{retrieval.mrr:.3f}")
            c2.metric("Hit@1", f"{retrieval.hit_at_1:.3f}")
            c3.metric("Hit@3", f"{retrieval.hit_at_3:.3f}")
            c4.metric("Hit@5", f"{retrieval.hit_at_5:.3f}")

            avg_cov = sum(m["citation_coverage"] for m in all_answers_meta) / len(all_answers_meta)
            st.metric("Avg citation coverage", f"{avg_cov:.3f}")

            # Per-query breakdown
            st.subheader("Per-query breakdown")
            for meta, per_q in zip(all_answers_meta, retrieval.per_query):
                with st.expander(
                    f"{'✅' if per_q['first_rank'] and per_q['first_rank'] <= 3 else '❌'} "
                    f"{meta['query']} | route={meta['route']} | "
                    f"rank={per_q['first_rank'] or 'not found'} | "
                    f"cite_cov={meta['citation_coverage']:.0%}"
                ):
                    rd_color = _ROUTE_COLORS.get(meta["route"], "#6B7280")
                    st.markdown(
                        f"**Route:** {_route_badge(meta['route'], meta['conf'], meta['fallback'])}  "
                        f"**Hops:** {meta['hops']}",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**First relevant rank:** {per_q['first_rank'] or 'not retrieved'}")
                    st.markdown(f"**Citation coverage:** {meta['citation_coverage']:.0%} ({meta['n_cited']} citations)")
                    st.markdown("**Answer:**")
                    st.info(meta["answer"])