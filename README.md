# Legal Adaptive RAG

Adaptive retrieval-augmented generation for legal contract analysis. Routes each query to the optimal retrieval strategy: BM25 sparse, FAISS dense, or RRF hybrid, using a fine-tuned DeBERTa-v3-small classifier, with a confidence-based fallback that degrades gracefully on out-of-distribution queries.

---
I built this because I wanted to understand what happens when a retrieval system knows when it’s wrong. Legal queries are high-stakes; a missed clause matters. The router’s job isn’t to be perfect; it’s to know when to play it safe.

## Why adaptive retrieval matters for legal text

Most RAG implementations use a single retrieval strategy regardless of query type. For legal contracts this is a meaningful limitation:

- **Exact clause lookup** ("find the indemnification clause") benefits from BM25 keyword matching — the answer is in a specific, predictable location
- **Conceptual questions** ("what protection does the agreement give me if a supplier defaults") benefit from FAISS semantic search — the answer is semantically distributed, not keyword-searchable
- **Comparative questions** ("compare termination rights across both agreements") need both

A classifier that routes to the right strategy per query produces more accurate retrieval than always using hybrid, and measurably faster retrieval than always using hybrid (sparse-only queries skip the embedding step entirely).

---

## Architecture

```
Query
  │
  ▼
ConfidenceRouter (DeBERTa-v3-small, ONNX INT8)
  │
  ├── confidence ≥ 0.50 → use classifier's decision
  │     ├── sparse       → BM25 keyword search
  │     ├── dense        → FAISS semantic search
  │     ├── hybrid       → BM25 + FAISS + RRF fusion
  │     └── no_retrieval → skip store, answer directly
  │
  └── confidence < 0.50 → fallback to hybrid (safe default)
        [caught: 73% of misclassifications on out-of-distribution queries]
  │
  ▼
AdaptiveRetriever
  │  (LegalVectorStore: BM25Okapi + FAISS IndexFlatL2)
  │  (LegalChunker: clause-aware splits with section metadata)
  │
  ▼
Multi-hop loop (max 3 hops)
  │  ├── retrieve → sufficiency check (0–10 LLM score)
  │  ├── if score ≥ 7 or hops exhausted → synthesise
  │  └── else → generate follow-up query and repeat
  │
  ▼
PipelineResult
  ├── answer          (grounded in contract text, not implied)
  ├── cited_sections  [(section_id, source_file) pairs]
  ├── route_decision  (strategy + confidence + fallback flag)
  └── hops            (number of retrieval iterations)
```

---

## Results

### Classifier performance

The classifier was fine-tuned on ~1,150 labeled queries derived from CUAD (41 unique real queries, clause-finding format) and synthetic templates generated from legal query patterns. 96% of training data is synthetic — an honest limitation documented below.

| Set | Raw classifier accuracy | Routed accuracy (threshold=0.50) |
|-----|------------------------|----------------------------------|
| Synthetic test set (n=116) | **1.00** | 0.92 |
| Red-team probe set (n=18) | **0.67** | 0.39 |

**Red-team set** consists of 18 hand-labeled natural-language queries deliberately phrased to avoid the synthetic template structure (e.g. "am i covered if my supplier goes bankrupt" instead of "What protection does the agreement provide regarding indemnification?"). The 0.67 raw accuracy on out-of-distribution phrasing is the meaningful generalization result — the router's routed accuracy of 0.39 is lower because the confidence threshold correctly intercepts uncertain predictions rather than committing to them.

### Confidence threshold selection

Threshold was chosen empirically rather than defaulting to 0.70:

| Threshold | Synth routed acc | Correct→fallback | RT wrong uncaught |
|-----------|-----------------|-----------------|-------------------|
| 0.30 | 1.000 | 0 | 6 |
| 0.40 | 1.000 | 0 | 4 |
| **0.50** | **0.922** | **22** | **3** |
| 0.60 | 0.672 | 75 | 3 |
| 0.70 | 0.664 | 76 | 3 |

At threshold 0.50: the fallback catches the same number of dangerous errors as 0.70 (3 uncaught), while preserving 26 percentage points more in-distribution accuracy. Everything above 0.50 buys zero additional safety at meaningful accuracy cost.

### Fallback safety net (threshold=0.50, red-team set)

| Category | Count |
|----------|-------|
| Misclassified queries (routed) | 11 |
| → caught by fallback | 8 |
| → NOT caught (confidently wrong) | 3 |

**Fallback catch rate: 73%** of misclassifications on out-of-distribution queries were intercepted before reaching a wrong retrieval decision.

### Retrieval routing examples

```
Query: "find the governing law clause"
Route: sparse  conf=0.88  fallback=False
Result: Section 11 (NondisclosureAgreement.pdf) — correct

Query: "what happens to confidential information after the agreement ends"
Route: hybrid  conf=0.45  fallback=True
Result: Section 4 (Basic-Non-Disclosure-Agreement.pdf) — correct
        "nondisclosure provisions survive termination until the information
         no longer qualifies as a trade secret or written release is provided"

Query: "compare how the two agreements handle return of confidential information"
Route: hybrid  conf=0.37  fallback=True
Result: correctly identified Section 3 (Basic NDA) requires explicit return;
        STQC NDA Section 2 does not — comparative answer across two documents
```

---

## Design decisions

### Why a learned classifier over keyword heuristics?

A rule-based approach ("if query contains 'find' or 'locate' → sparse") is fragile and doesn't generalise. "Am i covered if my supplier goes bankrupt" is a dense query with no keyword signal. The classifier learns query structure — question form ("How are X obligations enforced?") is a stronger signal for dense routing than presence of a legal term.

### Why confidence-based fallback?

Legal queries are high-stakes. A miscategorised query doesn't just return lower-quality results — it may silently miss the clause that answers the question. The fallback treats uncertainty as information: when the classifier isn't sure, route to hybrid (the safest strategy, which includes both BM25 and semantic search) rather than guessing.

### Why clause-aware chunking?

Fixed-size or recursive character chunking frequently cuts a clause in half. For legal text this is particularly damaging: retrieving "the Licensee shall indemnify the Licensor" without the liability cap and carve-outs that follow misrepresents an obligation. The `LegalChunker` splits on Section/Article/§ boundaries and numbered clause headers, preserving section IDs in metadata so answers can cite "Section 8.2" rather than a page number.

### The red-team evaluation methodology

Because training data is 96% synthetic, reported in-distribution accuracy (1.00) is not a meaningful measure of real-world performance. The red-team set was designed to probe distribution shift: 18 queries hand-labeled by examining what a real user would actually type, not what a template would generate. Both the synthetic and red-team numbers are reported in the README rather than only the flattering one. The gap between them (1.00 → 0.67 raw, 0.92 → 0.39 routed) is the honest story.

---

## Quick start

### Prerequisites

```bash
pip install -e ".[dev]"
```

### 1. Download and label training data

```bash
python scripts/download_datasets.py        # downloads CUAD from GitHub
python scripts/build_labeled_dataset.py    # derives sparse/dense/hybrid labels
```

### 2. Train the classifier

```bash
python scripts/train_classifier.py --config configs/classifier_config.yaml
python scripts/export_classifier.py --checkpoint outputs/checkpoints/best
```

### 3. Ingest contracts

```bash
mkdir data/raw/contracts
# copy .pdf files into data/raw/contracts/
python scripts/ingest_contracts.py --contracts-dir data/raw/contracts
```

### 4. Build the retrieval index

```python
from legal_rag.retrieval.store import LegalVectorStore
store = LegalVectorStore()
store.build_from_jsonl("data/processed/chunks.jsonl")
store.save("data/index")
```

### 5. Query

```bash
export GROQ_API_KEY=your_key_here  # free tier at console.groq.com
```

```python
from legal_rag.pipeline.pipeline import AdaptiveLegalRAG

pipeline = AdaptiveLegalRAG.from_config("configs/pipeline_config.yaml")
result = pipeline.query("find the governing law clause")

print(result.answer)
print(result.cited_sections)   # [(section_id, source_file)]
print(result.route_decision)   # RouteDecision(strategy=sparse, conf=0.88)
```

### 6. Launch the evaluation dashboard

```bash
streamlit run src/legal_rag/evaluation/dashboard.py
```

---

## Project structure

```
legal-adaptive-rag/
├── src/legal_rag/
│   ├── classifier/
│   │   ├── router.py          # ConfidenceRouter — threshold + heuristic no_retrieval
│   │   ├── predictor.py       # PyTorch + ONNX backends
│   │   ├── trainer.py         # WeightedLossTrainer (class-weighted cross-entropy)
│   │   ├── export.py          # ONNX INT8 export + latency benchmark
│   │   └── legal_data.py      # legal synonym map + synthetic query templates
│   ├── ingestion/
│   │   ├── parsers.py         # pdfplumber / pymupdf with ParsedDocument output
│   │   └── legal_chunker.py   # clause-aware chunker (Section/Article/§/N. Title)
│   ├── retrieval/
│   │   ├── store.py           # BM25Okapi + FAISS + RRF fusion, separate search methods
│   │   └── adaptive.py        # RouteDecision → search_sparse/dense/hybrid dispatch
│   ├── pipeline/
│   │   ├── pipeline.py        # AdaptiveLegalRAG — top-level orchestrator
│   │   ├── multihop.py        # multi-hop loop with clause citation tracking
│   │   └── prompts.py         # legal-specific LLM prompts
│   └── evaluation/
│       ├── metrics.py         # MRR, Hit@K, faithfulness, citation coverage
│       └── dashboard.py       # Streamlit: query UI + parser A/B + metrics panel
├── scripts/
│   ├── download_datasets.py   # CUAD from GitHub
│   ├── build_labeled_dataset.py  # CUAD + synthetic → labeled CSV
│   ├── train_classifier.py    # DeBERTa fine-tune
│   ├── export_classifier.py   # ONNX INT8 export
│   ├── ingest_contracts.py    # PDF → chunks.jsonl
│   └── evaluate_redteam.py    # synthetic vs red-team comparison + threshold sweep
├── configs/
│   ├── pipeline_config.yaml   # retrieval, LLM, router settings
│   └── classifier_config.yaml # training hyperparameters, label set
├── data/
│   ├── raw/contracts/         # input PDF contracts
│   ├── processed/chunks.jsonl # parsed + chunked output
│   ├── splits/                # train/val/test CSVs for classifier
│   └── redteam/redteam_set.csv  # 18 hand-labeled OOD queries
└── tests/                     # 60 unit tests, all mocked (no model files needed)
```

---

## Known limitations

**Training data is 96% synthetic.** CUAD contributes only 41 unique real queries (the same 41 clause-category questions repeated across 510 contracts deduplicate to 41). ACORD was unavailable at download time. Dense and hybrid training examples are entirely synthetic templates. The red-team evaluation was designed specifically to probe this limitation — see Results above.

**Two confidently-wrong failure modes on the red-team set:**
- Casual phrasing of dense questions gets misread as sparse: "does the contract let them sell my data to other people" → predicted sparse, true dense
- The no-retrieval heuristic false-positives on greeting-prefixed clause queries: "hey can you check if there's a part about keeping things secret" → caught by the heuristic as a greeting, true label sparse

Both are documented limitations rather than silently hidden by cherry-picking metrics.

**Small corpus (29 chunks from 3 NDAs).** Ingested contracts are three short NDA templates for demonstration. Section 17 (Survival) of the STQC NDA was not retrieved in the "what happens after termination" example because it was outranked by other sections on a small corpus. Performance will improve with a larger, more varied contract corpus.

**Embedding model reloads once per session.** `LegalVectorStore.load()` does not restore the `SentenceTransformer` object (pickle does not serialize PyTorch models). The embedder is lazily initialized on first query and cached for the session — this is a ~7 second startup cost, not a per-query cost.

---

## Data sources

- **CUAD** (Contract Understanding Atticus Dataset) — NeurIPS 2021. 510 commercial contracts, 13,000+ expert annotations. [GitHub](https://github.com/TheAtticusProject/cuad)
- **ContractNLI NDAs** — Stanford NLP. 607 annotated NDAs under CC-BY 4.0. Used as test PDF corpus. [GitHub](https://stanfordnlp.github.io/contract-nli)
- Synthetic query templates authored for this project (dense + hybrid classes)

---

## Model

**DeBERTa-v3-small** (microsoft/deberta-v3-small) — 44M parameters, fine-tuned for 4-class legal retrieval routing (sparse / dense / hybrid / no_retrieval). Exported to ONNX INT8 for production inference. Class-weighted cross-entropy loss handles label imbalance (no_retrieval is ~8% of training data by design — the heuristic handles most of these before the classifier).

## LLM

Supports Groq (free tier), Ollama (local), Google Gemini (free tier), OpenAI, and Anthropic. Set `pipeline.llm_provider` in `configs/pipeline_config.yaml`. Default: Groq with `llama-3.1-8b-instant`.
