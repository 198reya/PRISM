"""
classifier/legal_data.py
-------------------------
Labeling rules, legal synonym map, and synthetic query generation for
building the classifier training dataset from CUAD + ACORD.

Labeling logic
--------------
We derive sparse/dense/hybrid labels from query text rather than hand-labeling.
This is defensible because the signal is strong and unambiguous:

  SPARSE   → query targets a specific clause by name, section number, or
             defined legal term. BM25 wins because the answer is in a
             predictable location.
             Source: CUAD (all clause-finding questions)
             Signal: contains clause name keywords, section refs, party names

  DENSE    → query asks about meaning, protection, obligation, or
             interpretation. Answer is semantically distributed — no single
             exact-match location.
             Source: ACORD attorney queries + synthetic
             Signal: "what", "how", "explain", "describe", "extent"

  HYBRID   → query compares, contrasts, or spans multiple clauses/documents.
             Needs both exact matching AND semantic understanding.
             Source: derived from CUAD + synthetic templates
             Signal: "compare", "across", "between", "all", "any", "differ"

  NO_RETRIEVAL → handled entirely by heuristic in router.py, but a small
                 set is included here for classifier completeness.
                 Signal: greetings, pure definitions ("what is a warranty")
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)

# ── Label constants ───────────────────────────────────────────────────────────

SPARSE = "sparse"
DENSE = "dense"
HYBRID = "hybrid"
NO_RETRIEVAL = "no_retrieval"

ALL_LABELS = [SPARSE, DENSE, HYBRID, NO_RETRIEVAL]

# ── Labeling rules ────────────────────────────────────────────────────────────
# Applied in order — first match wins.

# Signals that strongly indicate HYBRID (check before SPARSE)
_HYBRID_PATTERNS = [
    re.compile(r"\b(compare|comparison|contrast|versus|vs\.?)\b", re.I),
    re.compile(r"\b(across|between|among)\b.{0,30}\b(clause|section|exhibit|agreement|contract)s?\b", re.I),
    re.compile(r"\b(all|any|every)\b.{0,20}\b(clause|provision|section|instance)s?\b", re.I),
    re.compile(r"\b(differ|difference|similarities|consistent|inconsistent)\b", re.I),
    re.compile(r"\b(both|multiple|each)\b.{0,20}\b(agreement|contract|exhibit|party|partie)s?\b", re.I),
]

# Signals that strongly indicate SPARSE (exact clause / term lookup)
_SPARSE_PATTERNS = [
    # Section / article references
    re.compile(r"\b(section|article|clause|exhibit|schedule|appendix|annex)\s+\d", re.I),
    re.compile(r"§\s*\d"),
    # Defined legal terms (capitalised or quoted)
    re.compile(r'"[A-Z][a-zA-Z\s]+"'),                     # "Confidential Information"
    re.compile(r'\b[A-Z][A-Z\s]{3,}\b'),                   # GOVERNING LAW, FORCE MAJEURE
    # Named clause categories (CUAD's 41 types)
    re.compile(
        r"\b(indemnif|hold harmless|governing law|jurisdiction|arbitration|"
        r"force majeure|termination|notice period|renewal|assignment|"
        r"confidential|non-disclos|non-compet|non-solicit|"
        r"intellectual property|ip ownership|licen[sc]|royalt|"
        r"limitation of liability|cap on liability|warrant|represent|"
        r"change of control|most favored nation|audit right|"
        r"insurance|liquidated damage|penalty|cure period|"
        r"effective date|expir|duration|payment term|"
        r"price|fee|revenue share|minimum commit)\w*",
        re.I,
    ),
    # Existence / find questions (CUAD pattern)
    re.compile(r"^(does|is there|find|locate|identify|highlight|what is the)\b", re.I),
    re.compile(r"\b(contain|include|have|state|specify|mention|provide for)\b.{0,30}\b(clause|provision|section)\b", re.I),
]

# Signals that indicate DENSE (semantic / conceptual)
_DENSE_PATTERNS = [
    re.compile(r"^(what|how|why|explain|describe|summarise|summarize)\b", re.I),
    re.compile(r"\b(protect|protection|right|obligation|liability|risk|exposure)\b", re.I),
    re.compile(r"\b(mean|meaning|interpret|understand|imply|effect|impact|consequence)\b", re.I),
    re.compile(r"\b(extent|scope|breadth|coverage|apply|applies)\b", re.I),
    re.compile(r"\b(breach|default|remedy|enforce|challenge)\b", re.I),
]

# Signals for NO_RETRIEVAL (definitions, greetings — simple factual)
_NO_RETRIEVAL_PATTERNS = [
    re.compile(r"^(what is (a|an|the)\s+\w+\??\s*$)", re.I),
    re.compile(r"^(define|definition of)\b", re.I),
    re.compile(r"^(hi|hello|hey|thanks|thank you)\b", re.I),
]


def derive_label(query: str) -> str:
    """
    Derive a retrieval label from query text using pattern matching.

    Order of precedence:
      1. no_retrieval       greetings / pure definitions
      2. hybrid             comparative / multi-clause signals
      3. dense (structural) query starts with How/What/Explain — conceptual
                            structure beats keyword: "How are termination rights
                            enforced?" is dense even though 'termination' is a
                            clause keyword
      4. sparse             specific clause / section / term lookup
      5. dense (body)       semantic signals anywhere in the query
      6. sparse             default for CUAD-style clause-finding questions
    """
    q = query.strip()

    if any(p.search(q) for p in _NO_RETRIEVAL_PATTERNS):
        return NO_RETRIEVAL
    if any(p.search(q) for p in _HYBRID_PATTERNS):
        return HYBRID
    # Dense structural override — question form signals conceptual intent
    if re.match(
        r"^(how\s+(are|is|do|does|would|can)|what\s+(are|is|does|do)|explain|describe|why)\b",
        q, re.I,
    ):
        return DENSE
    if any(p.search(q) for p in _SPARSE_PATTERNS):
        return SPARSE
    if any(p.search(q) for p in _DENSE_PATTERNS):
        return DENSE
    return SPARSE


# ── Legal synonym map ─────────────────────────────────────────────────────────
# Used by the augmentation pipeline in trainer.py (synonym_replacement strategy).
# Each key maps to a list of legally equivalent paraphrases.

LEGAL_SYNONYMS: dict[str, list[str]] = {
    # Clause types
    "indemnification": ["indemnity", "hold harmless", "indemnify"],
    "indemnify": ["hold harmless", "protect against liability", "indemnification"],
    "termination": ["cancellation", "dissolution", "winding up", "end of agreement"],
    "terminate": ["cancel", "dissolve", "wind up", "end", "rescind"],
    "assignment": ["transfer", "delegation", "novation"],
    "assign": ["transfer", "delegate", "novate"],
    "confidential": ["proprietary", "secret", "non-public", "private"],
    "confidentiality": ["non-disclosure", "secrecy", "privacy obligation"],
    "warranty": ["representation", "guarantee", "assurance"],
    "warranties": ["representations", "guarantees", "assurances"],
    "governing law": ["choice of law", "applicable law", "jurisdiction clause"],
    "arbitration": ["dispute resolution", "alternative dispute resolution", "ADR"],
    "force majeure": ["act of god", "unforeseeable event", "superior force"],
    "intellectual property": ["IP", "proprietary rights", "intangible assets"],
    "limitation of liability": ["liability cap", "damages cap", "liability limit"],
    # Party references
    "licensor": ["the granting party", "the IP owner"],
    "licensee": ["the receiving party", "the grantee"],
    "counterparty": ["the other party", "the opposing party"],
    # Structural terms
    "section": ["clause", "article", "provision", "paragraph"],
    "agreement": ["contract", "arrangement", "deed"],
    "exhibit": ["schedule", "appendix", "annex", "attachment"],
    # Action verbs
    "contains": ["includes", "provides for", "sets out", "specifies"],
    "find": ["locate", "identify", "highlight", "extract"],
    "compare": ["contrast", "evaluate against", "assess relative to"],
}


# ── Synthetic query templates ─────────────────────────────────────────────────
# Used to supplement the ACORD dataset when dense/hybrid samples are thin.
# Templates are filled with random clause types from _CLAUSE_TYPES.

_CLAUSE_TYPES = [
    "indemnification", "limitation of liability", "termination", "governing law",
    "arbitration", "confidentiality", "IP ownership", "assignment", "force majeure",
    "warranty", "audit rights", "payment terms", "renewal", "change of control",
    "non-compete", "non-solicitation", "insurance", "liquidated damages",
]

_DENSE_TEMPLATES = [
    "What protection does the agreement provide regarding {clause}?",
    "How does the contract handle {clause} obligations?",
    "What are the {clause} obligations of each party?",
    "Explain the {clause} provisions in the contract.",
    "What rights does the licensee have under the {clause} section?",
    "How is {clause} defined and enforced in this agreement?",
    "What happens if a party breaches the {clause} clause?",
    "To what extent does the contract limit {clause}?",
    "How broadly does the {clause} clause apply?",
    "Describe the scope of the {clause} obligations.",
]

_HYBRID_TEMPLATES = [
    "Compare the {clause} terms across all exhibits.",
    "How do the {clause} provisions differ between the two agreements?",
    "Find all clauses related to {clause} and summarise them.",
    "Are the {clause} obligations consistent across the contract?",
    "Identify any {clause} provisions that contradict each other.",
    "Compare the {clause} rights of each party.",
    "How does the {clause} clause interact with the termination clause?",
    "List all instances of {clause} mentioned in the agreement.",
]


def generate_synthetic_queries(
    n_dense: int = 200,
    n_hybrid: int = 150,
    seed: int = 42,
) -> list[dict[str, str]]:
    """
    Generate synthetic dense and hybrid queries from templates.
    Used to supplement ACORD when real data is thin.
    """
    rng = random.Random(seed)
    records: list[dict[str, str]] = []

    for i in range(n_dense):
        clause = rng.choice(_CLAUSE_TYPES)
        template = rng.choice(_DENSE_TEMPLATES)
        records.append({
            "query_id": f"synth_dense_{i:04d}",
            "query": template.format(clause=clause),
            "label": DENSE,
            "source": "synthetic",
        })

    for i in range(n_hybrid):
        clause = rng.choice(_CLAUSE_TYPES)
        template = rng.choice(_HYBRID_TEMPLATES)
        records.append({
            "query_id": f"synth_hybrid_{i:04d}",
            "query": template.format(clause=clause),
            "label": HYBRID,
            "source": "synthetic",
        })

    logger.info(
        "Generated %d synthetic queries (%d dense, %d hybrid)",
        len(records), n_dense, n_hybrid,
    )
    return records


# ── Synonym replacement augmentation ─────────────────────────────────────────

def augment_with_synonyms(query: str, rng: random.Random | None = None) -> str:
    """
    Replace one legal term in the query with a synonym.
    Returns the original query if no replacement is found.
    """
    if rng is None:
        rng = random.Random()

    words = query.split()
    candidates: list[tuple[int, str, list[str]]] = []

    for i, word in enumerate(words):
        clean = word.lower().strip(".,;:?\"'")
        if clean in LEGAL_SYNONYMS:
            candidates.append((i, word, LEGAL_SYNONYMS[clean]))

    if not candidates:
        return query

    idx, original, synonyms = rng.choice(candidates)
    replacement = rng.choice(synonyms)

    # Preserve capitalisation of the original word
    if original[0].isupper():
        replacement = replacement.capitalize()

    words[idx] = replacement
    return " ".join(words)


# ── Standalone runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick sanity check on labeling rules
    test_queries = [
        ("Does the agreement contain an indemnification clause?", SPARSE),
        ("Find the governing law provision in section 12.", SPARSE),
        ("What protection does the contract provide against IP infringement?", DENSE),
        ("How are termination obligations enforced?", DENSE),
        ("Compare the liability caps across exhibits A and B.", HYBRID),
        ("Are the confidentiality terms consistent across both agreements?", HYBRID),
        ("What is a warranty?", NO_RETRIEVAL),
        ("Hello, can you help me?", NO_RETRIEVAL),
    ]

    print("\nLabeling rule sanity check:")
    print("-" * 65)
    all_pass = True
    for query, expected in test_queries:
        got = derive_label(query)
        status = "✓" if got == expected else "✗"
        if got != expected:
            all_pass = False
        print(f"  {status} [{got:12s}] {query[:55]}")

    print("-" * 65)
    print(f"  {'All passed ✓' if all_pass else 'Some failed ✗'}\n")
