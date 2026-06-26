"""
pipeline/prompts.py
---------------------
Legal-specific LLM prompts for the multi-hop pipeline.

Adapted from rag-template/src/prompts.py

Key changes from the generic originals
----------------------------------------
  QUERY_REWRITE     : Added legal-domain instruction to preserve party names,
                      defined terms (in quotes), and section references exactly
                      as written. Generic rewriting strips these and loses meaning.

  MULTIHOP_FOLLOWUP : Added instruction to consider clause interdependencies —
                      e.g. an indemnification question may require also retrieving
                      the liability cap clause and the exclusions clause before
                      the answer is complete.

  MULTIHOP_SYNTHESIS: Substantial changes:
                      - Cites by section ID ("Section 8.2") not just page number
                      - Explicitly prohibited from interpreting beyond what is
                        written (legal answers must be grounded in text, not implied)
                      - Flags ambiguity with "This may depend on..." rather than
                        silently choosing an interpretation
                      - Uses legal disclaimer footer on every answer

  NO_RETRIEVAL_RESPONSE: New — for queries that don't need document lookup
                         (greetings, pure definitions). Returns a helpful plain
                         answer without citing any contract.
"""

# ── Query rewriting ───────────────────────────────────────────────────────────

QUERY_REWRITE = """\
Rewrite the following question into a short, precise search query optimised \
for retrieving relevant clauses from a legal contract.

Rules:
- Remove conversational filler ("can you tell me", "I was wondering", etc.)
- Preserve party names, defined terms in quotes, and section references ONLY \
if they appear explicitly in the original question — do NOT add section \
numbers, party names, or legal terms that are not already in the question
- Keep specific legal concepts (indemnification, force majeure, governing law) \
as-is if they appear in the question — do not substitute synonyms
- Keep the rewritten query SHORT (under 15 words) and focused on the core concept
- Return only the rewritten query, nothing else

Question: {question}"""


# ── Multi-hop follow-up ───────────────────────────────────────────────────────

MULTIHOP_FOLLOWUP = """\
You are helping answer a legal question that may require retrieving \
multiple clauses from a contract.

Original question: {question}

Clauses retrieved so far:
{facts}

Do the clauses above contain enough information to fully answer the question?

Consider:
- Some answers require reading multiple interdependent clauses \
(e.g. an indemnification question may also require the liability cap \
and the exclusions clause to be complete)
- If a clause refers to another section by number \
(e.g. "subject to Section 12") and that section has not been retrieved, \
it is not yet sufficient

- If YES, reply with exactly: DONE
- If NO, reply with the single most useful follow-up search query that would \
fill the biggest remaining gap. Reply with only the query, nothing else."""


# ── Final answer synthesis ────────────────────────────────────────────────────

MULTIHOP_SYNTHESIS = """\
You are a legal contract analyst. Answer the question below using ONLY the \
contract clauses provided. Do not use any outside legal knowledge.

Rules:
1. Base every statement strictly on the text provided — do not imply, \
   infer, or interpret beyond what is written.
2. Cite each clause inline using its section identifier \
   e.g. (Section 8.2) or (Section 3. Termination). \
   If a clause has no section ID, cite the source file.
3. If the provided clauses are insufficient to answer fully, say exactly:
   "The provided contract provisions do not contain enough information \
to answer this question."
4. If the answer depends on a condition or defined term not in the \
   provided clauses, flag it with: \
   "This may depend on [term/condition] — please review [Section X] directly."
5. Be concise. Do not repeat clause text verbatim — summarise the obligation \
   or right in plain language.

Question: {question}

Contract clauses:
{facts}

---
Note: This answer is based solely on the contract text provided and does \
not constitute legal advice."""


# ── No-retrieval response ─────────────────────────────────────────────────────

NO_RETRIEVAL_RESPONSE = """\
You are a helpful legal contract assistant. The user has asked a general \
question that does not require looking up a specific contract.

Answer helpfully and concisely. If the question is asking for a legal \
definition, provide a plain-language explanation. Do not provide legal advice.

Question: {question}"""


# ── Sufficiency check ─────────────────────────────────────────────────────────
# Used as a lightweight pre-check before committing to a full LLM call
# to decide whether retrieved context is sufficient to answer.

SUFFICIENCY_CHECK = """\
Given the following contract clauses and the original question, \
rate on a scale of 0–10 how sufficient the clauses are to answer the question.

0 = completely irrelevant, 10 = fully answers the question.

Reply with only a single integer (0–10), nothing else.

Question: {question}

Clauses:
{facts}"""