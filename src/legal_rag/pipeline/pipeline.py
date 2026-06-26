"""
pipeline/pipeline.py
----------------------
AdaptiveLegalRAG — top-level orchestrator that ties every phase together
into a single clean API:

    pipeline = AdaptiveLegalRAG.from_config("configs/pipeline_config.yaml")
    result   = pipeline.query("find the indemnification clause in exhibit A")

    result.answer           # str — the synthesised answer
    result.cited_sections   # list[dict] — cited section IDs
    result.route_decision   # RouteDecision — classifier's routing choice
    result.hops             # int — number of retrieval iterations

Full flow per query
--------------------
  1. ConfidenceRouter classifies the query → RouteDecision
     (sparse / dense / hybrid / no_retrieval, with confidence score)
  2. AdaptiveRetriever dispatches to the correct retrieval method
  3. legal_multihop() iterates: retrieve → sufficiency check → follow-up
     until context is sufficient or max_hops is reached
  4. LLM synthesises a final answer with clause citations
  5. Returns a PipelineResult dataclass with the full audit trail
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from legal_rag.classifier.router import ConfidenceRouter, RouteDecision
from legal_rag.pipeline.multihop import legal_multihop
from legal_rag.retrieval.adaptive import AdaptiveRetriever
from legal_rag.retrieval.store import LegalVectorStore
from legal_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """
    Full result of one pipeline.query() call — includes the answer AND
    the complete routing + retrieval audit trail so the eval dashboard
    can show exactly what the system did and why.
    """
    question: str
    answer: str
    cited_sections: list[dict] = field(default_factory=list)
    route_decision: RouteDecision | None = None
    retrieval_method: str = ""
    hops: int = 0

    def __str__(self) -> str:
        sections = ", ".join(
            f"{c['section_id']} ({c['source_file']})"
            for c in self.cited_sections if c.get("section_id")
        ) or "none"
        return (
            f"Question : {self.question}\n"
            f"Route    : {self.route_decision}\n"
            f"Hops     : {self.hops}\n"
            f"Cited    : {sections}\n"
            f"Answer   : {self.answer}"
        )


class AdaptiveLegalRAG:
    """
    Top-level orchestrator for legal contract Q&A.

    Instantiate via from_config() (recommended) or directly.

    Parameters
    ----------
    router    : ConfidenceRouter wrapping the trained DeBERTa classifier.
    store     : LegalVectorStore with the ingested contract chunks indexed.
    client    : OpenAI or Anthropic LLM client.
    model     : LLM model name.
    top_k     : Chunks retrieved per hop.
    max_hops  : Max retrieval iterations per query.
    sufficiency_threshold : 0–10 score at which multi-hop stops early.
    synthesis_max_tokens  : Max tokens for the final answer.
    """

    def __init__(
        self,
        router: ConfidenceRouter,
        store: LegalVectorStore,
        client: object,
        model: str,
        top_k: int = 5,
        max_hops: int = 3,
        sufficiency_threshold: int = 7,
        synthesis_max_tokens: int = 1024,
    ) -> None:
        self._router = router
        self._retriever = AdaptiveRetriever(store, top_k=top_k)
        self._client = client
        self._model = model
        self._max_hops = max_hops
        self._sufficiency_threshold = sufficiency_threshold
        self._synthesis_max_tokens = synthesis_max_tokens

        logger.info(
            "AdaptiveLegalRAG ready | model=%s | top_k=%d | max_hops=%d",
            model, top_k, max_hops,
        )

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config_path: str | Path = "configs/pipeline_config.yaml") -> "AdaptiveLegalRAG":
        """
        Build the full pipeline from pipeline_config.yaml.
        Loads router (ONNX or PyTorch), vector store, and LLM client.
        """
        cfg = OmegaConf.load(str(config_path))

        # Router
        backend = cfg.router.get("backend", "onnx")
        threshold = cfg.router.confidence_threshold
        if backend == "onnx":
            router = ConfidenceRouter.from_onnx(cfg.router.model_dir, threshold)
        else:
            router = ConfidenceRouter.from_pretrained(cfg.router.model_dir, threshold)

        # Vector store
        store = LegalVectorStore.load(
            index_dir="data/index",
            embedding_model=cfg.retrieval.embedding_model,
            rrf_k=cfg.retrieval.rrf_k,
        )

        # LLM client
        client, model = _build_llm_client(cfg.pipeline.llm_provider, cfg.pipeline.llm_model)

        return cls(
            router=router,
            store=store,
            client=client,
            model=model,
            top_k=cfg.retrieval.top_k,
            max_hops=cfg.pipeline.max_hops,
            sufficiency_threshold=int(cfg.pipeline.sufficiency_threshold * 10),
            synthesis_max_tokens=cfg.pipeline.llm_max_tokens,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def query(self, question: str, verbose: bool = False) -> PipelineResult:
        """
        Answer a legal question about the ingested contracts.

        Parameters
        ----------
        question : Natural language question about the contracts.
        verbose  : If True, log each hop's search query and sufficiency score.

        Returns
        -------
        PipelineResult with answer, cited sections, route decision, and hop count.
        """
        decision: RouteDecision = self._router.route(question)
        logger.info("[pipeline] %s", decision)

        raw = legal_multihop(
            question=question,
            retriever=self._retriever,
            decision=decision,
            client=self._client,
            model=self._model,
            max_hops=self._max_hops,
            sufficiency_threshold=self._sufficiency_threshold,
            synthesis_max_tokens=self._synthesis_max_tokens,
            verbose=verbose,
        )

        return PipelineResult(
            question=question,
            answer=raw["answer"],
            cited_sections=raw["cited_sections"],
            route_decision=raw["route_decision"],
            retrieval_method=raw["retrieval_method"],
            hops=raw["hops"],
        )

    def query_batch(self, questions: list[str]) -> list[PipelineResult]:
        """Answer multiple questions. Results are independent — no shared context."""
        return [self.query(q) for q in questions]


# ── LLM client factory ────────────────────────────────────────────────────────

def _build_llm_client(provider: str, model: str) -> tuple[object, str]:
    """
    Build an LLM client from the provider name.

    Supported providers and their free options
    -------------------------------------------
    groq      : Free tier — 14,400 req/day on Llama-3.1-8b
                Key from console.groq.com (free signup)
                Set env: GROQ_API_KEY
                Suggested model: "llama-3.1-8b-instant"

    ollama    : Fully local, no API key, no rate limits
                Install from ollama.ai, then: ollama pull llama3.2
                No env variable needed
                Suggested model: "llama3.2" or "phi3"

    gemini    : Free tier — 15 req/min on gemini-1.5-flash
                Key from aistudio.google.com (free signup)
                Set env: GEMINI_API_KEY
                Suggested model: "gemini-1.5-flash"

    anthropic : Paid — set env: ANTHROPIC_API_KEY
    openai    : Paid — set env: OPENAI_API_KEY
    """
    provider = provider.lower()

    if provider == "groq":
        try:
            from groq import Groq
            client = Groq()           # reads GROQ_API_KEY from env
            logger.info("LLM: Groq | model=%s", model)
            return client, model
        except ImportError:
            raise ImportError("Run: pip install groq")

    if provider == "ollama":
        # Ollama exposes an OpenAI-compatible API at localhost:11434
        try:
            from openai import OpenAI
            client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama",     # required by the client but unused
            )
            logger.info("LLM: Ollama (local) | model=%s", model)
            return client, model
        except ImportError:
            raise ImportError("Run: pip install openai")

    if provider == "gemini":
        try:
            import google.generativeai as genai
            import os
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
            # Wrap in a thin adapter so _call() works the same way
            client = _GeminiAdapter(model)
            logger.info("LLM: Gemini | model=%s", model)
            return client, model
        except ImportError:
            raise ImportError("Run: pip install google-generativeai")

    if provider == "anthropic":
        try:
            import anthropic
            client = anthropic.Anthropic()
            logger.info("LLM: Anthropic | model=%s", model)
            return client, model
        except ImportError:
            raise ImportError("Run: pip install anthropic")

    if provider == "openai":
        try:
            import openai
            client = openai.OpenAI()
            logger.info("LLM: OpenAI | model=%s", model)
            return client, model
        except ImportError:
            raise ImportError("Run: pip install openai")

    raise ValueError(
        f"Unknown provider '{provider}'. "
        "Supported: groq, ollama, gemini, anthropic, openai"
    )


class _GeminiAdapter:
    """
    Thin wrapper around google-generativeai so _call() in multihop.py
    doesn't need a special code path — it checks hasattr(client, 'messages')
    for Anthropic and falls through to the OpenAI chat format for everything
    else. Gemini needs its own path since its API is different from both.
    """

    def __init__(self, model_name: str) -> None:
        import google.generativeai as genai
        self._model = genai.GenerativeModel(model_name)
        self.is_gemini = True      # sentinel checked in multihop._call()

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        response = self._model.generate_content(
            prompt,
            generation_config={"max_output_tokens": max_tokens, "temperature": 0.0},
        )
        return response.text.strip()