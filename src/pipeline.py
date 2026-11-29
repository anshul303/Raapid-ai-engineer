import time

from src import config
from src.chunking import chunk_corpus
from src.corpus import load_corpus
from src.guardrails import blended_confidence, is_retrieval_sufficient
from src.llm import LLMUnavailableError, generate
from src.retriever import VectorStore
from src.schema import QueryResponse, Usage


class RagPipeline:
    def __init__(self) -> None:
        documents = load_corpus()
        chunks = chunk_corpus(documents)
        self.vector_store = VectorStore()
        self.vector_store.build(chunks)

    def answer_query(self, query: str) -> QueryResponse:
        started = time.perf_counter()
        response = self._answer(query)
        if response.usage is None:
            response.usage = Usage(backend=config.resolve_provider(), model=config.active_model())
        response.usage.latency_ms = int((time.perf_counter() - started) * 1000)
        return response

    def _answer(self, query: str) -> QueryResponse:
        scored_chunks = self.vector_store.search(query, top_k=config.TOP_K)

        # Failure mode 1: empty/weak retrieval -> refuse without an LLM call.
        if not is_retrieval_sufficient(scored_chunks):
            return QueryResponse(
                query=query,
                answer="I don't have enough relevant information in the ingested documents to answer this.",
                citations=[],
                tool_calls=[],
                confidence=0.0,
                status="refused_insufficient_context",
                missing_information=(
                    "No chunk in the corpus scored above the minimum similarity threshold "
                    f"({config.MIN_SIMILARITY_THRESHOLD}) for this query."
                ),
            )

        # Failure mode 2: LLM backend unavailable after retries.
        try:
            response = generate(query, scored_chunks)
        except LLMUnavailableError as exc:
            return QueryResponse(
                query=query,
                answer="The answering service is temporarily unavailable.",
                citations=[],
                tool_calls=[],
                confidence=0.0,
                status="error_llm_unavailable",
                missing_information=str(exc),
            )

        # For grounded answers, down-weight the model's self-reported confidence
        # by how strongly the context was actually retrieved, so a model that is
        # confidently wrong about weakly-retrieved text can't produce a
        # misleadingly high score. Refusal/error statuses keep their own
        # confidence semantics (confidence that refusing was the right call).
        if response.status == "answered":
            top_score = scored_chunks[0][1]
            is_partial = bool((response.missing_information or "").strip())
            response.confidence = blended_confidence(top_score, response.confidence, is_partial)
        return response
