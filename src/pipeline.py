import time

from src import config
from src.chunking import chunk_corpus
from src.corpus import load_corpus
from src.guardrails import (
    ANSWERING_STATUSES,
    blended_confidence,
    is_retrieval_sufficient,
    requested_direct_identifiers,
)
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
        # Policy guard: direct identifiers are never returned, so refuse before
        # retrieval -- no chart text is read and nothing reaches the LLM.
        identifiers = requested_direct_identifiers(query)
        if identifiers:
            return QueryResponse(
                query=query,
                answer=(
                    "This service does not disclose direct patient identifiers. Ask about clinical "
                    "content (diagnoses, results, plans) or policy criteria instead."
                ),
                citations=[],
                tool_calls=[],
                confidence=0.0,
                status="refused_out_of_scope",
                missing_information=(
                    "Request for direct identifier(s) refused by policy before retrieval: "
                    + ", ".join(identifiers)
                    + "."
                ),
            )

        scored_chunks = self.vector_store.search(query, top_k=config.TOP_K)

        # Failure mode: empty/weak retrieval -> refuse without an LLM call.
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

        # Failure mode: LLM backend unavailable after retries.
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

        # confidence has one meaning everywhere: how well the retrieved context
        # supports the returned answer. A refusal returns no answer, so it is
        # 0.0 whether it was decided before the LLM or by the model. (The
        # model's own number on a refusal meant "I'm sure refusing is right",
        # which read as the opposite signal to a reviewer filtering on it.)
        if response.status.startswith("refused_"):
            response.confidence = 0.0
        elif response.status in ANSWERING_STATUSES:
            # Down-weight the model's self-report by how strongly the context
            # was actually retrieved, and scale partial answers down.
            top_score = scored_chunks[0][1]
            is_partial = response.status == "partially_answered"
            response.confidence = blended_confidence(top_score, response.confidence, is_partial)
        return response
