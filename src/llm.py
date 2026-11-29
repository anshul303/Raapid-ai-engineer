"""Backend dispatcher. Selects the generation backend from config.LLM_PROVIDER
so the rest of the pipeline is provider-agnostic.
"""
from typing import List, Tuple

from src import config
from src.chunking import Chunk
from src.llm_client import LLMUnavailableError  # re-exported for the pipeline
from src.schema import QueryResponse

__all__ = ["generate", "LLMUnavailableError"]


def generate(query: str, scored_chunks: List[Tuple[Chunk, float]]) -> QueryResponse:
    provider = config.resolve_provider()
    if provider == "ollama":
        from src.ollama_client import generate as _generate
    elif provider == "anthropic":
        from src.llm_client import generate as _generate
    else:
        raise LLMUnavailableError(
            f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' "
            "(expected 'auto', 'ollama', or 'anthropic')"
        )
    return _generate(query, scored_chunks)
