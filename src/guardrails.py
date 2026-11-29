from typing import List, Tuple

from src import config
from src.chunking import Chunk


def is_retrieval_sufficient(scored_chunks: List[Tuple[Chunk, float]]) -> bool:
    """Empty-retrieval guardrail: if nothing clears the similarity floor, we
    refuse before ever calling the LLM. This is both a grounding guarantee
    (no chunks -> nothing to ground an answer in) and a cost/latency win
    (skips an LLM call entirely for clearly out-of-corpus queries).
    """
    if not scored_chunks:
        return False
    return scored_chunks[0][1] >= config.MIN_SIMILARITY_THRESHOLD


def blended_confidence(retrieval_score: float, model_confidence: float) -> float:
    """Combine retrieval strength with the model's self-reported confidence so
    a model that's confidently wrong about weakly-retrieved context doesn't
    produce a misleadingly high confidence score.
    """
    retrieval_component = min(retrieval_score / max(config.MIN_SIMILARITY_THRESHOLD * 3, 1e-6), 1.0)
    blended = 0.5 * retrieval_component + 0.5 * model_confidence
    return round(max(0.0, min(blended, 1.0)), 3)
