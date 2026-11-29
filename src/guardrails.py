import re
from typing import List, Tuple

from src import config
from src.chunking import Chunk
from src.schema import QueryResponse


def is_retrieval_sufficient(scored_chunks: List[Tuple[Chunk, float]]) -> bool:
    """Empty-retrieval guardrail: if nothing clears the similarity floor, we
    refuse before ever calling the LLM. This is both a grounding guarantee
    (no chunks -> nothing to ground an answer in) and a cost/latency win
    (skips an LLM call entirely for clearly out-of-corpus queries).
    """
    if not scored_chunks:
        return False
    return scored_chunks[0][1] >= config.MIN_SIMILARITY_THRESHOLD


# Inline citation marker in the answer text, e.g. [clinical_note_patient_005::0]
_INLINE_MARKER = re.compile(r"\[([A-Za-z0-9_\-]+::\d+)\]")


def _normalize(text: str) -> str:
    # Tolerate whitespace/quote-style/case differences, nothing more: the quote
    # must still be the chunk's own words in the chunk's own order.
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.strip().strip("\"'").rstrip(".")
    return re.sub(r"\s+", " ", text).lower()


def verify_citations(response: QueryResponse, scored_chunks: List[Tuple[Chunk, float]]) -> List[str]:
    """Post-generation grounding check. Returns a list of problems (empty = OK).

    Prompting the model to cite is not the same as the citations being real.
    This checks, deterministically, that each citation (a) names a chunk the
    model was actually shown, (b) attributes it to the right document, and
    (c) quotes text that really appears in that chunk. It also enforces the
    status/citation contract: an "answered" response must cite (an uncited
    answer is indistinguishable from a parametric-knowledge answer) and must
    carry inline [chunk_id] markers that name retrieved chunks; a refusal must
    carry no citations, so "has citations" always means "is supported".
    """
    shown = {chunk.chunk_id: chunk for chunk, _score in scored_chunks}
    problems: List[str] = []

    if response.status == "answered":
        if not response.citations:
            problems.append('status is "answered" but no citations were provided')
        inline = _INLINE_MARKER.findall(response.answer)
        if not inline:
            problems.append("answer text has no inline [chunk_id] citation markers")
        for marker in inline:
            if marker not in shown:
                problems.append(f"inline marker [{marker}] does not name a retrieved chunk")
    elif response.citations:
        problems.append(
            f'status is "{response.status}" but citations were provided; a refusal must have an empty '
            "citations list (explain what was found in missing_information instead)"
        )

    for i, cit in enumerate(response.citations):
        chunk = shown.get(cit.chunk_id)
        if chunk is None:
            problems.append(f"citation {i}: chunk_id '{cit.chunk_id}' was not in the retrieved context")
            continue
        if cit.document_id != chunk.document_id:
            problems.append(
                f"citation {i}: chunk '{cit.chunk_id}' belongs to document '{chunk.document_id}', "
                f"not '{cit.document_id}'"
            )
        quote = _normalize(cit.quote)
        if not quote:
            problems.append(f"citation {i}: quote is empty")
        elif quote not in _normalize(chunk.text):
            problems.append(f"citation {i}: quote is not a verbatim excerpt of chunk '{cit.chunk_id}'")
    return problems


def blended_confidence(retrieval_score: float, model_confidence: float, is_partial: bool = False) -> float:
    """Combine retrieval strength with the model's self-reported confidence so
    a model that's confidently wrong about weakly-retrieved context doesn't
    produce a misleadingly high confidence score.

    A partial answer (status "answered" but missing_information names a gap)
    is capped: in the first gpt-6-luna eval the model self-reported ~0.95 on
    an answer whose own missing_information said the policy criteria could
    not be fully confirmed. The model's number ignored its own caveat.
    """
    retrieval_component = min(retrieval_score / max(config.MIN_SIMILARITY_THRESHOLD * 3, 1e-6), 1.0)
    blended = 0.5 * retrieval_component + 0.5 * model_confidence
    if is_partial:
        blended = min(blended, config.PARTIAL_ANSWER_CONFIDENCE_CAP)
    return round(max(0.0, min(blended, 1.0)), 3)
