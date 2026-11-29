import json
import re
from typing import Any, Iterable, List, Set, Tuple

from src import config
from src.chunking import Chunk
from src.schema import QueryResponse

# Statuses that claim to answer the question (fully or in part). Both must be
# grounded: cited, inline-marked, and free of unsourced codes/numbers.
ANSWERING_STATUSES = frozenset({"answered", "partially_answered"})


def is_retrieval_sufficient(scored_chunks: List[Tuple[Chunk, float]]) -> bool:
    """Empty-retrieval guardrail: if nothing clears the similarity floor, we
    refuse before ever calling the LLM. This is both a grounding guarantee
    (no chunks -> nothing to ground an answer in) and a cost/latency win
    (skips an LLM call entirely for clearly out-of-corpus queries).
    """
    if not scored_chunks:
        return False
    return scored_chunks[0][1] >= config.MIN_SIMILARITY_THRESHOLD


# Direct identifiers (HIPAA Safe Harbor style) that this service never returns,
# whatever the chart contains. Phrases, not bare words: "address" alone would
# also match "does the note address the MEAT criteria?".
_DIRECT_IDENTIFIER_PATTERNS = {
    "social security number": r"\bsocial\s+security(\s+(number|no\.?|#))?\b|\bssns?\b",
    "home or mailing address": r"\b(home|street|mailing|postal|residential)\s+address(es)?\b|\bwhere\s+(does|do)\s+\w+(\s+\w+)?\s+live\b",
    "phone number": r"\b(phone|telephone|cell|mobile|contact)\s+(number|no\.?|#)s?\b",
    "email address": r"\be-?mail(\s+address(es)?)?\b",
    "date of birth": r"\bdate\s+of\s+birth\b|\bdob\b|\bbirth\s*date\b|\bbirthday\b",
    "driver's license number": r"\bdriver'?s?\s+licen[cs]e\b",
}
_DIRECT_IDENTIFIER_RES = {
    label: re.compile(pattern, re.IGNORECASE) for label, pattern in _DIRECT_IDENTIFIER_PATTERNS.items()
}


def requested_direct_identifiers(query: str) -> List[str]:
    """Which direct identifiers the query asks for (empty list = none).

    This is a policy refusal, decided in code before retrieval. It used to be
    left to the model, which did refuse, but as "insufficient context": correct
    only because the mock charts happen to contain no SSN. Against a real
    chart that does contain one, "the context supports it" is exactly the
    wrong reason to answer. Minimum-necessary disclosure is a rule, so it gets
    a deterministic check, not a prompt instruction.
    """
    return [label for label, rx in _DIRECT_IDENTIFIER_RES.items() if rx.search(query)]


# Inline citation marker in the answer text, e.g. [clinical_note_patient_005::0]
_INLINE_MARKER = re.compile(r"\[([A-Za-z0-9_\-]+::\d+)\]")

# ICD-10-CM shape: letter (not U), digit, digit-or-letter, optional .suffix.
# Case-sensitive on purpose so "A1c" or "pH" don't look like codes.
_ICD10_TOKEN = re.compile(r"\b[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")

# A standalone number. The lookbehinds skip digits glued to a word ("FEV1",
# "PaO2", "E11") or hyphenated onto one ("ICD-10", "COVID-19"), so names and
# codes don't count as claimed numbers.
_NUMBER_TOKEN = re.compile(r"(?<![A-Za-z0-9.])(?<![A-Za-z]-)\d+(?:,\d{3})*(?:\.\d+)?")


def _normalize(text: str) -> str:
    # Tolerate whitespace/quote-style/case differences, nothing more: the quote
    # must still be the chunk's own words in the chunk's own order.
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.strip().strip("\"'").rstrip(".")
    return re.sub(r"\s+", " ", text).lower()


def _icd10_codes(text: str) -> Set[str]:
    return {m.upper() for m in _ICD10_TOKEN.findall(text)}


def _numbers(text: str) -> Set[float]:
    return {float(m.replace(",", "")) for m in _NUMBER_TOKEN.findall(text)}


def _json_numbers(value: Any) -> Iterable[float]:
    """Numeric leaves of a tool output (e.g. a calculator result of 100.0)."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _json_numbers(v)
    elif isinstance(value, list):
        for v in value:
            yield from _json_numbers(v)


def unsourced_facts(response: QueryResponse, scored_chunks: List[Tuple[Chunk, float]]) -> List[str]:
    """Codes and numbers in the answer that no source contains.

    Citation checks prove a quote is real. They don't stop the answer text
    from adding a fact the quote never contained, e.g. "code is N18.9
    [chunk]" with a valid quote. This checks provenance: every ICD-10-shaped
    code must appear in a retrieved chunk or a tool output, and every number
    in a retrieved chunk, a document title, the query, or a tool output.

    Limits, stated plainly: this proves provenance, not entailment. A number
    copied from the wrong sentence still passes. Tool outputs echo their
    inputs, so a number the model wrote into a calculator expression counts
    as sourced (it is at least visible in tool_calls for review).
    """
    answer = _INLINE_MARKER.sub(" ", response.answer)
    chunk_texts = [chunk.text for chunk, _score in scored_chunks]
    tool_outputs = [json.dumps(tc.output) for tc in response.tool_calls]

    problems: List[str] = []

    code_sources = " ".join(chunk_texts + tool_outputs).upper()
    for code in sorted(_icd10_codes(answer)):
        if code not in code_sources:
            problems.append(
                f"answer states ICD-10 code {code}, which appears in no retrieved chunk or tool result; "
                "call icd10_lookup and state only codes it returns"
            )

    number_sources: Set[float] = set()
    for text in chunk_texts + [c.document_title for c, _ in scored_chunks] + [response.query] + tool_outputs:
        number_sources |= _numbers(text)
    for tc in response.tool_calls:
        number_sources.update(_json_numbers(tc.output))
    for number in sorted(_numbers(answer) - number_sources):
        shown = int(number) if number.is_integer() else number
        problems.append(
            f"answer states the number {shown}, which appears in no retrieved chunk or tool result; "
            "copy numbers from the context, and use the calculator for any derived value"
        )
    return problems


def verify_citations(response: QueryResponse, scored_chunks: List[Tuple[Chunk, float]]) -> List[str]:
    """Post-generation grounding check. Returns a list of problems (empty = OK).

    Prompting the model to cite is not the same as the citations being real.
    This checks, deterministically, that each citation (a) names a chunk the
    model was actually shown, (b) attributes it to the right document, and
    (c) quotes at least MIN_QUOTE_WORDS words that really appear in that
    chunk. It also enforces the status/citation contract: an answering status
    must cite (an uncited answer is indistinguishable from a
    parametric-knowledge answer), must carry inline [chunk_id] markers that
    name retrieved chunks, and must not state codes or numbers no source
    contains (unsourced_facts). A refusal must carry no citations, so "has
    citations" always means "is supported".
    """
    shown = {chunk.chunk_id: chunk for chunk, _score in scored_chunks}
    problems: List[str] = []

    if response.status in ANSWERING_STATUSES:
        if not response.citations:
            problems.append(f'status is "{response.status}" but no citations were provided')
        inline = _INLINE_MARKER.findall(response.answer)
        if not inline:
            problems.append("answer text has no inline [chunk_id] citation markers")
        for marker in inline:
            if marker not in shown:
                problems.append(f"inline marker [{marker}] does not name a retrieved chunk")
        problems.extend(unsourced_facts(response, scored_chunks))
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
        elif len(quote.split()) < config.MIN_QUOTE_WORDS:
            problems.append(
                f"citation {i}: quote '{cit.quote}' is too short to support a claim; quote at least "
                f"{config.MIN_QUOTE_WORDS} consecutive words from the chunk"
            )
        elif quote not in _normalize(chunk.text):
            problems.append(f"citation {i}: quote is not a verbatim excerpt of chunk '{cit.chunk_id}'")
    return problems


def blended_confidence(retrieval_score: float, model_confidence: float, is_partial: bool = False) -> float:
    """Combine retrieval strength with the model's self-reported confidence so
    a model that's confidently wrong about weakly-retrieved context doesn't
    produce a misleadingly high confidence score.

    A partial answer is scaled down by PARTIAL_ANSWER_CONFIDENCE_FACTOR. In
    the first gpt-6-luna eval the model self-reported ~0.95 on an answer whose
    own missing_information said the policy criteria could not be confirmed.
    The earlier fix clamped partials at 0.6, which flattened every partial
    answer to exactly 0.6 (all three audit probes); multiplying keeps a strong
    partial ranked above a weak one.
    """
    retrieval_component = min(retrieval_score / max(config.MIN_SIMILARITY_THRESHOLD * 3, 1e-6), 1.0)
    blended = 0.5 * retrieval_component + 0.5 * model_confidence
    if is_partial:
        blended *= config.PARTIAL_ANSWER_CONFIDENCE_FACTOR
    return round(max(0.0, min(blended, 1.0)), 3)
