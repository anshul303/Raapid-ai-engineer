"""Provider-agnostic pieces of the tool-calling agent loop.

Each backend (src/openai_client.py, src/ollama_client.py) owns only its wire
format. Everything that decides *whether an answer is acceptable* lives here so
the two backends can't drift apart: the tool registry, tool execution, and the
final-answer gate (parse -> schema validation -> citation verification).
"""
import json
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from src.chunking import Chunk
from src.guardrails import verify_citations
from src.schema import SUBMIT_ANSWER_INPUT_SCHEMA, QueryResponse, ToolInvocation, Usage
from src.tools import ToolError, calculator, call_with_timeout, eligibility_check, icd10_lookup


class LLMUnavailableError(Exception):
    """Raised when the LLM backend is unreachable/rate-limited after retries,
    or misconfigured (bad key, unknown model).

    Deliberately distinct from ToolError/ValidationError so the pipeline can
    map it to a specific error_llm_unavailable status instead of a generic 500.
    """


def _obj(properties: Dict[str, Any]) -> Dict[str, Any]:
    # Strict-mode JSON schema: every property required, no extra keys.
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# Single source of truth for tool definitions; each backend adapts the shape.
TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "icd10_lookup",
        "description": "Look up the ICD-10-CM code for a clinical condition as documented in the chart.",
        "parameters": _obj({"condition": {"type": "string", "description": "Condition name, as documented"}}),
    },
    {
        "name": "eligibility_check",
        "description": "Check a member's payer eligibility status.",
        "parameters": _obj({"payer": {"type": "string"}, "member_id": {"type": "string"}}),
    },
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression (dose changes, percentages, date math).",
        "parameters": _obj({"expression": {"type": "string"}}),
    },
    {
        "name": "submit_answer",
        "description": "Submit your final structured answer. Must be called exactly once, as the last step, "
        "on its own (not in the same turn as other tool calls).",
        "parameters": SUBMIT_ANSWER_INPUT_SCHEMA,
    },
]

SUBMIT_TOOL = "submit_answer"

_DOMAIN_TOOL_FNS = {
    "icd10_lookup": lambda a: icd10_lookup(a["condition"]),
    "eligibility_check": lambda a: eligibility_check(a["payer"], a["member_id"]),
    "calculator": lambda a: calculator(a["expression"]),
}

PLAIN_TEXT_NUDGE = (
    "You must call the submit_answer tool with your final structured response. Do not respond in plain text."
)
MIXED_SUBMIT_REJECTION = (
    "Rejected: submit_answer was called in the same turn as other tools, before their results were "
    "available. Review the tool results above, then call submit_answer again on its own."
)


def parse_arguments(raw: Any) -> Dict[str, Any]:
    """Tool arguments arrive as a JSON string (OpenAI) or a dict (Ollama).

    Raises ValueError on malformed/partial JSON -- e.g. a call truncated by
    max_output_tokens -- so callers route it into the repair path.
    """
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"arguments are not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(parsed, dict):
        raise ValueError("arguments must be a JSON object")
    return parsed


def run_domain_tool(name: str, raw_args: Any, tool_calls_made: List[ToolInvocation]) -> Tuple[str, bool]:
    """Execute one domain tool call. Returns (content_for_model, is_error).

    Every failure -- unknown tool, malformed or missing arguments, tool
    timeout -- becomes an error result the model can adapt to, never an
    exception that takes down the request.
    """
    fn = _DOMAIN_TOOL_FNS.get(name)
    if fn is None:
        return f"ERROR: unknown tool '{name}'", True
    try:
        args = parse_arguments(raw_args)
    except ValueError as exc:
        tool_calls_made.append(ToolInvocation(tool_name=name, input={}, output={"error": str(exc)}))
        return f"ERROR: {exc}", True
    try:
        output = call_with_timeout(fn, args)
    except (KeyError, TypeError, AttributeError) as exc:
        err = f"invalid arguments for {name}: {exc!r}"
        tool_calls_made.append(ToolInvocation(tool_name=name, input=args, output={"error": err}))
        return f"ERROR: {err}", True
    except ToolError as exc:
        tool_calls_made.append(ToolInvocation(tool_name=name, input=args, output={"error": str(exc)}))
        return f"ERROR: {exc}", True
    tool_calls_made.append(ToolInvocation(tool_name=name, input=args, output=output))
    return json.dumps(output), False


_EMPTY_MISSING_INFO = {"", "none", "n/a", "na", "null"}


def normalize_missing_information(value: Any) -> Optional[str]:
    """Placeholder strings ("N/A", "None") mean "nothing missing". Left as-is
    they would mark a complete answer as partial."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _EMPTY_MISSING_INFO else text


def finalize_submission(
    raw_args: Any,
    query: str,
    scored_chunks: List[Tuple[Chunk, float]],
    tool_calls_made: List[ToolInvocation],
) -> Tuple[Optional[QueryResponse], Optional[str]]:
    """The final-answer gate. Returns (response, None) if acceptable, else
    (None, error_message_to_feed_back_to_the_model).

    Three layers, in order:
      1. parse    -- the arguments are actually JSON (catches truncation)
      2. schema   -- Pydantic QueryResponse (types, enums, ranges), after
                     normalizing missing_information and the partial status
      3. grounding -- every citation points at a chunk the model was shown
                      and quotes it verbatim; an answering status must cite
                      and state no code/number that no source contains.
    """
    try:
        payload = parse_arguments(raw_args)
    except ValueError as exc:
        return None, f"Your submit_answer call could not be parsed: {exc}. Call submit_answer again."

    payload["query"] = query
    payload["tool_calls"] = [tc.model_dump() for tc in tool_calls_made]
    payload.pop("usage", None)

    payload["missing_information"] = normalize_missing_information(payload.get("missing_information"))
    if payload.get("status") == "answered" and payload["missing_information"] is not None:
        # An answer that names its own gap is a partial answer, whatever label
        # the model picked. Decided here in code, not by asking the model to
        # relabel it: deterministic, and no extra LLM round-trip.
        payload["status"] = "partially_answered"
    elif payload.get("status") == "partially_answered" and payload["missing_information"] is None:
        return None, (
            "Your submit_answer input failed validation: partially_answered must name the gap in "
            "missing_information. Call submit_answer again, either naming what is missing or using "
            '"answered" if nothing is.'
        )
    try:
        response = QueryResponse.model_validate(payload)
    except ValidationError as exc:
        return None, f"Your submit_answer input failed validation: {exc}. Call submit_answer again with corrected input."

    problems = verify_citations(response, scored_chunks)
    if problems:
        return None, (
            "Your submit_answer citations failed grounding verification:\n- "
            + "\n- ".join(problems)
            + "\nCite only chunk_ids shown in the retrieved context, with quotes copied verbatim from that chunk. "
            "If the context does not support the answer, use a refusal status instead."
        )
    return response, None


def invalid_output_response(query: str, reason: str, usage: Optional[Usage] = None) -> QueryResponse:
    return QueryResponse(
        query=query,
        answer="Unable to produce a validated response.",
        citations=[],
        tool_calls=[],
        confidence=0.0,
        status="error_invalid_output",
        missing_information=reason,
        usage=usage,
    )
