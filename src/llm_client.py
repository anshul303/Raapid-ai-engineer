import json
import time
from typing import List, Tuple

import anthropic
from pydantic import ValidationError

from src import config
from src.chunking import Chunk
from src.prompts import SYSTEM_PROMPT_V2, build_user_message
from src.schema import SUBMIT_ANSWER_INPUT_SCHEMA, QueryResponse, ToolInvocation
from src.tools import ToolError, calculator, eligibility_check, icd10_lookup


class LLMUnavailableError(Exception):
    """Raised when the LLM API is unreachable/rate-limited after retries.

    Deliberately distinct from ToolError/ValidationError so the pipeline can
    map it to a specific error_llm_unavailable status instead of a generic 500.
    """


TOOLS = [
    {
        "name": "icd10_lookup",
        "description": "Look up the ICD-10-CM code for a clinical condition as documented in the chart.",
        "input_schema": {
            "type": "object",
            "properties": {"condition": {"type": "string", "description": "Condition name, as documented"}},
            "required": ["condition"],
        },
    },
    {
        "name": "eligibility_check",
        "description": "Check a member's payer eligibility status.",
        "input_schema": {
            "type": "object",
            "properties": {
                "payer": {"type": "string"},
                "member_id": {"type": "string"},
            },
            "required": ["payer", "member_id"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression (dose changes, percentages, date math).",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit your final structured answer. Must be called exactly once, as the last step.",
        "input_schema": SUBMIT_ANSWER_INPUT_SCHEMA,
    },
]

_DOMAIN_TOOL_FNS = {
    "icd10_lookup": lambda i: icd10_lookup(i["condition"]),
    "eligibility_check": lambda i: eligibility_check(i["payer"], i["member_id"]),
    "calculator": lambda i: calculator(i["expression"]),
}


def _call_with_retries(client: anthropic.Anthropic, **kwargs):
    last_exc = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            return client.messages.create(**kwargs)
        except (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            last_exc = exc
            time.sleep(min(2**attempt, 8))
    raise LLMUnavailableError(f"Anthropic API unavailable after {config.LLM_MAX_RETRIES} attempts: {last_exc}")


def generate(query: str, scored_chunks: List[Tuple[Chunk, float]], client=None) -> QueryResponse:
    if client is None:
        if not config.ANTHROPIC_API_KEY:
            raise LLMUnavailableError("ANTHROPIC_API_KEY is not set")
        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    user_message = build_user_message(query, scored_chunks)
    messages = [{"role": "user", "content": user_message}]
    tool_calls_made: List[ToolInvocation] = []
    repair_attempts = 0

    for _turn in range(config.MAX_TOOL_TURNS):
        response = _call_with_retries(
            client,
            model=config.ANTHROPIC_MODEL,
            system=SYSTEM_PROMPT_V2,
            tools=TOOLS,
            messages=messages,
            max_tokens=1024,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
        if not tool_use_blocks:
            # Failure mode: model answered in plain text instead of calling
            # submit_answer. Nudge it once instead of silently accepting
            # unstructured output.
            repair_attempts += 1
            if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
                return _invalid_output_response(query, "Model did not call submit_answer after repair attempts.")
            messages.append(
                {
                    "role": "user",
                    "content": "You must call the submit_answer tool with your final structured response. "
                    "Do not respond in plain text.",
                }
            )
            continue

        submit_block = next((b for b in tool_use_blocks if b.name == "submit_answer"), None)
        if submit_block is not None:
            try:
                payload = dict(submit_block.input)
                payload["query"] = query
                payload["tool_calls"] = [tc.model_dump() for tc in tool_calls_made]
                return QueryResponse.model_validate(payload)
            except ValidationError as exc:
                repair_attempts += 1
                if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
                    return _invalid_output_response(query, f"submit_answer failed schema validation: {exc}")
                # The API requires a tool_result for EVERY tool_use in the turn.
                # If the model mixed domain tool calls with submit_answer, give
                # the siblings a benign stub so the next call isn't rejected.
                repair_blocks = []
                for block in tool_use_blocks:
                    if block.id == submit_block.id:
                        repair_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": f"Your submit_answer input failed validation: {exc}. "
                                "Call submit_answer again with corrected input.",
                                "is_error": True,
                            }
                        )
                    else:
                        repair_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": "Skipped: resubmit the final answer first.",
                            }
                        )
                messages.append({"role": "user", "content": repair_blocks})
                continue

        # Execute domain tool calls and feed results back.
        tool_result_blocks = []
        for block in tool_use_blocks:
            fn = _DOMAIN_TOOL_FNS.get(block.name)
            if fn is None:
                tool_result_blocks.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": f"Unknown tool {block.name}", "is_error": True}
                )
                continue
            try:
                output = fn(block.input)
                tool_calls_made.append(ToolInvocation(tool_name=block.name, input=block.input, output=output))
                tool_result_blocks.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)}
                )
            except ToolError as exc:
                # Tool timeout / invalid input: fed back as an error tool_result
                # so the model can adapt (e.g. note the data as unavailable)
                # instead of the whole request crashing.
                tool_calls_made.append(
                    ToolInvocation(tool_name=block.name, input=block.input, output={"error": str(exc)})
                )
                tool_result_blocks.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": str(exc), "is_error": True}
                )
        messages.append({"role": "user", "content": tool_result_blocks})

    return _invalid_output_response(query, f"Exceeded MAX_TOOL_TURNS={config.MAX_TOOL_TURNS} without a final answer.")


def _invalid_output_response(query: str, reason: str) -> QueryResponse:
    return QueryResponse(
        query=query,
        answer="Unable to produce a validated response.",
        citations=[],
        tool_calls=[],
        confidence=0.0,
        status="error_invalid_output",
        missing_information=reason,
    )
