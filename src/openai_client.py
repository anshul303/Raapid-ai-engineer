"""Hosted generation backend: OpenAI Responses API (default model gpt-6-luna).

The agent loop is hand-written on purpose: every model turn is inspected, each
function_call is executed by our own code, and the final answer only counts
once it passes the gate in src/agent_core.finalize_submission.

Wire-format notes:
- Conversation state is kept client-side (store=False) and replayed each turn,
  so no chart text is persisted on the provider side. Reasoning items are
  replayed via include=["reasoning.encrypted_content"].
- The API requires a function_call_output for EVERY function_call in a turn
  before the next request, so every branch below answers every call.
- Tools use strict=True, so arguments are constrained to the declared JSON
  schema at decode time; we still parse + validate (defense in depth, and the
  only line of defense when output is truncated by max_output_tokens).
"""
import random
import time
from typing import Any, Dict, List, Tuple

import openai

from src import config
from src.agent_core import (
    MIXED_SUBMIT_REJECTION,
    PLAIN_TEXT_NUDGE,
    SUBMIT_TOOL,
    TOOL_SPECS,
    LLMUnavailableError,
    finalize_submission,
    invalid_output_response,
    run_domain_tool,
)
from src.chunking import Chunk
from src.prompts import build_user_message, get_system_prompt
from src.schema import QueryResponse, ToolInvocation, Usage

OPENAI_TOOLS = [
    {
        "type": "function",
        "name": spec["name"],
        "description": spec["description"],
        "parameters": spec["parameters"],
        "strict": True,
    }
    for spec in TOOL_SPECS
]

_RETRYABLE = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)
# Configuration problems: retrying won't help, but they're still "the LLM is
# unavailable" from the caller's point of view (503), not an internal crash.
_FATAL_CONFIG = (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError)


def _create_with_retries(client, **kwargs):
    last_exc = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            return client.responses.create(**kwargs)
        except _RETRYABLE as exc:
            last_exc = exc
            if attempt < config.LLM_MAX_RETRIES - 1:
                # Exponential backoff with jitter so concurrent workers that
                # hit the same rate limit don't retry in lockstep.
                time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
        except _FATAL_CONFIG as exc:
            raise LLMUnavailableError(f"OpenAI request rejected ({type(exc).__name__}): {exc}") from exc
    raise LLMUnavailableError(f"OpenAI API unavailable after {config.LLM_MAX_RETRIES} attempts: {last_exc}")


def _item_to_input(item: Any) -> Dict[str, Any]:
    # Replay output items (messages, reasoning, function_calls) as input.
    return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else dict(item)


def generate(query: str, scored_chunks: List[Tuple[Chunk, float]], client=None) -> QueryResponse:
    if client is None:
        if not config.OPENAI_API_KEY:
            raise LLMUnavailableError("OPENAI_API_KEY is not set")
        # max_retries=0: retries are owned by _create_with_retries, otherwise
        # the SDK's own retries multiply with ours (3 x 3 = 9 attempts).
        client = openai.OpenAI(
            api_key=config.OPENAI_API_KEY, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0
        )

    system_prompt = get_system_prompt()
    input_items: List[Dict[str, Any]] = [{"role": "user", "content": build_user_message(query, scored_chunks)}]
    tool_calls_made: List[ToolInvocation] = []
    usage = Usage(backend="openai", model=config.OPENAI_MODEL)
    repair_attempts = 0

    def _repair_or_give_up(reason: str):
        nonlocal repair_attempts
        repair_attempts += 1
        if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
            return invalid_output_response(query, reason, usage)
        return None

    for _turn in range(config.MAX_TOOL_TURNS):
        response = _create_with_retries(
            client,
            model=config.OPENAI_MODEL,
            instructions=system_prompt,
            input=input_items,
            tools=OPENAI_TOOLS,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            store=False,
            include=["reasoning.encrypted_content"],
        )
        usage.llm_calls += 1
        if getattr(response, "usage", None) is not None:
            usage.input_tokens += response.usage.input_tokens or 0
            usage.output_tokens += response.usage.output_tokens or 0

        output = list(response.output or [])
        input_items.extend(_item_to_input(item) for item in output)
        calls = [item for item in output if getattr(item, "type", None) == "function_call"]
        truncated = getattr(response, "status", None) == "incomplete"

        if not calls:
            # Failure mode: plain-text answer (or a turn cut off before any
            # tool call). Nudge instead of silently accepting unstructured text.
            reason = (
                "Response was truncated (max_output_tokens) before submit_answer."
                if truncated
                else "Model did not call submit_answer after repair attempts."
            )
            if (fallback := _repair_or_give_up(reason)) is not None:
                return fallback
            input_items.append({"role": "user", "content": PLAIN_TEXT_NUDGE})
            continue

        submit = next((c for c in calls if c.name == SUBMIT_TOOL), None)
        domain_calls = [c for c in calls if c.name != SUBMIT_TOOL]

        if submit is not None and not domain_calls:
            final, error = finalize_submission(submit.arguments, query, scored_chunks, tool_calls_made)
            if final is not None:
                final.usage = usage
                return final
            if (fallback := _repair_or_give_up(error)) is not None:
                return fallback
            input_items.append({"type": "function_call_output", "call_id": submit.call_id, "output": error})
            continue

        # Execute domain tools and feed results back. If the model also called
        # submit_answer in this same turn, that answer was written *before* it
        # saw these results, so it's rejected and must be resubmitted.
        for call in domain_calls:
            content, _is_error = run_domain_tool(call.name, call.arguments, tool_calls_made)
            input_items.append({"type": "function_call_output", "call_id": call.call_id, "output": content})
        if submit is not None:
            input_items.append(
                {"type": "function_call_output", "call_id": submit.call_id, "output": MIXED_SUBMIT_REJECTION}
            )

    return invalid_output_response(
        query, f"Exceeded MAX_TOOL_TURNS={config.MAX_TOOL_TURNS} without a final answer.", usage
    )
