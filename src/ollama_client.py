"""Local generation backend using Ollama (no API key required).

Mirrors the OpenAI backend in src/openai_client.py: same tool registry, same
`submit_answer` contract, same final-answer gate (src/agent_core). Only the
wire format differs (Ollama chat messages with role="tool" results).
Note Ollama does not enforce the tool JSON schema at decode time, so the
parse/validate/verify gate is the *only* structural guarantee here.
"""
import time
from typing import List, Tuple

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

OLLAMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        },
    }
    for spec in TOOL_SPECS
]


def _chat_with_retries(client, **kwargs):
    import httpx

    last_exc = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            return client.chat(**kwargs)
        except (httpx.ConnectError, httpx.TimeoutException, ConnectionError) as exc:
            last_exc = exc
            if attempt < config.LLM_MAX_RETRIES - 1:
                time.sleep(min(2**attempt, 8))
        except Exception as exc:  # ollama ResponseError (model not found etc.)
            # Not worth retrying, but surfaced as LLMUnavailable, not a crash.
            last_exc = exc
            break
    raise LLMUnavailableError(f"Ollama unavailable after retries: {last_exc}")


def generate(query: str, scored_chunks: List[Tuple[Chunk, float]], client=None) -> QueryResponse:
    if client is None:
        import ollama

        client = ollama.Client(host=config.OLLAMA_HOST)

    messages = [
        {"role": "system", "content": get_system_prompt()},
        {"role": "user", "content": build_user_message(query, scored_chunks)},
    ]
    tool_calls_made: List[ToolInvocation] = []
    usage = Usage(backend="ollama", model=config.OLLAMA_MODEL)
    repair_attempts = 0

    for _turn in range(config.MAX_TOOL_TURNS):
        response = _chat_with_retries(client, model=config.OLLAMA_MODEL, messages=messages, tools=OLLAMA_TOOLS)
        usage.llm_calls += 1
        usage.input_tokens += getattr(response, "prompt_eval_count", None) or 0
        usage.output_tokens += getattr(response, "eval_count", None) or 0

        message = response.message
        tool_calls = list(message.tool_calls or [])

        assistant_msg = {"role": "assistant", "content": message.content or ""}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {"function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tool_calls
            ]
        messages.append(assistant_msg)

        if not tool_calls:
            repair_attempts += 1
            if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
                return invalid_output_response(query, "Model did not call submit_answer after repair attempts.", usage)
            messages.append({"role": "user", "content": PLAIN_TEXT_NUDGE})
            continue

        submit = next((tc for tc in tool_calls if tc.function.name == SUBMIT_TOOL), None)
        domain_calls = [tc for tc in tool_calls if tc.function.name != SUBMIT_TOOL]

        if submit is not None and not domain_calls:
            final, error = finalize_submission(submit.function.arguments, query, scored_chunks, tool_calls_made)
            if final is not None:
                final.usage = usage
                return final
            repair_attempts += 1
            if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
                return invalid_output_response(query, error, usage)
            messages.append({"role": "tool", "tool_name": SUBMIT_TOOL, "content": error})
            continue

        for tc in domain_calls:
            content, _is_error = run_domain_tool(tc.function.name, tc.function.arguments, tool_calls_made)
            messages.append({"role": "tool", "tool_name": tc.function.name, "content": content})
        if submit is not None:
            messages.append({"role": "tool", "tool_name": SUBMIT_TOOL, "content": MIXED_SUBMIT_REJECTION})

    return invalid_output_response(
        query, f"Exceeded MAX_TOOL_TURNS={config.MAX_TOOL_TURNS} without a final answer.", usage
    )
