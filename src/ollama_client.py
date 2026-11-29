"""Local generation backend using Ollama (no API key required).

Mirrors the Anthropic backend in src/llm_client.py: same tool-calling agent
loop, same `submit_answer` structured-output contract, same schema
validation + repair path and failure-mode fallbacks. Only the wire format
differs (Ollama/OpenAI-style tool calls vs Anthropic content blocks).
"""
import json
import time
from typing import List, Tuple

from pydantic import ValidationError

from src import config
from src.chunking import Chunk
from src.llm_client import (
    LLMUnavailableError,
    _DOMAIN_TOOL_FNS,
    _invalid_output_response,
)
from src.prompts import SYSTEM_PROMPT_V2, build_user_message
from src.schema import QueryResponse, ToolInvocation
from src.tools import ToolError


def _fn(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


OLLAMA_TOOLS = [
    _fn("icd10_lookup", "Look up the ICD-10-CM code for a clinical condition as documented in the chart.",
        {"condition": {"type": "string", "description": "Condition name, as documented"}}, ["condition"]),
    _fn("eligibility_check", "Check a member's payer eligibility status.",
        {"payer": {"type": "string"}, "member_id": {"type": "string"}}, ["payer", "member_id"]),
    _fn("calculator", "Evaluate a basic arithmetic expression (dose changes, percentages, date math).",
        {"expression": {"type": "string"}}, ["expression"]),
    _fn("submit_answer",
        "Submit your final structured answer. Must be called exactly once, as the last step.",
        {
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "document_id": {"type": "string"},
                        "document_title": {"type": "string"},
                        "quote": {"type": "string"},
                    },
                    "required": ["chunk_id", "document_id", "document_title", "quote"],
                },
            },
            "confidence": {"type": "number"},
            "status": {
                "type": "string",
                "enum": ["answered", "refused_insufficient_context", "refused_out_of_scope"],
            },
            "missing_information": {"type": "string"},
        },
        ["answer", "confidence", "status"]),
]


def _chat_with_retries(client, **kwargs):
    import httpx

    last_exc = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            return client.chat(**kwargs)
        except (httpx.ConnectError, httpx.TimeoutException, ConnectionError) as exc:
            last_exc = exc
            time.sleep(min(2**attempt, 8))
        except Exception as exc:  # ollama ResponseError etc.
            # A model-not-found / server-down error isn't worth retrying many
            # times, but we surface it as LLMUnavailable rather than a crash.
            last_exc = exc
            break
    raise LLMUnavailableError(f"Ollama unavailable after retries: {last_exc}")


def _args_to_dict(arguments):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return {}
    return dict(arguments)


def generate(query: str, scored_chunks: List[Tuple[Chunk, float]], client=None) -> QueryResponse:
    if client is None:
        import ollama

        client = ollama.Client(host=config.OLLAMA_HOST)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": build_user_message(query, scored_chunks)},
    ]
    tool_calls_made: List[ToolInvocation] = []
    repair_attempts = 0

    for _turn in range(config.MAX_TOOL_TURNS):
        response = _chat_with_retries(
            client, model=config.OLLAMA_MODEL, messages=messages, tools=OLLAMA_TOOLS
        )
        message = response.message
        tool_calls = list(message.tool_calls or [])

        # Append the assistant turn (preserve tool_calls for the protocol).
        assistant_msg = {"role": "assistant", "content": message.content or ""}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        if not tool_calls:
            # Model answered in plain text instead of calling submit_answer.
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

        submit_call = next((tc for tc in tool_calls if tc.function.name == "submit_answer"), None)
        if submit_call is not None:
            try:
                payload = _args_to_dict(submit_call.function.arguments)
                payload["query"] = query
                payload["tool_calls"] = [tc.model_dump() for tc in tool_calls_made]
                return QueryResponse.model_validate(payload)
            except ValidationError as exc:
                repair_attempts += 1
                if repair_attempts > config.MAX_REPAIR_ATTEMPTS:
                    return _invalid_output_response(query, f"submit_answer failed schema validation: {exc}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": "submit_answer",
                        "content": f"Your submit_answer input failed validation: {exc}. "
                        "Call submit_answer again with corrected input.",
                    }
                )
                continue

        # Execute domain tool calls and feed results back.
        for tc in tool_calls:
            name = tc.function.name
            args = _args_to_dict(tc.function.arguments)
            fn = _DOMAIN_TOOL_FNS.get(name)
            if fn is None:
                messages.append({"role": "tool", "tool_name": name, "content": f"Unknown tool {name}"})
                continue
            try:
                output = fn(args)
                tool_calls_made.append(ToolInvocation(tool_name=name, input=args, output=output))
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(output)})
            except ToolError as exc:
                # Tool timeout / invalid input: fed back as an error result so
                # the model can adapt instead of the request crashing.
                tool_calls_made.append(ToolInvocation(tool_name=name, input=args, output={"error": str(exc)}))
                messages.append({"role": "tool", "tool_name": name, "content": f"ERROR: {exc}"})

    return _invalid_output_response(query, f"Exceeded MAX_TOOL_TURNS={config.MAX_TOOL_TURNS} without a final answer.")
