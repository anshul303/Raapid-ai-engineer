from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str = Field(description="ID of the retrieved chunk this claim is grounded in")
    document_id: str = Field(description="ID of the source document")
    document_title: str
    quote: str = Field(description="Short verbatim excerpt from the chunk supporting the answer")


class ToolInvocation(BaseModel):
    tool_name: str
    input: dict
    output: dict


class Usage(BaseModel):
    """Measured cost/latency for one query, so the cost note in
    ARCHITECTURE.md / TASK2.md is backed by real numbers, not estimates."""

    backend: str
    model: str
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: Optional[int] = None


# NOTE: this Literal is the schema's guardrail surface. "answered" is the only
# status that should be trusted as a complete grounded clinical/policy answer by
# a downstream consumer. "partially_answered" is grounded but incomplete: the
# gap is named in missing_information and a human should review it. Every other
# value is a distinct, explicit failure mode rather than an exception bubbling
# up as free text.
Status = Literal[
    "answered",
    "partially_answered",
    "refused_insufficient_context",
    "refused_out_of_scope",
    "error_invalid_output",
    "error_llm_unavailable",
]


class QueryResponse(BaseModel):
    query: str
    answer: str = Field(
        min_length=1, description="Final answer text, or an explanation of why the query was refused"
    )
    citations: List[Citation] = Field(default_factory=list)
    tool_calls: List[ToolInvocation] = Field(default_factory=list)
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well the retrieved context supports the returned answer (0-1). Always 0.0 for "
            "refusals and errors: there is no answer to support."
        ),
    )
    status: Status
    missing_information: Optional[str] = Field(
        default=None,
        description="What additional information/context would be needed to answer confidently, if applicable",
    )
    usage: Optional[Usage] = None


# JSON schema handed to the LLM as the parameters of the `submit_answer` tool.
# Written for OpenAI strict mode: every key is required and no extra keys are
# allowed, so "optional" fields are expressed as nullable (missing_information)
# or as a possibly-empty array (citations) -- a refusal sends [] rather than
# being forced to fabricate a citation. Pydantic re-validates the result anyway
# (defense in depth: the Ollama backend does not enforce this schema).
SUBMIT_ANSWER_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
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
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "status": {
            "type": "string",
            "enum": [
                "answered",
                "partially_answered",
                "refused_insufficient_context",
                "refused_out_of_scope",
            ],
        },
        "missing_information": {"type": ["string", "null"]},
    },
    "required": ["answer", "citations", "confidence", "status", "missing_information"],
    "additionalProperties": False,
}
