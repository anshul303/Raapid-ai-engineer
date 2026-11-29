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


# NOTE: this Literal is the schema's guardrail surface. "answered" is the only
# status that should be trusted as a grounded clinical/policy answer by a
# downstream consumer; every other value is a distinct, explicit failure mode
# rather than an exception bubbling up as free text.
Status = Literal[
    "answered",
    "refused_insufficient_context",
    "refused_out_of_scope",
    "error_invalid_output",
    "error_llm_unavailable",
]


class QueryResponse(BaseModel):
    query: str
    answer: str = Field(description="Final answer text, or an explanation of why the query was refused")
    citations: List[Citation] = Field(default_factory=list)
    tool_calls: List[ToolInvocation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    status: Status
    missing_information: Optional[str] = Field(
        default=None,
        description="What additional information/context would be needed to answer confidently, if applicable",
    )


# JSON schema handed to the LLM as the input_schema of the `submit_answer` tool.
# Citations/tool_calls/missing_information are intentionally NOT required so the
# model isn't forced to fabricate them when answering a refusal with no citations.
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
            },
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "status": {
            "type": "string",
            "enum": [
                "answered",
                "refused_insufficient_context",
                "refused_out_of_scope",
            ],
        },
        "missing_information": {"type": ["string", "null"]},
    },
    "required": ["answer", "confidence", "status"],
}
