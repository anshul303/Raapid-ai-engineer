"""Tests for the tool-calling agent loop and its repair path, using a fake
Anthropic client so no API key or network is required. These exercise the
failure-mode handling the assignment specifically asks for: malformed/invalid
structured output with a retry/repair path, and a tool timeout fed back into
the loop rather than crashing the request.
"""
from types import SimpleNamespace

from src.llm_client import generate


class _Block:
    def __init__(self, type, **kw):
        self.type = type
        for k, v in kw.items():
            setattr(self, k, v)


def _tool_use(name, input, id="tu_1"):
    return _Block("tool_use", name=name, input=input, id=id)


def _text(text="here is my answer"):
    return _Block("text", text=text)


class FakeClient:
    """Returns a scripted sequence of responses, one per messages.create call."""

    def __init__(self, scripted_contents):
        self._scripted = list(scripted_contents)
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        content = self._scripted[self.calls]
        self.calls += 1
        return SimpleNamespace(content=content)


def _chunks():
    return []


def test_happy_path_submit_answer():
    client = FakeClient([
        [_tool_use("submit_answer", {
            "answer": "EF is 35%.",
            "citations": [],
            "confidence": 0.8,
            "status": "answered",
        })],
    ])
    out = generate("q", _chunks(), client=client)
    assert out.status == "answered"
    assert out.confidence == 0.8
    assert client.calls == 1


def test_invalid_output_triggers_repair_then_succeeds():
    # First submit_answer is schema-invalid (confidence > 1); loop should feed
    # back the validation error and accept the corrected second attempt.
    client = FakeClient([
        [_tool_use("submit_answer", {
            "answer": "x", "citations": [], "confidence": 9.0, "status": "answered",
        }, id="tu_bad")],
        [_tool_use("submit_answer", {
            "answer": "x", "citations": [], "confidence": 0.7, "status": "answered",
        }, id="tu_good")],
    ])
    out = generate("q", _chunks(), client=client)
    assert out.status == "answered"
    assert out.confidence == 0.7
    assert client.calls == 2


def test_persistent_invalid_output_falls_back_to_error_status():
    bad = [_tool_use("submit_answer", {
        "answer": "x", "citations": [], "confidence": 9.0, "status": "answered",
    })]
    client = FakeClient([bad, bad, bad, bad])
    out = generate("q", _chunks(), client=client)
    assert out.status == "error_invalid_output"
    assert out.confidence == 0.0


def test_plain_text_response_is_repaired():
    client = FakeClient([
        [_text("I think the answer is 35%")],  # no tool call -> nudge
        [_tool_use("submit_answer", {
            "answer": "EF is 35%.", "citations": [], "confidence": 0.6, "status": "answered",
        })],
    ])
    out = generate("q", _chunks(), client=client)
    assert out.status == "answered"
    assert client.calls == 2


def test_tool_timeout_is_fed_back_not_crashed():
    # Model calls eligibility_check with the reserved TIMEOUT member -> tool
    # raises ToolTimeoutError -> loop feeds an error tool_result back and the
    # model submits a graceful answer on the next turn.
    client = FakeClient([
        [_tool_use("eligibility_check", {"payer": "ACME", "member_id": "TIMEOUT"})],
        [_tool_use("submit_answer", {
            "answer": "Eligibility could not be verified (service timed out).",
            "citations": [],
            "confidence": 0.3,
            "status": "answered",
        })],
    ])
    out = generate("q", _chunks(), client=client)
    assert out.status == "answered"
    assert out.tool_calls[0].tool_name == "eligibility_check"
    assert "error" in out.tool_calls[0].output
