"""Tests for the tool-calling agent loop and its repair paths, using a fake
OpenAI Responses client so no API key or network is required. These exercise
the failure-mode handling the assignment specifically asks for: malformed /
invalid / ungrounded structured output with a retry/repair path, and a tool
timeout fed back into the loop rather than crashing the request.
"""
import json
from types import SimpleNamespace

from src.chunking import Chunk
from src.openai_client import generate

CHUNK = Chunk(
    chunk_id="clinical_note_patient_005::0",
    document_id="clinical_note_patient_005",
    document_title="Patient 005",
    text="Echocardiogram today shows ejection fraction 35%. Furosemide increased from 40 mg to 80 mg daily.",
    start=0,
    end=96,
)
SCORED = [(CHUNK, 0.5)]

GOOD_CITATION = {
    "chunk_id": CHUNK.chunk_id,
    "document_id": CHUNK.document_id,
    "document_title": CHUNK.document_title,
    "quote": "ejection fraction 35%",
}


def _call(name, args, call_id="call_1"):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(type="function_call", name=name, arguments=arguments, call_id=call_id,
                           model_dump=lambda **_: {"type": "function_call", "name": name,
                                                   "arguments": arguments, "call_id": call_id})


def _text(text="here is my answer"):
    return SimpleNamespace(type="message", model_dump=lambda **_: {"type": "message", "role": "assistant",
                                                                   "content": [{"type": "output_text", "text": text}]})


def _submit(confidence=0.8, status="answered", citations=None, call_id="call_s",
            answer="EF is 35% [clinical_note_patient_005::0]."):
    return _call("submit_answer", {
        "answer": answer,
        "citations": [GOOD_CITATION] if citations is None else citations,
        "confidence": confidence,
        "status": status,
        "missing_information": None,
    }, call_id=call_id)


class FakeClient:
    """Returns a scripted sequence of outputs, one per responses.create call,
    and records the input each call was sent."""

    def __init__(self, scripted_outputs, statuses=None):
        self._scripted = list(scripted_outputs)
        self._statuses = list(statuses or [])
        self.calls = 0
        self.inputs = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.inputs.append(list(kwargs["input"]))
        output = self._scripted[self.calls]
        status = self._statuses[self.calls] if self.calls < len(self._statuses) else "completed"
        self.calls += 1
        return SimpleNamespace(output=output, status=status,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def _outputs_sent(client, call_index):
    return [i for i in client.inputs[call_index] if i.get("type") == "function_call_output"]


def test_happy_path_submit_answer():
    client = FakeClient([[_submit()]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert out.confidence == 0.8
    assert client.calls == 1
    assert out.usage.llm_calls == 1 and out.usage.input_tokens == 100


def test_invalid_output_triggers_repair_then_succeeds():
    # First submit_answer is schema-invalid (confidence > 1); loop should feed
    # back the validation error and accept the corrected second attempt.
    client = FakeClient([[_submit(confidence=9.0, call_id="bad")], [_submit(confidence=0.7, call_id="good")]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert out.confidence == 0.7
    assert client.calls == 2
    feedback = _outputs_sent(client, 1)
    assert feedback[0]["call_id"] == "bad" and "failed validation" in feedback[0]["output"]


def test_persistent_invalid_output_falls_back_to_error_status():
    bad = [_submit(confidence=9.0)]
    client = FakeClient([bad, bad, bad, bad])
    out = generate("q", SCORED, client=client)
    assert out.status == "error_invalid_output"
    assert out.confidence == 0.0


def test_truncated_json_arguments_are_repaired():
    # max_output_tokens cut the call off mid-object: partial JSON.
    partial = _call("submit_answer", '{"answer": "EF is 35%", "citations": [{"chunk_id": "clin', call_id="cut")
    client = FakeClient([[partial], [_submit()]], statuses=["incomplete", "completed"])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert "could not be parsed" in _outputs_sent(client, 1)[0]["output"]


def test_plain_text_response_is_repaired():
    client = FakeClient([[_text("I think the answer is 35%")], [_submit(confidence=0.6)]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert client.calls == 2


def test_fabricated_citation_is_rejected_and_repaired():
    fake = dict(GOOD_CITATION, chunk_id="clinical_note_patient_999::0")
    client = FakeClient([[_submit(citations=[fake], call_id="fab")], [_submit()]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert "not in the retrieved context" in _outputs_sent(client, 1)[0]["output"]


def test_invented_quote_is_rejected():
    invented = dict(GOOD_CITATION, quote="ejection fraction 55%")
    client = FakeClient([[_submit(citations=[invented])]] * 4)
    out = generate("q", SCORED, client=client)
    assert out.status == "error_invalid_output"
    assert "verbatim" in out.missing_information


def test_uncited_answer_is_rejected_but_uncited_refusal_is_fine():
    client = FakeClient([[_submit(citations=[])]] * 4)
    assert generate("q", SCORED, client=client).status == "error_invalid_output"

    client = FakeClient([[_submit(citations=[], status="refused_insufficient_context", confidence=0.9)]])
    assert generate("q", SCORED, client=client).status == "refused_insufficient_context"


def test_submit_in_same_turn_as_domain_tool_is_deferred():
    # The submit was written before the calculator result existed, so it is
    # rejected; every call in the turn still gets an output (API requirement).
    client = FakeClient([
        [_call("calculator", {"expression": "(80-40)/40*100"}, call_id="calc"), _submit(call_id="early")],
        [_submit(call_id="late")],
    ])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    sent = {o["call_id"]: o["output"] for o in _outputs_sent(client, 1)}
    assert json.loads(sent["calc"])["result"] == 100.0
    assert sent["early"].startswith("Rejected")
    assert [tc.tool_name for tc in out.tool_calls] == ["calculator"]


def test_tool_timeout_is_fed_back_not_crashed():
    client = FakeClient([
        [_call("eligibility_check", {"payer": "ACME", "member_id": "TIMEOUT"})],
        [_submit(confidence=0.3)],
    ])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert out.tool_calls[0].tool_name == "eligibility_check"
    assert "error" in out.tool_calls[0].output


def test_missing_tool_argument_is_fed_back_not_crashed():
    client = FakeClient([[_call("icd10_lookup", {"diagnosis": "copd"})], [_submit()]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert _outputs_sent(client, 1)[0]["output"].startswith("ERROR: invalid arguments")


def test_unknown_tool_is_fed_back():
    client = FakeClient([[_call("delete_chart", {})], [_submit()]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert "unknown tool" in _outputs_sent(client, 1)[0]["output"]


def test_refusal_with_citations_is_rejected():
    # v3 contract: citations only ever support an answer.
    client = FakeClient([
        [_submit(status="refused_insufficient_context", confidence=0.9, call_id="r1")],
        [_submit(status="refused_insufficient_context", confidence=0.9, citations=[], call_id="r2")],
    ])
    out = generate("q", SCORED, client=client)
    assert out.status == "refused_insufficient_context"
    assert "a refusal must have an empty citations list" in _outputs_sent(client, 1)[0]["output"]


def test_answered_with_gap_is_relabelled_partially_answered():
    sub = json.loads(_submit().arguments)
    sub["missing_information"] = "No prior echo to compare against."
    client = FakeClient([[_call("submit_answer", sub, call_id="p")]])
    out = generate("q", SCORED, client=client)
    assert out.status == "partially_answered"
    assert client.calls == 1  # relabelled in code, no repair round-trip


def test_fabricated_number_is_rejected_and_repaired():
    client = FakeClient([[_submit(answer="EF is 45% [clinical_note_patient_005::0].", call_id="bad")], [_submit()]])
    out = generate("q", SCORED, client=client)
    assert out.status == "answered"
    assert "the number 45" in _outputs_sent(client, 1)[0]["output"]


def test_answer_without_inline_marker_is_rejected():
    client = FakeClient([[_submit(answer="EF is 35%.")]] * 4)
    out = generate("q", SCORED, client=client)
    assert out.status == "error_invalid_output"
    assert "inline [chunk_id]" in out.missing_information


def test_inline_marker_to_unretrieved_chunk_is_rejected():
    client = FakeClient([[_submit(answer="EF is 35% [clinical_note_patient_001::0].")]] * 4)
    out = generate("q", SCORED, client=client)
    assert out.status == "error_invalid_output"
    assert "does not name a retrieved chunk" in out.missing_information
