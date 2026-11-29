"""Tests for the answer-gate checks added after the v3 audit: unsourced codes
and numbers, minimum quote length, the partially_answered status, and the
single meaning of confidence. No network, no API key.
"""
import pytest

from src import config, prompts
from src.agent_core import finalize_submission, normalize_missing_information
from src.chunking import Chunk
from src.guardrails import blended_confidence
from src.schema import QueryResponse, ToolInvocation

CHUNK = Chunk(
    chunk_id="clinical_note_patient_001::1",
    document_id="clinical_note_patient_001",
    document_title="Clinical Progress Note - Patient 001",
    text="Most recent eGFR was 52 mL/min/1.73m2, consistent with diabetic chronic kidney disease, stage 3a.",
    start=0,
    end=98,
)
SCORED = [(CHUNK, 0.5)]
MARK = f"[{CHUNK.chunk_id}]"
CITATION = {
    "chunk_id": CHUNK.chunk_id,
    "document_id": CHUNK.document_id,
    "document_title": CHUNK.document_title,
    "quote": "consistent with diabetic chronic kidney disease",
}


def _payload(answer, status="answered", citations=None, missing_information=None, confidence=0.9):
    return {
        "answer": answer,
        "citations": [CITATION] if citations is None else citations,
        "confidence": confidence,
        "status": status,
        "missing_information": missing_information,
    }


def _finalize(payload, tool_calls=(), query="What is patient 001's kidney diagnosis?"):
    return finalize_submission(payload, query, SCORED, list(tool_calls))


ICD_TOOL = ToolInvocation(
    tool_name="icd10_lookup",
    input={"condition": "diabetic chronic kidney disease"},
    output={"condition": "diabetic chronic kidney disease", "icd10_code": "E11.22", "match": "exact"},
)


# --- unsourced codes -------------------------------------------------------


def test_fabricated_icd_code_is_rejected():
    # The exact audit probe: a code never returned by the tool.
    response, error = _finalize(_payload(f"Patient 001 has CKD; the code is N18.9 {MARK}."))
    assert response is None
    assert "N18.9" in error and "icd10_lookup" in error


def test_icd_code_returned_by_tool_is_accepted():
    response, error = _finalize(
        _payload(f"Patient 001 has diabetic CKD {MARK}; ICD-10 code E11.22."), tool_calls=[ICD_TOOL]
    )
    assert error is None
    assert response.status == "answered"


def test_icd_code_from_another_patient_tool_call_is_not_enough():
    # Same code shape, but the tool returned a different one.
    response, error = _finalize(
        _payload(f"Patient 001 has diabetic CKD {MARK}; ICD-10 code E11.9."), tool_calls=[ICD_TOOL]
    )
    assert response is None and "E11.9" in error


def test_hyphenated_names_are_not_numbers():
    # "ICD-10-CM" is not the number 10 (the live q1 answer uses this wording).
    response, error = _finalize(
        _payload(f"Patient 001 has diabetic CKD {MARK}; the ICD-10-CM code is E11.22."), tool_calls=[ICD_TOOL]
    )
    assert error is None, error


def test_lab_names_are_not_mistaken_for_codes():
    response, error = _finalize(_payload(f"eGFR was 52 and stage is 3a {MARK}; A1c and PaO2 not reported."))
    assert error is None, error


# --- unsourced numbers -----------------------------------------------------


def test_unsourced_number_is_rejected():
    response, error = _finalize(_payload(f"eGFR was 47 {MARK}."))
    assert response is None
    assert "47" in error and "calculator" in error


def test_number_from_context_title_and_query_is_accepted():
    # 52 from the chunk, 001 from the title/query (compared as numbers).
    response, error = _finalize(_payload(f"Patient 001's eGFR was 52 {MARK}."))
    assert error is None, error


def test_calculator_derived_number_is_accepted():
    calc = ToolInvocation(
        tool_name="calculator",
        input={"expression": "(80 - 40) / 40 * 100"},
        output={"expression": "(80 - 40) / 40 * 100", "result": 100.0},
    )
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}; the dose rose 100%."), tool_calls=[calc])
    assert error is None, error


def test_numbers_inside_inline_markers_are_ignored():
    # "::1" in the marker must not count as a claimed number.
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}."))
    assert error is None, error


# --- quote length ----------------------------------------------------------


def test_one_word_quote_is_rejected():
    short = dict(CITATION, quote="the")
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}.", citations=[short]))
    assert response is None
    assert "too short" in error


def test_min_quote_words_is_configurable(monkeypatch):
    monkeypatch.setattr(config, "MIN_QUOTE_WORDS", 1)
    short = dict(CITATION, quote="eGFR")
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}.", citations=[short]))
    assert error is None, error


# --- partially_answered ----------------------------------------------------


def test_answered_with_missing_information_becomes_partially_answered():
    response, error = _finalize(
        _payload(f"eGFR was 52 {MARK}; the CKD onset date is not documented.",
                 missing_information="Date of CKD diagnosis.")
    )
    assert error is None
    assert response.status == "partially_answered"


def test_partially_answered_without_missing_information_is_sent_back():
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}.", status="partially_answered"))
    assert response is None
    assert "partially_answered must name the gap" in error


@pytest.mark.parametrize("placeholder", ["N/A", "none", "  ", "null", "NA"])
def test_placeholder_missing_information_means_nothing_missing(placeholder):
    response, error = _finalize(_payload(f"eGFR was 52 {MARK}.", missing_information=placeholder))
    assert error is None
    assert response.status == "answered"
    assert response.missing_information is None


def test_normalize_missing_information_keeps_real_text():
    assert normalize_missing_information("  No 90-day retest documented. ") == "No 90-day retest documented."


def test_partial_answer_must_still_be_grounded():
    response, error = _finalize(
        _payload(f"eGFR was 47 {MARK}.", status="partially_answered", missing_information="Onset date.")
    )
    assert response is None and "47" in error


# --- confidence ------------------------------------------------------------


def test_partial_factor_preserves_ordering_instead_of_flattening():
    strong = blended_confidence(0.5, 0.95, is_partial=True)
    weak = blended_confidence(0.5, 0.5, is_partial=True)
    assert strong > weak
    assert strong <= config.PARTIAL_ANSWER_CONFIDENCE_FACTOR
    assert strong < blended_confidence(0.5, 0.95, is_partial=False)


class _StubStore:
    def __init__(self, scored):
        self.scored = scored
        self.chunks = [c for c, _ in scored]

    def search(self, query, top_k):
        return self.scored


def _pipeline_returning(monkeypatch, model_response):
    import src.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "generate", lambda query, scored: model_response)
    pipe = pipeline_mod.RagPipeline.__new__(pipeline_mod.RagPipeline)
    pipe.vector_store = _StubStore(SCORED)
    return pipe


def test_model_refusal_confidence_is_forced_to_zero(monkeypatch):
    # v3 returned 1.0 here ("sure that refusing is right"), the opposite
    # signal to a reviewer filtering on low confidence.
    refusal = QueryResponse(
        query="q", answer="Not in the context.", confidence=1.0, status="refused_insufficient_context",
        missing_information="No address on file.",
    )
    out = _pipeline_returning(monkeypatch, refusal).answer_query("What is patient 001's address?")
    assert out.status == "refused_insufficient_context"
    assert out.confidence == 0.0


def test_pipeline_scales_partial_answer_confidence(monkeypatch):
    partial = QueryResponse(
        query="q", answer=f"eGFR was 52 {MARK}.", confidence=0.95, status="partially_answered",
        missing_information="Onset date.",
    )
    out = _pipeline_returning(monkeypatch, partial).answer_query("q")
    assert out.confidence == blended_confidence(0.5, 0.95, is_partial=True)


# --- prompt version switch -------------------------------------------------


def test_get_system_prompt_honors_prompt_version(monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "v1")
    assert prompts.get_system_prompt() == prompts.SYSTEM_PROMPT_V1
    monkeypatch.setattr(config, "PROMPT_VERSION", "v4")
    assert prompts.get_system_prompt() == prompts.SYSTEM_PROMPT_V4


def test_unknown_prompt_version_is_an_error(monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "v9")
    with pytest.raises(ValueError):
        prompts.get_system_prompt()


def test_default_prompt_is_v4():
    assert "partially_answered" in prompts.SYSTEM_PROMPTS[config.PROMPT_VERSION]
