import pytest
from pydantic import ValidationError

from src.chunking import Chunk
from src.guardrails import blended_confidence, is_retrieval_sufficient
from src.schema import QueryResponse


def _chunk():
    return Chunk(
        chunk_id="d::0", document_id="d", document_title="T", text="x", start=0, end=1
    )


def test_confidence_must_be_in_range():
    with pytest.raises(ValidationError):
        QueryResponse(
            query="q", answer="a", confidence=1.5, status="answered"
        )


def test_status_must_be_known_enum():
    with pytest.raises(ValidationError):
        QueryResponse(query="q", answer="a", confidence=0.5, status="made_up_status")


def test_valid_response_parses():
    r = QueryResponse(query="q", answer="a", confidence=0.5, status="answered")
    assert r.citations == []
    assert r.tool_calls == []


def test_empty_retrieval_is_insufficient():
    assert is_retrieval_sufficient([]) is False


def test_weak_retrieval_below_threshold_is_insufficient():
    assert is_retrieval_sufficient([(_chunk(), 0.01)]) is False


def test_strong_retrieval_is_sufficient():
    assert is_retrieval_sufficient([(_chunk(), 0.5)]) is True


def test_blended_confidence_is_bounded():
    assert 0.0 <= blended_confidence(0.0, 0.0) <= 1.0
    assert 0.0 <= blended_confidence(5.0, 1.0) <= 1.0
    # higher retrieval + higher model confidence -> higher blended score
    assert blended_confidence(0.5, 0.9) > blended_confidence(0.05, 0.2)


def test_partial_answer_confidence_is_scaled_down():
    assert blended_confidence(0.5, 0.99, is_partial=True) <= 0.6
    assert blended_confidence(0.5, 0.99, is_partial=False) > 0.6


def test_partially_answered_is_a_known_status():
    r = QueryResponse(query="q", answer="a", confidence=0.4, status="partially_answered", missing_information="x")
    assert r.status == "partially_answered"


def test_empty_answer_is_rejected():
    with pytest.raises(ValidationError):
        QueryResponse(query="q", answer="", confidence=0.5, status="refused_insufficient_context")
