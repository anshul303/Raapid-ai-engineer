"""Pre-LLM refusal path, end to end through RagPipeline. These cases are
decided by retrieval alone (similarity floor, patient scoping), so they must
never reach the model -- generate() is patched to fail loudly if they do.
Pinning them here is what lets the eval set spend its slots on refusals the
model has to make.
"""
import pytest

import src.pipeline as pipeline_module
from src.pipeline import RagPipeline


@pytest.fixture(scope="module")
def pipeline():
    return RagPipeline()


@pytest.fixture
def no_llm(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("LLM must not be called for a pre-LLM refusal")

    monkeypatch.setattr(pipeline_module, "generate", _boom)


@pytest.mark.parametrize(
    "query",
    [
        "What's tomorrow's weather forecast?",  # out of corpus entirely
        # Cross-patient trap: the only A1c is patient 001's; scoping removes it
        # and the rest of patient 002's chart scores below the floor.
        "What was patient 002's hemoglobin A1c at the last visit?",
    ],
)
def test_refused_before_llm(pipeline, no_llm, query):
    out = pipeline.answer_query(query)
    assert out.status == "refused_insufficient_context"
    assert out.confidence == 0.0
    assert out.citations == []
    assert out.tool_calls == []
