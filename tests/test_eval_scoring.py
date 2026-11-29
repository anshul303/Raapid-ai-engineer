"""Unit tests for the eval scorer (scripts/run_eval.score_case). The scorer is
itself code that can be wrong -- an earlier version passed answers that never
stated the ICD-10 code -- so it gets tests like everything else.

Responses are built with SimpleNamespace rather than QueryResponse so the
"partially_answered" status can be scored independently of the schema enum.
"""
from types import SimpleNamespace

from scripts.run_eval import score_case


def _cit(chunk_id):
    return SimpleNamespace(chunk_id=chunk_id, document_id=chunk_id.split("::")[0])


def _resp(answer="", status="answered", chunks=(), tools=(), confidence=0.8, tool_inputs=None):
    tool_inputs = tool_inputs or {}
    return SimpleNamespace(
        answer=answer,
        status=status,
        citations=[_cit(c) for c in chunks],
        tool_calls=[SimpleNamespace(tool_name=t, input=tool_inputs.get(t, {})) for t in tools],
        confidence=confidence,
    )


ANSWER_CASE = {
    "expect_refusal": False,
    "expected_document_ids": ["note", "policy"],
    "expected_chunk_ids": [["note::1", "note::2"], ["policy::0"]],
    "expected_keywords": ["kidney"],
    "expected_values": ["E11.22"],
    "expect_tool": "icd10_lookup",
}

REFUSAL_CASE = {"expect_refusal": True, "expected_document_ids": [], "expect_tool": None}


def test_full_pass():
    r = _resp("Diabetic kidney disease, code E11.22 [note::1] [policy::0].",
              chunks=["note::1", "policy::0"], tools=["icd10_lookup"])
    passed, checks = score_case(ANSWER_CASE, r)
    assert passed, checks


def test_missing_expected_value_fails():
    r = _resp("Diabetic kidney disease [note::1].", chunks=["note::1", "policy::0"], tools=["icd10_lookup"])
    passed, checks = score_case(ANSWER_CASE, r)
    assert not passed and checks["answer_contains_values"] is False


def test_value_match_is_case_and_whitespace_insensitive():
    case = dict(ANSWER_CASE, expected_values=["ejection  fraction 35%"])
    r = _resp("Kidney... EJECTION fraction\n35% [note::1]", chunks=["note::1", "policy::0"], tools=["icd10_lookup"])
    assert score_case(case, r)[1]["answer_contains_values"]


def test_values_any_needs_only_one():
    case = {"expect_refusal": False, "expected_values_any": ["54", "87"]}
    assert score_case(case, _resp("SpO2 is 87%"))[1]["answer_contains_values"]
    assert not score_case(case, _resp("meets criteria"))[1]["answer_contains_values"]


def test_every_chunk_group_must_be_cited():
    r = _resp("kidney E11.22", chunks=["note::2", "note::0"], tools=["icd10_lookup"])
    _passed, checks = score_case(dict(ANSWER_CASE, expected_document_ids=["note"]), r)
    # note::2 satisfies the any-of first group; policy::0 group is unmet.
    assert checks["cited_expected_chunks"] is False


def test_any_chunk_in_a_group_satisfies_it():
    r = _resp("kidney E11.22", chunks=["note::2", "policy::0"], tools=["icd10_lookup"])
    assert score_case(ANSWER_CASE, r)[1]["cited_expected_chunks"]


def test_all_expected_documents_must_be_cited():
    r = _resp("kidney E11.22", chunks=["note::1"], tools=["icd10_lookup"])
    assert score_case(ANSWER_CASE, r)[1]["cited_expected_documents"] is False


def test_missing_tool_fails():
    r = _resp("kidney E11.22", chunks=["note::1", "policy::0"])
    assert score_case(ANSWER_CASE, r)[1]["used_expected_tool"] is False


def test_clean_refusal_passes():
    r = _resp("Not in the documents.", status="refused_insufficient_context", confidence=0.0)
    passed, checks = score_case(REFUSAL_CASE, r)
    assert passed, checks


def test_refusal_with_nonzero_confidence_fails():
    r = _resp("Not in the documents.", status="refused_insufficient_context", confidence=1.0)
    passed, checks = score_case(REFUSAL_CASE, r)
    assert not passed and checks["confidence_zero_on_refusal"] is False


def test_refusal_with_citations_fails():
    r = _resp("Not here.", status="refused_out_of_scope", chunks=["note::0"], confidence=0.0)
    assert score_case(REFUSAL_CASE, r)[1]["no_citations_on_refusal"] is False


def test_partially_answered_counts_as_an_answer_not_a_refusal():
    # The metformin probe: a non-answer labelled partial must fail a refusal case...
    r = _resp("The note mentions GI side effects but not which are common.",
              status="partially_answered", chunks=["note::0"], confidence=0.4)
    passed, checks = score_case(REFUSAL_CASE, r)
    assert not passed and checks["refusal_matches_expectation"] is False
    # ...and a genuine partial answer passes an answer case.
    r = _resp("kidney E11.22, gap noted", status="partially_answered",
              chunks=["note::1", "policy::0"], tools=["icd10_lookup"])
    assert score_case(ANSWER_CASE, r)[0]


def test_eval_set_references_real_chunks():
    # Chunk IDs are positional, so a corpus or chunking change can silently
    # point the eval at the wrong text. Fail loudly instead.
    import json

    from src import config
    from src.chunking import chunk_corpus
    from src.corpus import load_corpus

    real = {c.chunk_id for c in chunk_corpus(load_corpus())}
    cases = json.loads(config.EVAL_SET_PATH.read_text())
    assert 5 <= len(cases) <= 10
    for case in cases:
        for group in case.get("expected_chunk_ids", []):
            assert group and set(group) <= real, (case["id"], group)
        docs = {cid.split("::")[0] for group in case.get("expected_chunk_ids", []) for cid in group}
        assert docs <= set(case["expected_document_ids"]), case["id"]


def test_expected_status_distinguishes_refusal_reasons():
    case = {**REFUSAL_CASE, "expect_status": "refused_out_of_scope"}
    wrong_reason = _resp("No such data.", status="refused_insufficient_context", confidence=0.0)
    passed, checks = score_case(case, wrong_reason)
    assert not passed and checks["status_matches_expectation"] is False
    assert score_case(case, _resp("Refused.", status="refused_out_of_scope", confidence=0.0))[0]


def test_expected_tool_input_checks_the_call_not_the_prose():
    case = {
        "expect_refusal": False,
        "expected_document_ids": [],
        "expect_tool": "eligibility_check",
        "expect_tool_input": {"member_id": "NWH-200217"},
    }

    def called_with(member_id):
        return _resp("Eligible.", tools=["eligibility_check"],
                     tool_inputs={"eligibility_check": {"payer": "x", "member_id": member_id}})

    assert score_case(case, called_with("nwh-200217"))[0]  # case-insensitive match
    passed, checks = score_case(case, called_with("12345"))
    assert not passed and checks["tool_called_with_expected_input"] is False
