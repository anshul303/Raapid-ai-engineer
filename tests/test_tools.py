import time

import pytest

from src.agent_core import run_domain_tool
from src.tools import (
    ToolError,
    ToolTimeoutError,
    calculator,
    call_with_timeout,
    eligibility_check,
    icd10_lookup,
)


def test_icd10_exact_match():
    out = icd10_lookup("morbid obesity")
    assert out["icd10_code"] == "E66.01"
    assert out["match"] == "exact"


def test_icd10_fuzzy_match():
    out = icd10_lookup("diabetic chronic kidney disease, stage 3a")
    assert out["icd10_code"] == "E11.22"
    assert out["match"] == "fuzzy"


def test_icd10_fuzzy_match_prefers_most_specific_entry():
    # Regression: table-order matching returned E11.9 ("type 2 diabetes").
    out = icd10_lookup("type 2 diabetes with diabetic chronic kidney disease")
    assert out["icd10_code"] == "E11.22"
    assert out["matched_entry"] == "diabetic chronic kidney disease"


def test_icd10_not_found():
    out = icd10_lookup("a condition that does not exist")
    assert out["icd10_code"] is None
    assert out["match"] == "not_found"


def test_calculator_basic():
    assert calculator("(80 - 40) / 40 * 100")["result"] == pytest.approx(100.0)


def test_calculator_rejects_code_injection():
    with pytest.raises(ToolError):
        calculator("__import__('os').system('echo hi')")


def test_calculator_division_by_zero():
    with pytest.raises(ToolError):
        calculator("1/0")


def test_eligibility_depends_on_member_not_payer_spelling():
    a = eligibility_check("Northwind Health Plan", "NWH-200217")
    b = eligibility_check("Northwind Health Plan (synthetic)", " nwh-200217 ")
    assert (a["eligible"], a["plan_type"]) == (b["eligible"], b["plan_type"])


def test_slow_eligibility_is_cut_off_by_wall_clock_timeout():
    # The mock doesn't raise; it is merely slow. The wrapper must catch it.
    started = time.perf_counter()
    with pytest.raises(ToolTimeoutError, match="did not respond within"):
        call_with_timeout(eligibility_check, "ACME Health", "TIMEOUT")
    assert time.perf_counter() - started < 1.0


def test_fast_call_through_timeout_wrapper_returns_normally():
    out = call_with_timeout(eligibility_check, "ACME Health", "M12345")
    assert out == eligibility_check("ACME Health", "M12345")


def test_run_domain_tool_reports_timeout_as_error_result():
    calls = []
    content, is_error = run_domain_tool(
        "eligibility_check", {"payer": "ACME", "member_id": "TIMEOUT"}, calls
    )
    assert is_error and "did not respond" in content
    assert "did not respond" in calls[0].output["error"]


def test_eligibility_is_deterministic():
    a = eligibility_check("ACME Health", "M12345")
    b = eligibility_check("ACME Health", "M12345")
    assert a == b


def test_calculator_rejects_huge_exponent():
    with pytest.raises(ToolError):
        calculator("9**9**9")


def test_icd10_empty_condition_is_an_error():
    # "" is a substring of every table entry; must not fuzzy-match.
    with pytest.raises(ToolError):
        icd10_lookup("   ")
