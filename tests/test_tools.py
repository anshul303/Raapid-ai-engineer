import pytest

from src.tools import (
    ToolError,
    ToolTimeoutError,
    calculator,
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


def test_eligibility_timeout_is_raised():
    with pytest.raises(ToolTimeoutError):
        eligibility_check("ACME Health", "TIMEOUT")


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
