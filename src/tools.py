import ast
import hashlib
import operator
from typing import Any, Dict


class ToolError(Exception):
    """Tool call failed in a way the caller should recover from, not crash on."""


class ToolTimeoutError(ToolError):
    pass


# --- Mock ICD-10 lookup -----------------------------------------------------

_ICD10_TABLE = {
    "type 2 diabetes": "E11.9",
    "diabetic chronic kidney disease": "E11.22",
    "diabetic nephropathy": "E11.22",
    "diabetic peripheral neuropathy": "E11.42",
    "copd": "J44.1",
    "copd exacerbation": "J44.1",
    "chronic hypoxemic respiratory failure": "J96.11",
    "major depressive disorder recurrent severe": "F33.2",
    "morbid obesity": "E66.01",
    "osteoarthritis knee": "M17.9",
    "heart failure reduced ejection fraction": "I50.22",
    "ischemic cardiomyopathy": "I25.5",
}


def icd10_lookup(condition: str) -> Dict[str, Any]:
    """Mock ICD-10 code lookup by (loose) condition name match."""
    key = condition.strip().lower()
    if not key:
        # Without this guard, "" is a substring of every entry and the fuzzy
        # branch below would return the first code in the table.
        raise ToolError("condition must not be empty")
    if key in _ICD10_TABLE:
        return {"condition": condition, "icd10_code": _ICD10_TABLE[key], "match": "exact"}

    for known_condition, code in _ICD10_TABLE.items():
        if known_condition in key or key in known_condition:
            return {"condition": condition, "icd10_code": code, "match": "fuzzy", "matched_entry": known_condition}

    return {"condition": condition, "icd10_code": None, "match": "not_found"}


# --- Mock eligibility check --------------------------------------------------


def eligibility_check(payer: str, member_id: str) -> Dict[str, Any]:
    """Mock payer eligibility check.

    A specific member_id value is reserved to deterministically simulate a
    downstream timeout, so the failure-handling path is exercisable in tests
    and the live demo without depending on real network flakiness.
    """
    if member_id.strip().upper() == "TIMEOUT":
        raise ToolTimeoutError(f"Eligibility check for member {member_id} timed out after 10s")

    digest = hashlib.sha256(f"{payer}:{member_id}".encode("utf-8")).hexdigest()
    is_active = int(digest[:2], 16) % 2 == 0
    return {
        "payer": payer,
        "member_id": member_id,
        "eligible": is_active,
        "plan_type": "PPO" if int(digest[2], 16) % 2 == 0 else "HMO",
    }


# --- Calculator ---------------------------------------------------------

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


_MAX_EXPONENT = 100
_MAX_EXPRESSION_CHARS = 200


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            # 9**9**9 is valid arithmetic and would pin a CPU for minutes.
            raise ToolError(f"Exponent {right} exceeds the allowed maximum of {_MAX_EXPONENT}")
        return _ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ToolError(f"Unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> Dict[str, Any]:
    """Safely evaluate a basic arithmetic expression (no eval())."""
    if len(expression) > _MAX_EXPRESSION_CHARS:
        raise ToolError(f"Expression longer than {_MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise ToolError(f"Division by zero in expression: {expression}") from exc
    except OverflowError as exc:
        raise ToolError(f"Result too large: {expression}") from exc
    except (SyntaxError, ValueError) as exc:
        raise ToolError(f"Could not parse expression: {expression}") from exc
    return {"expression": expression, "result": result}
