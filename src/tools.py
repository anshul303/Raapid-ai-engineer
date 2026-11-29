import ast
import concurrent.futures
import hashlib
import operator
import time
from typing import Any, Callable, Dict, Optional

from src import config


class ToolError(Exception):
    """Tool call failed in a way the caller should recover from, not crash on."""


class ToolTimeoutError(ToolError):
    pass


# --- Wall-clock timeout -------------------------------------------------------

_TOOL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")


def call_with_timeout(fn: Callable[..., Any], *args: Any, timeout_s: Optional[float] = None) -> Any:
    """Run a tool with a hard wall-clock budget (default config.TOOL_TIMEOUT_SECONDS,
    read at call time) and raise ToolTimeoutError if it doesn't answer in time.

    This bounds the *request's* latency, not the tool's: Python can't kill the
    worker thread, so a hung call keeps running in the background until it
    returns on its own. A production version would run tools out-of-process
    (or rely on the client library's own socket/request timeout) so the work
    is actually cancelled.
    """
    t = config.TOOL_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    future = _TOOL_EXECUTOR.submit(fn, *args)
    try:
        return future.result(timeout=t)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()  # no-op if already running; drops it if still queued
        name = getattr(fn, "__name__", "")
        label = name if name and name != "<lambda>" else "tool call"
        raise ToolTimeoutError(f"{label} did not respond within {t}s") from exc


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

    # Most specific entry wins. Taking the first hit in table order mapped
    # "type 2 diabetes with diabetic chronic kidney disease" to the generic
    # E11.9 instead of E11.22 (found in a live v4 run) -- for HCC coding, the
    # unspecified code is exactly the wrong fallback.
    candidates = [k for k in _ICD10_TABLE if k in key or key in k]
    if candidates:
        best = max(candidates, key=len)
        return {"condition": condition, "icd10_code": _ICD10_TABLE[best], "match": "fuzzy", "matched_entry": best}

    return {"condition": condition, "icd10_code": None, "match": "not_found"}


# --- Mock eligibility check --------------------------------------------------


def eligibility_check(payer: str, member_id: str) -> Dict[str, Any]:
    """Mock payer eligibility check.

    member_id "TIMEOUT" deterministically simulates a slow downstream: the
    call sleeps for 3x the tool budget and then returns normally. Nothing here
    raises a timeout -- the wall-clock wrapper (call_with_timeout) has to
    catch it, which is what makes the failure path real, and exercisable in
    tests and the live demo without depending on real network flakiness.
    """
    if member_id.strip().upper() == "TIMEOUT":
        time.sleep(config.TOOL_TIMEOUT_SECONDS * 3)

    # Keyed on the member ID alone, like a real eligibility lookup. Hashing
    # the payer string too made the answer depend on how the model spelled it
    # ("Northwind Health Plan" vs "... (synthetic)"): same member, different
    # coverage, run to run.
    digest = hashlib.sha256(member_id.strip().upper().encode("utf-8")).hexdigest()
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
