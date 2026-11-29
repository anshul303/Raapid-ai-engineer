"""Eval harness: runs the pipeline against data/eval/eval_set.json (or, with
--set holdout, the held-out cases in eval_set_holdout.json) and scores each
case on refusal behavior (optionally the exact status), citation grounding
(document- and chunk-level), answer content (keywords + exact values),
confidence semantics, and tool use (optionally the tool's arguments).

Model output varies run to run, so --runs N repeats the whole set and reports
per-case pass rates plus pass^k (cases that pass on *every* run). --prompt
selects the system prompt version, so prompt iterations are compared on the
same harness instead of by anecdote.

Uses OpenAI when OPENAI_API_KEY is set, else local Ollama. Run:
    .venv/bin/python -m scripts.run_eval                    # current prompt, 1 run
    .venv/bin/python -m scripts.run_eval --runs 3           # variance check
    .venv/bin/python -m scripts.run_eval --prompt v1        # writes eval_results_prompt_v1.json
    .venv/bin/python -m scripts.run_eval --set holdout      # held-out cases, never used for tuning
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src import config
from src.pipeline import RagPipeline

PROMPT_VERSIONS = ("v1", "v2", "v3", "v4")
REFUSAL_STATUSES = ("refused_insufficient_context", "refused_out_of_scope")


def default_prompt_version() -> str:
    return getattr(config, "PROMPT_VERSION", "v4")


EVAL_SETS = ("main", "holdout")


def _eval_set_path(name: str) -> Path:
    return config.EVAL_HOLDOUT_SET_PATH if name == "holdout" else config.EVAL_SET_PATH


def _load_eval(name: str = "main") -> List[Dict[str, Any]]:
    return json.loads(_eval_set_path(name).read_text())


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def score_case(case: Dict[str, Any], response) -> Tuple[bool, Dict[str, bool]]:
    """Score one response against one eval case. Pure: no I/O, no globals.

    Returns (passed, checks) where passed is all(checks.values()).
    """
    checks: Dict[str, bool] = {}

    # "partially_answered" is an answer (it carries citations and a stated
    # gap), so only the explicit refusal statuses count as refusing.
    is_refusal = response.status in REFUSAL_STATUSES
    checks["refusal_matches_expectation"] = is_refusal == case["expect_refusal"]
    # Optional exact status: a PII request must be refused *as a policy
    # refusal*, not merely refused for lack of context.
    if case.get("expect_status"):
        checks["status_matches_expectation"] = response.status == case["expect_status"]

    cited_docs = {c.document_id for c in response.citations}
    cited_chunks = {c.chunk_id for c in response.citations}

    if case["expect_refusal"]:
        checks["no_citations_on_refusal"] = not response.citations
        # Confidence means "how well the context supports the answer"; a
        # refusal has no answer, so anything but 0.0 is a mixed signal.
        if is_refusal:
            checks["confidence_zero_on_refusal"] = response.confidence == 0.0
    else:
        expected_docs = set(case.get("expected_document_ids", []))
        checks["cited_expected_documents"] = expected_docs <= cited_docs

        # Each group is an any-of list (a fact can sit in an overlap region
        # shared by two chunks); every group must be satisfied.
        groups = case.get("expected_chunk_ids", [])
        checks["cited_expected_chunks"] = all(cited_chunks & set(group) for group in groups)

        answer = _norm(response.answer)
        checks["answer_contains_keywords"] = all(
            _norm(kw) in answer for kw in case.get("expected_keywords", [])
        )
        values_all = case.get("expected_values", [])
        values_any = case.get("expected_values_any", [])
        if values_all or values_any:
            ok_all = all(_norm(v) in answer for v in values_all)
            ok_any = any(_norm(v) in answer for v in values_any) if values_any else True
            checks["answer_contains_values"] = ok_all and ok_any

    expected_tool = case.get("expect_tool")
    if expected_tool:
        checks["used_expected_tool"] = expected_tool in {tc.tool_name for tc in response.tool_calls}

    # Optional: the tool was called with arguments read from the chart (e.g.
    # eligibility_check with the member ID on file). This scores what the
    # model *did*, not whether it repeated an identifier back in prose.
    expected_input = case.get("expect_tool_input")
    if expected_input:
        def _called_with(tc) -> bool:
            args = getattr(tc, "input", None) or {}
            return all(_norm(str(args.get(k, ""))) == _norm(str(v)) for k, v in expected_input.items())

        checks["tool_called_with_expected_input"] = any(
            tc.tool_name == expected_tool and _called_with(tc) for tc in response.tool_calls
        )

    return all(checks.values()), checks


def _run_record(response, passed: bool, checks: Dict[str, bool], latency: float) -> Dict[str, Any]:
    usage = response.usage
    return {
        "passed": passed,
        "checks": checks,
        "status": response.status,
        "confidence": response.confidence,
        "cited_chunk_ids": [c.chunk_id for c in response.citations],
        "tools_used": [tc.tool_name for tc in response.tool_calls],
        "answer": response.answer,
        "missing_information": response.missing_information,
        "llm_calls": usage.llm_calls if usage else 0,
        "input_tokens": usage.input_tokens if usage else 0,
        "output_tokens": usage.output_tokens if usage else 0,
        "latency_sec": round(latency, 2),
    }


def summarize(cases: List[Dict[str, Any]], per_case: List[Dict[str, Any]], runs: int,
              provider: str, model: str, prompt_version: str, eval_set: str = "main") -> Dict[str, Any]:
    all_runs = [r for c in per_case for r in c["runs"]]
    latencies = sorted(r["latency_sec"] for r in all_runs) or [0.0]
    check_failures: Counter = Counter()
    for r in all_runs:
        check_failures.update(name for name, ok in r["checks"].items() if not ok)
    refusals = [r for r in all_runs if r["status"] in REFUSAL_STATUSES]
    return {
        "backend": provider,
        "model": model,
        "prompt_version": prompt_version,
        "eval_set": eval_set,
        "runs": runs,
        "total_cases": len(cases),
        "mean_pass_rate": round(sum(c["pass_rate"] for c in per_case) / max(len(per_case), 1), 3),
        "pass_all_runs": sum(c["passed_all_runs"] for c in per_case),
        "check_failures": dict(check_failures),
        "status_distribution": dict(Counter(r["status"] for r in all_runs)),
        "refusals": {
            "pre_llm": sum(1 for r in refusals if r["llm_calls"] == 0),
            "by_model": sum(1 for r in refusals if r["llm_calls"] > 0),
        },
        "totals": {
            "llm_calls": sum(r["llm_calls"] for r in all_runs),
            "input_tokens": sum(r["input_tokens"] for r in all_runs),
            "output_tokens": sum(r["output_tokens"] for r in all_runs),
            "latency_sec_p50": latencies[len(latencies) // 2],
            "latency_sec_max": latencies[-1],
        },
        "results": per_case,
    }


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RAG eval set.")
    parser.add_argument("--runs", type=int, default=1, help="repeat the whole set N times (default 1)")
    parser.add_argument("--prompt", choices=PROMPT_VERSIONS, default=default_prompt_version(),
                        help="system prompt version (default: config.PROMPT_VERSION)")
    parser.add_argument("--set", dest="eval_set", choices=EVAL_SETS, default="main",
                        help="main (the 10 cases the prompts were iterated on) or holdout "
                             "(written after v4 was frozen; never used for tuning)")
    parser.add_argument("--out", type=Path, default=None,
                        help="results path (default: eval_results.json for the default prompt, "
                             "else eval_results_prompt_<v>.json)")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.out is None:
        if args.eval_set == "holdout":
            suffix = "" if args.prompt == default_prompt_version() else f"_prompt_{args.prompt}"
            args.out = config.EVAL_HOLDOUT_RESULTS_PATH.with_name(f"eval_results_holdout{suffix}.json")
        elif args.prompt == default_prompt_version():
            args.out = config.EVAL_RESULTS_PATH
        else:
            args.out = config.EVAL_RESULTS_PATH.with_name(f"eval_results_prompt_{args.prompt}.json")
    return args


def main(argv=None):
    args = _parse_args(argv)
    provider = config.resolve_provider()
    if provider == "openai" and not config.OPENAI_API_KEY:
        print("ERROR: LLM_PROVIDER=openai but OPENAI_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    # Read at call time by prompts.get_system_prompt(); setattr so this also
    # works on a config module that predates the flag.
    setattr(config, "PROMPT_VERSION", args.prompt)

    model = config.active_model()
    print(f"Running eval: set={args.eval_set} backend={provider} ({model}) prompt={args.prompt} "
          f"runs={args.runs}\n")
    pipeline = RagPipeline()
    cases = _load_eval(args.eval_set)
    per_case = [{"id": c["id"], "query": c["query"], "expect_refusal": c["expect_refusal"], "runs": []}
                for c in cases]

    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"--- run {run}/{args.runs}")
        for case, record in zip(cases, per_case):
            start = time.time()
            response = pipeline.answer_query(case["query"])
            latency = time.time() - start
            passed, checks = score_case(case, response)
            record["runs"].append(_run_record(response, passed, checks, latency))
            mark = "PASS" if passed else "FAIL"
            print(f"[{mark}] {case['id']}: status={response.status} conf={response.confidence} "
                  f"tools={[tc.tool_name for tc in response.tool_calls]} ({latency:.1f}s)")
            for name, ok in checks.items():
                if not ok:
                    print(f"         failed check: {name}")

    for record in per_case:
        passed_runs = sum(r["passed"] for r in record["runs"])
        record["runs_passed"] = passed_runs
        record["pass_rate"] = round(passed_runs / args.runs, 3)
        record["passed_all_runs"] = passed_runs == args.runs

    summary = summarize(cases, per_case, args.runs, provider, model, args.prompt, args.eval_set)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))

    t = summary["totals"]
    print(f"\n==> {args.eval_set} set, prompt {args.prompt}: mean pass rate {summary['mean_pass_rate']*100:.0f}% over "
          f"{args.runs} run(s); {summary['pass_all_runs']}/{len(cases)} cases passed every run.")
    if summary["check_failures"]:
        print(f"    check failures: {summary['check_failures']}")
    print(f"    statuses: {summary['status_distribution']}; refusals pre-LLM "
          f"{summary['refusals']['pre_llm']}, by model {summary['refusals']['by_model']}")
    print(f"    {t['llm_calls']} LLM calls, {t['input_tokens']} in / {t['output_tokens']} out tokens, "
          f"p50 {t['latency_sec_p50']}s, max {t['latency_sec_max']}s. Wrote {args.out}")


if __name__ == "__main__":
    main()
