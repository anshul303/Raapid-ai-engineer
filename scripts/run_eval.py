"""Eval harness: runs the pipeline against data/eval/eval_set.json and scores
each case on retrieval, refusal behavior, tool usage, and keyword grounding.

Uses OpenAI when OPENAI_API_KEY is set, else local Ollama for the LLM-dependent cases. Run:
    .venv/bin/python -m scripts.run_eval
"""
import json
import sys
import time

from src import config
from src.pipeline import RagPipeline


def _load_eval():
    return json.loads(config.EVAL_SET_PATH.read_text())


def score_case(case, response):
    checks = {}

    is_refusal = response.status in ("refused_insufficient_context", "refused_out_of_scope")
    checks["refusal_matches_expectation"] = is_refusal == case["expect_refusal"]

    cited_docs = {c.document_id for c in response.citations}
    if case["expect_refusal"]:
        # A refusal should not fabricate citations.
        checks["no_citations_on_refusal"] = len(cited_docs) == 0
    else:
        expected_docs = set(case.get("expected_document_ids", []))
        checks["cited_expected_document"] = (
            bool(expected_docs & cited_docs) if expected_docs else True
        )
        answer_lower = response.answer.lower()
        checks["answer_contains_keywords"] = all(
            kw.lower() in answer_lower for kw in case.get("expected_keywords", [])
        )

    expected_tool = case.get("expect_tool")
    if expected_tool:
        used_tools = {tc.tool_name for tc in response.tool_calls}
        checks["used_expected_tool"] = expected_tool in used_tools

    passed = all(checks.values())
    return passed, checks


def main():
    provider = config.resolve_provider()
    if provider == "openai" and not config.OPENAI_API_KEY:
        print("ERROR: LLM_PROVIDER=openai but OPENAI_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    model = config.active_model()
    print(f"Running eval on backend: {provider} ({model})\n")
    pipeline = RagPipeline()
    cases = _load_eval()
    results = []
    passed_count = 0

    for case in cases:
        start = time.time()
        response = pipeline.answer_query(case["query"])
        latency = time.time() - start
        passed, checks = score_case(case, response)
        passed_count += int(passed)
        results.append({
            "id": case["id"],
            "query": case["query"],
            "passed": passed,
            "checks": checks,
            "status": response.status,
            "confidence": response.confidence,
            "citations": [c.document_id for c in response.citations],
            "tools_used": [tc.tool_name for tc in response.tool_calls],
            "latency_sec": round(latency, 2),
            "answer": response.answer,
            "missing_information": response.missing_information,
            "llm_calls": response.usage.llm_calls if response.usage else 0,
            "input_tokens": response.usage.input_tokens if response.usage else 0,
            "output_tokens": response.usage.output_tokens if response.usage else 0,
        })
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {case['id']}: status={response.status} "
              f"conf={response.confidence} tools={[tc.tool_name for tc in response.tool_calls]} "
              f"({latency:.1f}s)")
        if not passed:
            for name, ok in checks.items():
                if not ok:
                    print(f"         failed check: {name}")

    latencies = sorted(r["latency_sec"] for r in results)
    summary = {
        "backend": provider,
        "model": model,
        "total": len(cases),
        "passed": passed_count,
        "score": round(passed_count / len(cases), 3),
        "totals": {
            "llm_calls": sum(r["llm_calls"] for r in results),
            "input_tokens": sum(r["input_tokens"] for r in results),
            "output_tokens": sum(r["output_tokens"] for r in results),
            "latency_sec_p50": latencies[len(latencies) // 2],
            "latency_sec_max": latencies[-1],
        },
        "results": results,
    }
    config.EVAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    t = summary["totals"]
    print(f"\n==> {passed_count}/{len(cases)} passed ({summary['score']*100:.0f}%). "
          f"{t['llm_calls']} LLM calls, {t['input_tokens']} in / {t['output_tokens']} out tokens, "
          f"p50 {t['latency_sec_p50']}s. Wrote {config.EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
