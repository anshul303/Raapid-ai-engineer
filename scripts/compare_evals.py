"""Side-by-side view of saved eval runs, one column per prompt version.

Reads the result files written by scripts/run_eval.py (no API calls), so it
can be shown on camera instantly. Run:
    .venv/bin/python -m scripts.compare_evals
"""
import json
from pathlib import Path

from src import config

EVAL_DIR = config.EVAL_RESULTS_PATH.parent


def _load_runs():
    files = sorted(EVAL_DIR.glob("eval_results_prompt_*.json")) + [config.EVAL_RESULTS_PATH]
    runs = []
    for path in files:
        if path.exists():
            data = json.loads(path.read_text())
            if "prompt_version" in data:  # skip files from the pre-v4 harness
                runs.append(data)
    return sorted(runs, key=lambda d: d["prompt_version"])


def _cell(case):
    mark = "PASS" if case["passed_all_runs"] else "FAIL"
    statuses = sorted({r["status"].replace("refused_insufficient_context", "refused") for r in case["runs"]})
    return f"{mark} {case['runs_passed']}/{len(case['runs'])} {'/'.join(statuses)}"


def main():
    runs = _load_runs()
    if not runs:
        print(f"No eval results in {EVAL_DIR}. Run: python -m scripts.run_eval")
        return
    width = 38
    header = f"{'case':<5}" + "".join(f"{d['prompt_version']} ({d['runs']} run{'s' * (d['runs'] > 1)})".ljust(width) for d in runs)
    print(header)
    print("-" * len(header))
    by_version = [{c["id"]: c for c in d["results"]} for d in runs]
    for case_id in [c["id"] for c in runs[0]["results"]]:
        print(f"{case_id:<5}" + "".join(_cell(v[case_id]).ljust(width) if case_id in v else "-".ljust(width) for v in by_version))
    print("-" * len(header))
    print(f"{'mean':<5}" + "".join(f"{d['mean_pass_rate'] * 100:.0f}% pass, {d['pass_all_runs']}/{d['total_cases']} every run".ljust(width) for d in runs))
    print(f"{'p50':<5}" + "".join(f"{d['totals']['latency_sec_p50']}s, {d['totals']['llm_calls']} LLM calls".ljust(width) for d in runs))


if __name__ == "__main__":
    main()
