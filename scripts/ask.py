"""Ask the pipeline one or more questions and print a readable view of each
QueryResponse. Made for the walkthrough video: short commands, output that
fits on screen. Run:
    .venv/bin/python -m scripts.ask "What ICD-10 code applies to patient 001's CKD?"
    .venv/bin/python -m scripts.ask --brief "q1" "q2"      # one line per query
    .venv/bin/python -m scripts.ask --json "q1"            # the full validated JSON
    .venv/bin/python -m scripts.ask --gate-demo            # hand the gate a forged answer

--gate-demo makes no LLM call: it builds the answer a confidently wrong model
would submit (an ICD-10 code no tool returned, "cited" with a one-word quote)
and shows the answer gate rejecting it with the reasons it would feed back.
"""
import argparse
import json
import shutil
import sys
import textwrap

from src import config
from src.agent_core import finalize_submission
from src.pipeline import RagPipeline

# Wrap to the terminal (honours $COLUMNS), never wider than 100 columns.
WIDTH = min(shutil.get_terminal_size((100, 24)).columns, 100)


def _wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent)


def _print_brief(r) -> None:
    llm = r.usage.llm_calls if r.usage else 0
    where = "no LLM call" if llm == 0 else f"{llm} LLM call(s)"
    print(f"{r.status:<30} conf={r.confidence:<5} {where:<14} | {r.query}")
    if r.missing_information:
        print(_wrap(f"missing: {r.missing_information}", "      "))


def _print_full(r) -> None:
    print(f"Q: {r.query}")
    print(f"status={r.status}  confidence={r.confidence}")
    print("answer:")
    print(_wrap(r.answer))
    if r.citations:
        print("citations:")
        for c in r.citations:
            print(_wrap(f'[{c.chunk_id}] "{c.quote}"'))
    if r.tool_calls:
        print("tool calls:")
        for tc in r.tool_calls:
            print(_wrap(f"{tc.tool_name}({json.dumps(tc.input)}) -> {json.dumps(tc.output)}"))
    if r.missing_information:
        print("missing_information:")
        print(_wrap(r.missing_information))
    if r.usage:
        u = r.usage
        print(f"usage: {u.llm_calls} LLM call(s), {u.input_tokens} in / {u.output_tokens} out tokens, "
              f"{u.latency_ms} ms")
    print()


def gate_demo(pipeline: RagPipeline) -> None:
    query = "What ICD-10 code applies to patient 001's kidney disease?"
    scored = pipeline.vector_store.search(query, top_k=config.TOP_K)
    chunk = next(c for c, _ in scored if c.document_id == "clinical_note_patient_001")
    forged = {
        "answer": f"The code is N18.9 [{chunk.chunk_id}].",
        "citations": [{
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "document_title": chunk.document_title,
            "quote": "the",
        }],
        "confidence": 0.95,
        "status": "answered",
        "missing_information": None,
    }
    print("Forged submit_answer (schema-valid, never returned by icd10_lookup):")
    print(_wrap(json.dumps(forged)))
    response, error = finalize_submission(forged, query, scored, [])
    print(f"\naccepted: {response is not None}")
    print("fed back to the model for repair:")
    for line in (error or "").splitlines():
        print(_wrap(line))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Ask the grounded RAG pipeline.")
    parser.add_argument("queries", nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--brief", action="store_true", help="one line per query")
    mode.add_argument("--json", action="store_true", help="full QueryResponse JSON")
    parser.add_argument("--gate-demo", action="store_true", help="show the gate rejecting a forged answer")
    args = parser.parse_args(argv)
    if not args.queries and not args.gate_demo:
        parser.error("give at least one query, or --gate-demo")

    pipeline = RagPipeline()
    if args.gate_demo:
        gate_demo(pipeline)
        return

    if config.resolve_provider() == "openai" and not config.OPENAI_API_KEY:
        print("ERROR: LLM_PROVIDER=openai but OPENAI_API_KEY not set.", file=sys.stderr)
        sys.exit(1)
    for query in args.queries:
        r = pipeline.answer_query(query)
        if args.brief:
            _print_brief(r)
        elif args.json:
            print(r.model_dump_json(indent=2))
        else:
            _print_full(r)


if __name__ == "__main__":
    main()
