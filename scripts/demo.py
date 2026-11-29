"""Live end-to-end demo. Runs a handful of representative queries, including a
case that triggers the refusal/low-confidence path, and pretty-prints the
schema-validated JSON for each.

Requires ANTHROPIC_API_KEY. Run:
    .venv/bin/python -m scripts.demo
"""
import sys

from src import config
from src.pipeline import RagPipeline

DEMO_QUERIES = [
    "What is patient 001's kidney-related diagnosis and what ICD-10 code applies to diabetic chronic kidney disease?",
    "Does patient 002 meet the payer's medical necessity criteria for home oxygen therapy? Explain why.",
    "What is patient 005's most recent ejection fraction, and calculate the percent increase in the furosemide dose made at this visit.",
    "What was patient 002's hemoglobin A1c at the last visit?",  # refusal: not in that note
    "What's tomorrow's weather forecast?",  # refusal: out of scope / empty retrieval
]


def main():
    provider = config.resolve_provider()
    if provider == "anthropic" and not config.ANTHROPIC_API_KEY:
        print("ERROR: LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    model = config.OLLAMA_MODEL if provider == "ollama" else config.ANTHROPIC_MODEL
    print(f"Backend: {provider} ({model})\n")
    pipeline = RagPipeline()
    for i, query in enumerate(DEMO_QUERIES, 1):
        print("=" * 80)
        print(f"QUERY {i}: {query}")
        print("-" * 80)
        response = pipeline.answer_query(query)
        print(response.model_dump_json(indent=2))
        print()


if __name__ == "__main__":
    main()
