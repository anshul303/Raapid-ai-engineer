# Architecture Note — RAAPID Grounded RAG Micro-Service

Supporting detail (failure-mode table, chunking bug, eval history, prompt
changelog, audit fixes) is in [`docs/APPENDIX.md`](docs/APPENDIX.md).

## 1. Architecture

```
query ─► TF-IDF retriever (patient-scoped, ≤3 chunks/doc, top-6)
           │ top score < 0.12 ─► refused_insufficient_context (no LLM call)
           ▼
         tool-calling loop (OpenAI gpt-6-luna, or local Ollama)
           ├─ icd10_lookup · eligibility_check · calculator  (real Python, wall-clock timeout)
           └─ submit_answer (strict JSON schema)
           ▼
         answer gate: parse ─► Pydantic ─► grounding checks
           │ fail ─► error fed back, repair ≤2× ─► else error_invalid_output
           ▼
         QueryResponse {answer w/ inline [chunk_id], citations[], tool_calls[],
                        status, confidence, missing_information, usage}
```

A FastAPI service over hand-written Python with no framework chain, because
the brief grades how these systems fail. Backends own only their wire format.
The tool registry, tool execution and the answer gate live once in
`src/agent_core.py`. State stays on the client (`store=False`), so the
provider stores no chart text.

**Chunking.** 600-character windows with 120 characters (20%) of overlap,
snapped to sentence boundaries. One clinical fact per chunk keeps TF-IDF
specific, and the overlap keeps facts that straddle a boundary intact. Chunks
are indexed with their document title, but the model quotes the raw text. A
test asserts every character of the corpus is indexed.

**Documents bigger than the context window.** Prompt size is bounded by
k × chunk size, not document size, so a 500-page chart still yields about a
2k-token prompt. Questions that need synthesis across a whole chart would add
a map-reduce pass: summarize sections, retrieve over the summaries, then drill
into the source chunks they cite.

## 2. Prompt and reasoning design

Prompts v1 through v4 live in `src/prompts.py` with a changelog, and any of
them can be run with `PROMPT_VERSION` (default `v4`). In summary:

- **v1 → v2:** grounding became rule #1, with a concrete negative example
  ("call `icd10_lookup`, don't recall codes"). The final answer moved into a
  single `submit_answer` tool call. Refusal split into insufficient-context and
  out-of-scope.
- **v2 → v3:** refusals carry no citations. Inline `[chunk_id]` markers are
  required. A partial-answer rule was added. Quotes are checked word for word.
- **v3 → v4:** driven by the audit probes. A question the context only
  *touches* (the chart mentions metformin, but not its side effects) must be
  refused, not answered with "it doesn't say". A real partial answer goes in a
  separate `partially_answered` status.

Measured on the final eval set: v1 70% (7/10), v3 80% (8/10, failing exactly the two v4-motivating refusals q8/q9), v4 100% over 3 runs (10/10 every run).

## 3. Grounding and guardrails

- **Retrieval floor:** below the similarity threshold, the service refuses
  without calling the LLM.
- **Patient scoping:** a query naming one patient ("patient 3", "pt 2",
  "patient #3") never sees another patient's note. This prevents
  cross-contamination and, with real data, limits how much PHI is exposed.
- **Answer gate** (deterministic; any failure goes back to the model for
  repair):
  - Every citation names a retrieved chunk and the right document.
  - Each quote is at least 3 words and appears verbatim in that chunk.
  - Every inline marker names a retrieved chunk.
  - Every ICD-10 code and number in the answer appears in a retrieved chunk,
    the query, or a tool output. A code the model "remembered" is rejected.
  - Refusals carry no citations.
- **Statuses:**
  - `answered`
  - `partially_answered`: applied automatically to an answer that also names
    a gap in `missing_information`
  - `refused_insufficient_context` / `refused_out_of_scope`
  - `error_invalid_output` / `error_llm_unavailable`
- **Confidence** means how well the context supports *the answer returned*.
  - It blends retrieval strength with the model's self-report.
  - Every refusal is 0.0.
  - A partial answer is multiplied by 0.6 rather than clamped, so it still
    separates strong partials from weak ones.
  - A reviewer can sort a queue by it.
- **Human in the loop:** outputs are *suggested* codes and coverage reads. A
  qualified coder signs off before anything reaches a chart or a payer
  submission. HCC capture needs MEAT judgment, and a false positive is a
  compliance and False Claims Act risk, not just a quality miss.
- **PHI, if pointed at real data:**
  - Run in a BAA-covered environment.
  - Encrypt data in transit and at rest.
  - Send the model only patient-scoped chunks, de-identified where possible.
  - Use zero-retention, no-training API terms.
  - Keep audit logs of chunk IDs and statuses, not raw query text (the API
    already avoids logging queries).
  - Use role-based access to the logs.

## 4. Evaluation

`scripts/run_eval.py` scores 10 queries (`data/eval/eval_set.json`). Each case
checks:

- whether the refusal matches the expectation
- citations at chunk level (each expected group must be cited, and every
  expected document)
- **expected values** (e.g. `E11.22`, `100%`)
- keywords
- expected tool use

Four cases are refusals. The cross-patient A1c trap is decided before the LLM
by scoping plus the retrieval floor. The PII request, the HCC-category mapping
(no mapping in the corpus) and metformin side effects all reach the model.
`--runs N` reports a per-case pass rate and pass^k (passed every run).
`--prompt` and `--out` let prompt versions be compared.

| Run | Pass rate | pass^3 | Tokens in/out | p50 latency |
|---|---|---|---|---|
| v4, gpt-6-luna, 3 runs | 100% | 10/10 | 67.2k / 11.5k (30 queries) | 3.4s |
| v3, gpt-6-luna, 1 run | 80% | — | 20.7k / 4.4k | 4.7s |
| v1, gpt-6-luna, 1 run | 70% | — | 27.3k / 8.6k | 8.4s |

A live demo transcript, including both refusal paths, is in
`data/demo/demo_transcript.md`. Unit tests, all green and with no network,
drive a fake OpenAI client through every repair path.

## 5. Known limitations

- TF-IDF is lexical, and the index is rebuilt in memory on startup.
- Confidence is a heuristic blend, not a calibrated probability.
- The gate proves a quote is *real*, not that it *supports* the claim; that
  needs an entailment or LLM-judge check. The number check catches invented
  values, not real numbers used in the wrong place.
- Patient scoping parses the query and the filename. Production would pass a
  chart ID as request metadata.
- The tool timeout bounds request latency, but Python can't kill the worker
  thread.
- Ten synthetic queries make a regression harness, not a measured
  hallucination rate.
- There is no auth or rate limiting.

## 6. Productionization inside RAAPID

- **Retrieval:** clinical embeddings, pgvector or a managed ANN index, a
  reranker, and metadata filters (chart, date of service, document type).
- **Scale (thousands of docs/day):** ingestion is embarrassingly parallel
  (batch embeddings offline). Queries are stateless, so the service scales out
  horizontally. Prompt-cache the static system prompt, and use the smallest
  model that passes eval, routing low-confidence cases to a larger one.
- **Cost and latency:** every response carries measured `usage`. In the
  v3-era measurement, a query took about 2.1k input and 360 output tokens:
  ≈$0.0004 on `gpt-6-luna` ($0.10/M in, $0.50/M out), p50 2.9s. Current v4: about 2.5k input and 430
  output tokens and 1.3 LLM calls per model-backed query (≈$0.0005), p50 3.4s. 50k charts/month is about $26 in tokens (see TASK2 §3). The
  human review step, not tokens, is the real cost.
- **Operations:** the eval in CI as a release gate; prompt, model and index
  versioned together; alerts on status mix, invalid-output rate, confidence
  and p95 latency; canary deploys with rollback as a config flip.
