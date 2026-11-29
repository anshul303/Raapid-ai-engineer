# Architecture Note — RAAPID Grounded RAG Micro-Service

Supporting detail (failure-mode table, chunking bug, eval history, prompt
changelog, audit fixes) is in [`docs/APPENDIX.md`](docs/APPENDIX.md).

## 1. Architecture

```
query ─► identifier guard (SSN, address, DOB, phone…) ─► refused_out_of_scope (no retrieval)
           ▼
         TF-IDF retriever (patient-scoped, ≤3 chunks/doc, top-6)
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

Measured on the main eval set: v1 80%, v3 90% (fails q9, a v4-motivating refusal), v4 97% over 3 runs (9/10 every run). The held-out set, which no prompt was tuned on, is in §4.

## 3. Grounding and guardrails

- **Identifier guard:** requests for direct identifiers (SSN, home address,
  DOB, phone, email) are refused in code before retrieval
  (`refused_out_of_scope`). The model used to refuse them as "insufficient
  context", which holds only while no chart contains an SSN.
- **Retrieval floor:** below the similarity threshold, refuse with no LLM call.
- **Patient scoping:** a query naming one patient ("patient 3", "pt 2") never
  sees another patient's note, which prevents cross-contamination and limits
  PHI exposure.
- **Answer gate** (deterministic; failures go back to the model for repair):
  every citation names a retrieved chunk and its document; each quote is ≥3
  words and verbatim; every inline marker names a retrieved chunk; every
  ICD-10 code and number appears in a chunk, the query, or a tool output (a
  "remembered" code is rejected); refusals carry no citations.
- **Statuses:** `answered`, `partially_answered` (set automatically when an
  answer names a gap in `missing_information`), `refused_insufficient_context`,
  `refused_out_of_scope`, `error_invalid_output`, `error_llm_unavailable`.
- **Confidence** is support for *the returned answer*: retrieval strength
  blended with the model's self-report, 0.0 on every refusal, ×0.6 for a
  partial. A reviewer can sort a queue by it.
- **Human in the loop:** outputs are *suggested* codes and coverage reads. A
  qualified coder signs off before anything reaches a chart or payer
  submission: HCC capture needs MEAT judgment, and a false positive is a
  compliance and False Claims Act risk.
- **PHI on real data:** BAA-covered environment; encryption in transit and at
  rest; only patient-scoped, de-identified-where-possible chunks sent to a
  zero-retention, no-training endpoint; audit logs of chunk IDs and statuses,
  not query text (the API already doesn't log queries); role-based log access.

## 4. Evaluation

`scripts/run_eval.py` checks, per case: refusal vs. expectation (and, where
set, the exact status), chunk-level citations, **expected values** (e.g.
`E11.22`), keywords, and tool use (where set, the tool's arguments).
`--runs N` reports pass rate and pass^k; `--prompt` compares versions.

The **main set** (10 cases; 4 refusals, 2 decided in code) is the one the
prompts were iterated on, so it is a regression set. The **held-out set**
(`--set holdout`, 7 cases) was written after v4 was frozen: `eligibility_check`
with the member ID from the chart, a second ICD lookup, a paraphrase probe, a
policy-only fact, two new refusal traps, and a second identifier request.

| Run | Pass rate | pass^3 | Tokens in/out | p50 latency |
|---|---|---|---|---|
| v4, held-out, 3 runs | 100% | 7/7 | 42.0k / 3.0k (21 queries) | 1.7s |
| v4, main, 3 runs | 97% | 9/10 | 59.4k / 10.5k (30 queries) | 2.9s |
| v3, main, 1 run | 90% | — | 19.2k / 3.9k | 3.1s |
| v1, main, 1 run | 80% | — | 28.1k / 8.6k | 7.6s |

The v4 miss is q8 in one run: a partial answer that only restates the
question's premise, which needs the entailment check in §5 to catch. The
first held-out run scored 90% because h1 looked for the member ID in the
answer text and failed correct answers; the scorer now checks the tool's
arguments. That was an eval fix, not a prompt change, and both runs are saved.
The live demo (`data/demo/demo_transcript.md`) shows every tool and every
refusal path; unit tests drive a fake OpenAI client through each repair path.

## 5. Known limitations

- TF-IDF is lexical; the index is rebuilt in memory on startup.
- Confidence is a heuristic blend, not a calibrated probability.
- The gate proves a quote is *real*, not that it *supports* the claim (needs
  an entailment or LLM-judge check); the number check catches invented
  values, not real ones used in the wrong place.
- Patient scoping parses the query; production would pass a chart ID.
- The tool timeout bounds latency, but Python can't kill the worker thread.
- The identifier guard is a phrase list, a backstop rather than DLP.
- 17 synthetic queries are a regression harness, not a hallucination rate.
- No auth or rate limiting.

## 6. Productionization inside RAAPID

- **Retrieval:** clinical embeddings, pgvector or a managed ANN index, a
  reranker, metadata filters (chart, date of service, document type).
- **Scale (thousands of docs/day):** ingestion is embarrassingly parallel
  (batch embeddings offline); queries are stateless, so the service scales
  out horizontally. Prompt-cache the static system prompt; run the smallest
  model that passes eval and route low-confidence cases to a larger one.
- **Cost and latency:** every response carries measured `usage`. v4 averages
  about 2.5k input / 440 output tokens and 1.3 LLM calls per model-backed
  query: ≈$0.0005 on `gpt-6-luna` ($0.10/M in, $0.50/M out), p50 2.9s. 50k
  charts/month is about $26 in tokens (TASK2 §3); human review is the real
  cost.
- **Operations:** eval in CI as a release gate (held-out set included);
  prompt, model and index versioned together; alerts on status mix,
  invalid-output rate, confidence and p95 latency; canary deploys with
  rollback as a config flip.
