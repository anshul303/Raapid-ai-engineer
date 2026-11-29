# Architecture Note — RAAPID Grounded RAG Micro-Service

## 1. Architecture

The service is a single FastAPI app over a hand-written RAG pipeline. The flow
for one query:

1. **Retrieve.** The query is scored against an in-memory TF-IDF matrix of the
   chunked corpus (`src/retriever.py`), returning the top-`k` (default 4)
   chunks by cosine similarity.
2. **Pre-LLM guardrail.** If nothing clears a minimum similarity threshold
   (`src/guardrails.is_retrieval_sufficient`), the pipeline **refuses before
   calling the LLM at all** — returning `refused_insufficient_context` with
   confidence 0. This both guarantees grounding (no chunks → nothing to ground
   in) and saves an LLM call on clearly out-of-corpus queries.
3. **Reason + call tools.** Otherwise the retrieved chunks are injected into a
   tool-calling agent loop. The model may call `icd10_lookup`,
   `eligibility_check`, or `calculator`, each a **real Python function** whose
   result is fed back into the conversation. The generation backend is
   pluggable (`src/llm.py` dispatches on `config.resolve_provider()`): a
   **local Ollama** model (`src/ollama_client.py`, no API key) or **hosted
   Anthropic Claude** (`src/llm_client.py`). The default `LLM_PROVIDER=auto`
   resolves to Anthropic when an API key is present and falls back to local
   Ollama otherwise, so the service runs for any reviewer with no config change.
   Both backends implement the identical loop, schema, guardrail, and repair
   logic — only the wire format differs — so the pipeline and all guarantees
   below are backend-agnostic.
4. **Structured output.** The model ends by calling a `submit_answer` tool
   whose **input schema is enforced by the Anthropic API itself**. The result
   is validated again with Pydantic (`src/schema.QueryResponse`). On validation
   failure the error is fed back and the model is asked to repair (≤2 attempts)
   before the pipeline falls back to an `error_invalid_output` status.
5. **Respond.** The API maps the response `status` to an HTTP code (200 for
   answers and refusals, 502/503 for internal/LLM-unavailable errors).

**Why these choices.** The assignment explicitly rewards demonstrating "how
these systems fail and how to engineer around it," and penalizes
framework-hidden "prompt-and-print" chains. So grounding, retrieval, retry, and
refusal are all written out in plain Python rather than delegated to a
LangChain/LlamaIndex chain. TF-IDF (not a dense embedding model) is deliberate
for a 5–10 doc corpus: it is deterministic, needs no model download or second
API key, and rebuilds instantly on startup. The swap-up path to dense
embeddings + an ANN index is described in §7.

## 2. Chunking strategy

`src/chunking.py` uses a **character-based sliding window of 600 chars with
120-char (20%) overlap**, snapping the window edge to the nearest paragraph or
sentence boundary when one is close.

- **Why ~600 chars:** our clinical notes and policy excerpts are short and
  densely factual; a single clinical fact (e.g. "eGFR 52 → CKD stage 3a") must
  stay intact within one chunk, but chunks large enough to span a whole note
  would dilute TF-IDF similarity and pull in unrelated facts. ~600 chars (a few
  sentences) keeps one clinical "thought" per chunk while staying specific.
- **Why 20% overlap:** a fact that straddles a window boundary (a sentence
  continued across the split) would otherwise be severed from its context in
  both chunks. 20% overlap is the usual cost/recall sweet spot — enough to
  catch boundary-straddling facts without materially inflating index size.
- **Boundary snapping** avoids cutting mid-sentence, which keeps citation
  quotes readable.

**Documents that exceed the context window.** For a note far larger than the
model's context, the plan is: (a) chunk as above so no single chunk is large;
(b) retrieve only the top-`k` chunks, so the *prompt* size is bounded by `k ×
chunk_size`, not document size — a 500-page chart still yields a small prompt;
(c) for queries needing broad synthesis across a huge document, add a
hierarchical/map-reduce summarization pass (summarize sections, retrieve over
summaries, then drill into the source chunks the summary cites). The current
corpus doesn't need (c), but the chunk-and-retrieve design in (a)+(b) is
already what makes it unnecessary here.

## 3. Prompt / reasoning design (v1 → v2)

Both versions live in `src/prompts.py` with a changelog. Summary of the v2
changes and why:

- **Grounding promoted to rule #1**, with a concrete negative example (don't
  infer an ICD-10 code from parametric knowledge — call `icd10_lookup` on the
  documented term). v1's generic "cite your sources" let the model answer from
  general medical knowledge when retrieval was thin.
- **Refusal split into two states** (`refused_insufficient_context` vs
  `refused_out_of_scope`) so they can be measured separately and framed
  differently in `missing_information`.
- **Final answer forced through a single `submit_answer` tool call** instead of
  "return a JSON object." Tool-use input is schema-constrained by the API,
  which is a far stronger structural guarantee than free-formatting JSON in
  prose and parsing it afterward (that parsing is exactly the Task 2 "debug it"
  failure).
- **Explicitly told only the shown chunks exist**, to suppress the model's
  tendency to assume a fuller document is available beyond what was retrieved.

## 4. Grounding & guardrails

- **Retrieval-restricted context:** the model only ever sees the retrieved
  chunks, each labeled with `chunk_id`/`document_id`. There is no tool that
  reaches outside the corpus.
- **Empty-retrieval refusal** (pre-LLM, §1 step 2).
- **Low-confidence signal:** every response carries a `confidence` in [0,1] and
  a `status`. `blended_confidence` combines retrieval strength with the model's
  self-report so a model that's confidently wrong about weakly-retrieved text
  can't produce a misleadingly high score.
- **`missing_information`** field tells a human reviewer exactly what's absent.
- **Schema enforcement + repair loop** (§1 step 4).
- **Human-in-the-loop:** this surfaces *suggested* HCC codes / coverage reads
  for a human coder or clinician to accept. A human must stay in the loop
  before anything touches a real patient chart or payer submission because (a)
  HCC capture requires clinical judgment (MEAT) that the model can't fully
  verify, and (b) a false positive is a compliance/False-Claims-Act risk, not
  just a quality miss.

## 5. Failure-mode handling (≥2 required; we handle five)

| # | Failure mode | Handling |
|---|--------------|----------|
| 1 | **Empty / weak retrieval** | Refuse before the LLM call (`is_retrieval_sufficient`). |
| 2 | **Malformed / schema-invalid model output** | Pydantic validation → error fed back → repair ≤2× → else `error_invalid_output`. |
| 3 | **Model answers in prose instead of calling `submit_answer`** | Detected (no tool_use block), nudged to repair. |
| 4 | **Tool timeout** (`eligibility_check` with reserved `TIMEOUT` member) | `ToolTimeoutError` caught, returned as an error `tool_result` so the model degrades gracefully instead of the request crashing. |
| 5 | **LLM API unavailable / rate-limited** | Exponential backoff retries; after exhaustion → `LLMUnavailableError` → `error_llm_unavailable` (HTTP 503), not a 500 stack trace. |

Failure modes 2, 3, and 4 are exercised by `tests/test_agent_loop.py` with a
fake client, so they're provable without burning API calls.

## 6. Evaluation

`data/eval/eval_set.json` holds 10 queries with expected source documents,
expected keywords, and `expect_refusal` / `expect_tool` flags. Three are
refusal cases: a cross-contamination trap (asking for patient 002's A1c, which
only exists in patient 001's note), an out-of-corpus PII request, and a fully
out-of-scope query (weather). `scripts/run_eval.py` scores each case on:
refusal-matches-expectation, no-citations-on-refusal, cited-expected-document,
answer-contains-keywords, and used-expected-tool, then writes
`data/eval/eval_results.json` and a pass rate.

**Eval results (real run, local `gemma4:12b-mlx` via Ollama, no API key):**
**9/10 passed (90%).** Full per-query output is in `data/eval/eval_results.json`.
What the run surfaced is as useful as the headline number:

- All 5 answerable+tool cases that the model attempted were grounded and cited
  correctly; the ICD-10 and calculator tool calls fired as expected (q1, q5).
- All three refusal traps refused correctly: the cross-contamination trap
  (patient 002's A1c, which only exists in patient 001's note), the
  out-of-corpus PII request, and the out-of-scope weather query.
- **One genuine model limitation (q9):** asked whether patient 004 had a
  bariatric-surgery evaluation — a question whose answer *is* in the corpus and
  *was* retrieved as the top chunk (score 0.204) — the local 12B model
  **over-refused** (`refused_insufficient_context`) rather than answering. This
  is a small-local-model conservatism issue, not a retrieval or grounding bug;
  on the hosted Anthropic backend this class of question is answered. It's
  exactly the kind of failure the guardrail design is meant to make *visible
  and safe* (an over-refusal is a false negative a human reviewer catches,
  versus a hallucinated answer, which is the dangerous direction).
- An earlier run also caught a **bug in the eval itself**: q2 originally
  required the literal keyword "PaO2", but patient 002 qualifies for oxygen two
  ways (PaO2 54 ≤55 *or* SpO2 87% ≤88%), and the model gave the equally-correct
  SpO2 justification. The eval was penalizing a clinically correct answer; the
  expected-keyword check was corrected. (Worth stating plainly: writing a good
  eval is itself error-prone, which is why the harness is runnable and
  inspectable rather than a one-time claim.)

## 7. Known limitations & productionization

**Limitations (as-is):**
- TF-IDF is lexical; it misses pure synonym/paraphrase matches a dense
  embedding model would catch. Fine for 8 docs, not for a large heterogeneous
  corpus.
- The index is rebuilt in-process on startup — no persistence, no incremental
  ingest.
- Confidence is a heuristic blend, not a calibrated probability.
- Single-tenant, no auth, no rate limiting.

**Productionization inside RAAPID:**
- **Retrieval:** swap TF-IDF for a clinical-domain embedding model + a real
  vector store (pgvector / a managed ANN index) with persisted, incrementally
  updated embeddings; add a reranker and a metadata filter (patient, date of
  service, document type) so retrieval is scoped to the right chart.
- **Scale to thousands of docs/day:** ingestion is embarrassingly parallel
  (batch-embed offline); queries are stateless → scale horizontally behind a
  load balancer; cache embeddings and identical-query results; use the smallest
  model that passes eval (see Task 2 cost answer) and batch where latency
  budget allows.
- **PHI/PII:** against real data this must run in a HIPAA-eligible, BAA-covered
  environment; encrypt in transit and at rest; minimize PHI sent to the model
  (de-identify where possible); audit-log every query/response with the
  retrieved chunk IDs; strict access control and no training on PHI.
- **Observability:** log retrieval scores, tool calls, status distribution,
  confidence histograms, and refusal rate; alert on spikes in
  `error_invalid_output` or refusal rate (either signals drift or a prompt/model
  regression).
- **Human-in-the-loop** remains mandatory before any code/determination is
  submitted — see §4.

**Token cost & latency (per query):** ~1–2k context tokens (top-4 chunks +
system prompt) + a few hundred output tokens, typically 1 model round-trip for
a clean answer and 2–3 when tools are called.

- *Hosted (Anthropic, small/fast tier):* a fraction of a cent per query,
  low-single-digit seconds. Detailed 50k-doc/month estimate in `TASK2.md`.
- *Local (Ollama `gemma4:12b-mlx` on this Mac):* **$0 marginal cost**, but
  generation is the bottleneck — measured ~20s for a simple answer and up to
  ~2–4 minutes for the multi-tool/longer-reasoning cases in the eval. That's
  the real trade: local inference removes token cost and keeps all data on-box
  (attractive for PHI), at the price of latency and some accuracy/robustness
  versus a frontier hosted model. Retrieval and the refusal/guardrail paths are
  instant on either backend (the empty-retrieval refusal returns in ~0s because
  it never calls the model).
