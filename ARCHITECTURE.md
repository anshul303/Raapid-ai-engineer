# Architecture Note — RAAPID Grounded RAG Micro-Service

## 1. Architecture

The service is a single FastAPI app over a hand-written RAG pipeline. The flow
for one query:

1. **Retrieve.** The query is scored against an in-memory TF-IDF matrix of the
   chunked corpus (`src/retriever.py`), returning the top-`k` (default 6)
   chunks by cosine similarity, under two structural rules (§2): **patient
   scoping** (a query naming a patient never sees another patient's note, and
   that patient's chart is guaranteed its slots) and a **per-document cap** (≤3)
   so a multi-chunk policy can't crowd the patient note out.
2. **Pre-LLM guardrail.** If nothing clears a minimum similarity threshold
   (`src/guardrails.is_retrieval_sufficient`), the pipeline **refuses before
   calling the LLM at all** — returning `refused_insufficient_context` with
   confidence 0. This both guarantees grounding (no chunks → nothing to ground
   in) and saves an LLM call on clearly out-of-corpus queries.
3. **Reason + call tools.** Otherwise the retrieved chunks are injected into a
   tool-calling agent loop. The model may call `icd10_lookup`,
   `eligibility_check`, or `calculator`, each a **real Python function** whose
   result is fed back into the conversation. The generation backend is
   pluggable (`src/llm.py` dispatches on `config.resolve_provider()`): **hosted
   OpenAI `gpt-6-luna`** via the Responses API (`src/openai_client.py`) or a
   **local Ollama** model (`src/ollama_client.py`, no API key). The default
   `LLM_PROVIDER=auto` resolves to OpenAI when `OPENAI_API_KEY` is set and falls
   back to Ollama otherwise. Everything that decides whether an answer is
   *acceptable* — tool registry, tool execution, the final-answer gate — lives
   once in `src/agent_core.py`; each backend owns only its wire format, so the
   two can't drift apart.
4. **Structured output + final-answer gate.** The model ends by calling a
   `submit_answer` tool declared with `strict: true`, so OpenAI constrains its
   arguments to the JSON schema at decode time. That is necessary but not
   sufficient, so every submission still passes a three-layer gate
   (`agent_core.finalize_submission`): **parse** (catches partial JSON from a
   `max_output_tokens` truncation) → **schema** (Pydantic `QueryResponse`) →
   **grounding** (`guardrails.verify_citations`: every cited `chunk_id` was
   actually retrieved, belongs to the stated document, and its quote appears
   *verbatim* in that chunk; answers carry inline `[chunk_id]` markers;
   refusals carry no citations). Any failure is fed back to the model as the
   tool result and repaired (≤2 attempts), then falls through to
   `error_invalid_output`.
5. **Respond.** The API maps the response `status` to an HTTP code (200 for
   answers and refusals, 502/503 for internal/LLM-unavailable errors).

**Why these choices.** The assignment explicitly rewards demonstrating "how
these systems fail and how to engineer around it," and penalizes
framework-hidden "prompt-and-print" chains. So grounding, retrieval, retry, and
refusal are all written out in plain Python rather than delegated to a
LangChain/LlamaIndex chain. Conversation state is kept client-side
(`store=False`) so no chart text is persisted at the provider. TF-IDF (not a
dense embedding model) is deliberate for a 5–10 doc corpus: it is deterministic, needs no model download or second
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
  quotes readable. At a paragraph break the next chunk starts cleanly on the
  new paragraph (paragraphs are natural semantic units); overlap applies to
  mid-paragraph splits.
- **A bug worth naming.** The original implementation advanced each window by
  a fixed stride from the previous *start*, while snapping moved the *end*
  backward. Every snap opened a gap: **15–30% of every clinical note was never
  indexed** — including the PaO2/SpO2 paragraph of patient 002 and the
  bariatric-history sentence that made q9 look like a "small-model
  over-refusal". The next window now starts `overlap` chars before the
  *snapped* end, and `tests/test_chunking.py::test_real_corpus_is_fully_indexed`
  asserts every non-whitespace character of the real corpus lands in a chunk.
  The old coverage test used `"A" * 1000`, which has no boundaries to snap to —
  a test that couldn't fail.
- **Contextual chunk header.** Each chunk is *indexed* as `title + text`. Note
  bodies never restate "Patient 002"; only the title does, so without the
  header every chunk but the first lost its patient identity (a patient-001
  query ranked patient-002 chunks). Only the index text changes — `chunk.text`,
  which the model sees and quotes, stays verbatim.
- **Patient scoping + diversity cap** (`VectorStore.search`): a query naming
  one patient filters other patients' notes out entirely (a cross-contamination
  control, and with real data a PHI-minimization control) and reserves slots
  for that patient's chart; no document may take more than 3 of the 6 slots.
  In production the patient ID is chunk metadata, not a filename parse.

**Documents that exceed the context window.** For a note far larger than the
model's context, the plan is: (a) chunk as above so no single chunk is large;
(b) retrieve only the top-`k` chunks, so the *prompt* size is bounded by `k ×
chunk_size`, not document size — a 500-page chart still yields a small prompt;
(c) for queries needing broad synthesis across a huge document, add a
hierarchical/map-reduce summarization pass (summarize sections, retrieve over
summaries, then drill into the source chunks the summary cites). The current
corpus doesn't need (c), but the chunk-and-retrieve design in (a)+(b) is
already what makes it unnecessary here.

## 3. Prompt / reasoning design (v1 → v2 → v3)

All three versions live in `src/prompts.py` with a changelog; v3 is live.
Summary of the v2 changes and why:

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

v2 → v3, driven by the first `gpt-6-luna` eval run (6/10 → 10/10 together with
the retrieval fixes in §2):

- **Refusals carry no citations.** On correct refusals the model cited the
  chunk that justified refusing ("the A1c here is patient 001's"). Useful to a
  human, but it broke the contract that a citation means "this supports the
  answer." That explanation now goes in `missing_information`, and the rule is
  enforced in the gate, not just requested.
- **Inline `[chunk_id]` markers** in a single specified format — the brief asks
  for *inline* citations and v2 produced them inconsistently. The gate checks
  each marker names a retrieved chunk.
- **Partial-answer rule.** q2 came back as a flat refusal with an empty answer:
  the model correctly saw the policy's 30-day/90-day criteria weren't
  documented and discarded the part it *could* answer (PaO2 54 / SpO2 87% meet
  the thresholds). v3: answer the supported part, name the gap in
  `missing_information`, lower confidence. The schema now rejects an empty
  `answer`, and the pipeline caps a partial answer's confidence at 0.6 because
  the model's self-report (~0.95) ignored its own caveat.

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

## 5. Failure-mode handling (≥2 required; we handle nine)

| # | Failure mode | Handling |
|---|--------------|----------|
| 1 | **Empty / weak retrieval** | Refuse before the LLM call (`is_retrieval_sufficient`). |
| 2 | **Schema-invalid output** (out-of-range value, unknown status, empty answer) | Pydantic → error fed back → repair ≤2× → else `error_invalid_output`. |
| 3 | **Partial / truncated JSON** (`max_output_tokens` hit mid-call) | Parse failure detected before validation and routed into the same repair loop. |
| 4 | **Ungrounded citation** (made-up `chunk_id`, wrong document, paraphrased "quote", uncited answer, inline marker to an unretrieved chunk) | `verify_citations` rejects it → repair → else `error_invalid_output`. |
| 5 | **Prose instead of `submit_answer`** | Detected (no function_call), nudged to repair. |
| 6 | **`submit_answer` in the same turn as a domain tool** (answer written before the tool result existed) | Domain tool runs; that submit is rejected and must be resent. |
| 7 | **Tool timeout / bad tool arguments / unknown tool** | Caught in `run_domain_tool` and returned as an error result — never a 500. |
| 8 | **LLM API unavailable / rate-limited / 5xx** | Backoff with jitter (SDK retries disabled so they don't multiply), request timeout from `LLM_TIMEOUT_SECONDS`; then `error_llm_unavailable` (503). Bad key / unknown model → 503 immediately, no retry. |
| 9 | **Hostile calculator input** (`9**9**9`) | Exponent and length caps in the AST evaluator. |

Modes 2–7 are exercised by `tests/test_agent_loop.py` against a fake Responses
client, so they're provable without burning API calls (50 tests total).

## 6. Evaluation

`data/eval/eval_set.json` holds 10 queries with expected source documents,
expected keywords, and `expect_refusal` / `expect_tool` flags. Three are
refusal cases: a cross-contamination trap (asking for patient 002's A1c, which
only exists in patient 001's note), an out-of-corpus PII request, and a fully
out-of-scope query (weather). `scripts/run_eval.py` scores each case on:
refusal-matches-expectation, no-citations-on-refusal, cited-expected-document,
answer-contains-keywords, and used-expected-tool, then writes
`data/eval/eval_results.json` and a pass rate.

**Eval results (live run, OpenAI `gpt-6-luna`): 10/10 passed.** 10 LLM calls
across the 8 queries that reached the model (two refusals were decided
pre-LLM), 17.2k input / 2.9k output tokens in total, p50 latency 2.9s, max 5.5s.
Per-query records — answer, `missing_information`, tools, tokens — are in
`data/eval/eval_results.json`.

How it got there is the more useful part. The first `gpt-6-luna` run scored
**6/10**, and none of the four failures was the model's fault:

- **q2, q3 — retrieval.** The chunking gap bug (§2) meant patient 002's
  oxygen values were never indexed; then policy chunks crowded out the patient
  note, and patient 003's decisive "denies active suicidal ideation" sentence
  ranked 7th lexically. Fixed by the chunking fix, contextual headers, patient
  scoping, and the diversity cap — each with a regression test.
- **q6, q7 — contract.** Correct refusals that cited the evidence for refusing.
  Fixed in prompt v3 and enforced in the gate (§3).
- **q2, again — reasoning shape.** Once the evidence was visible the model
  refused because two policy criteria were undocumented — a defensible reading
  that discarded the answerable part. Fixed with the v3 partial-answer rule; q2
  is now answered with the gap named and confidence capped at 0.6.

Two older lessons still stand: the previous local-model run's q9 failure,
blamed at the time on small-model conservatism, was actually the chunking
bug; and q2's expected keyword was once "PaO2" when "SpO2" is an equally
correct justification. Evals are code too, and they have bugs.

**What this eval doesn't prove.** Ten queries over eight synthetic documents
can't measure a hallucination rate; it's a regression harness, not a
benchmark (see TASK2 §5). Keyword checks can pass a wrong answer, so the
answers were also read by hand. Model output varies run to run (e.g. whether
q3 reports a gap in `missing_information`).

## 7. Known limitations & productionization

**Limitations (as-is):**
- TF-IDF is lexical; it misses pure synonym/paraphrase matches a dense
  embedding model would catch. Fine for 8 docs, not for a large heterogeneous
  corpus.
- The index is rebuilt in-process on startup — no persistence, no incremental
  ingest.
- Confidence is a heuristic blend, not a calibrated probability.
- Patient scoping keys off "patient NNN" in the query and the filename; a real
  system scopes by chart metadata passed in the request, never parsed from text.
- Citation verification proves a quote is *real*, not that it *supports* the
  claim — that needs an entailment/LLM-judge check (TASK2 §5).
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

**Token cost & latency (per query, measured):** ~2.1k input tokens (top-6
chunks + system prompt, replayed each turn) and ~360 output tokens per
model-backed query; 1 round-trip for a clean answer, 2–3 with tool calls.

- *Hosted (OpenAI `gpt-6-luna`, $0.10/M in, $0.50/M out):* **≈$0.0004 per
  query**, p50 2.9s. Detailed 50k-doc/month estimate in `TASK2.md`. Every
  response carries a `usage` block (calls, tokens, latency) so this is
  measured per request, not estimated.
- *Local (Ollama `gemma4:12b-mlx` on this Mac):* **$0 marginal cost**, but
  generation is the bottleneck — measured ~20s for a simple answer and up to
  ~2–4 minutes for the multi-tool/longer-reasoning cases in the eval. That's
  the real trade: local inference removes token cost and keeps all data on-box
  (attractive for PHI), at the price of latency and some accuracy/robustness
  versus a frontier hosted model. Retrieval and the refusal/guardrail paths are
  instant on either backend (the empty-retrieval refusal returns in ~0s because
  it never calls the model).
