# Task 2 — Written Answers

These answers reference the Task 1 build; detail is in `ARCHITECTURE.md` and
`docs/APPENDIX.md`.

## 1. Debug it

**The fragile version** (the pattern the build is designed to avoid):

```python
data = json.loads(response.output_text)   # trusts the model emitted clean JSON
answer, confidence = data["answer"], data["confidence"]
```

**How it fails.** Hitting the output token limit mid-object returns
`{"answer": "EF is 35%", "citations": [{"chunk_id": "clin`, which raises
`JSONDecodeError` and an unhandled 500. A renamed field (`confidence_score`)
gives a `KeyError`. A field that is present but wrong (`"confidence": "high"`)
fails later, far from its cause.

**Detection.** 500s that correlate with longer answers or with a model or
prompt change. `status="incomplete"` names truncation directly.

**Immediate fix.** `agent_core.finalize_submission` runs parse, then Pydantic,
then grounding. Any failure goes back to the model as the tool result, is
repaired up to 2 times, then becomes a typed `error_invalid_output`.
`test_truncated_json_arguments_are_repaired` replays that exact payload.

**The underlying design flaw.** The output was treated as trusted data, not as
*an untrusted string that claims to be JSON*. Structural fix: no JSON parsed
out of prose. The answer is a strict-schema `submit_answer` tool call, and
Pydantic checks it again.

The same flaw recurred one layer up, and the audit caught it. Strict mode
guarantees *well-formed*, not *true*. The gate accepted the ICD-10 code `N18.9`
(never returned by the lookup tool) cited with the one-word quote `"the"`.
The prompt said "don't recall codes", but no code enforced it. Now quotes must
be at least 3 words, and every code and number must trace to a chunk, the
query, or a tool output. **Lesson:** every instruction that matters for
safety needs a deterministic check. The same audit moved identifier requests
(SSN, address, DOB) from a model refusal to a code guard before retrieval.

## 2. RAG vs. long-context vs. fine-tuning for HCC coding

- **RAG is the default.** HCC capture must be grounded in *this* chart and
  *current-year* guidelines, and auditable: which sentence justifies this
  code? RAG gives per-claim citations, and guidelines update by re-indexing.
- **Long-context complements RAG** for whole-chart reasoning: de-duping
  conditions across encounters, or spotting contradictions between notes.
  Cost and latency scale with tokens, and recall drops for facts in the
  middle, so retrieve the candidate sections first, then use a generous
  window.
- **Fine-tuning is for behavior, not facts:** house style, MEAT specificity
  rules, when to send a query to the provider rather than code. Never
  fine-tune to memorize codes or patient data. It pays off once there's a
  large set of labeled charts with coder rationales.

**What shifts it.** More volume makes re-index-instead-of-retrain win harder,
and makes fine-tuning a *smaller* model for cheaper calls worth it. Higher
accuracy requirements (audit and False Claims Act exposure) mean layering all
three with mandatory human review.

## 3. Cost & latency estimate

**Workload:** 50,000 charts a month, about 2,000 tokens of context, 1 LLM call
plus 1 tool call per document. Counting the tool-result turn, that's about
2,600 input and 500 output tokens per document: **130M input and 25M output
tokens a month**.

**On `gpt-6-luna`** ($0.10/M in, $0.50/M out): $13 + $12.50 ≈ **$26/month**,
about $0.0005 per chart. This matches the measured v4 eval average (2.5k in /
430 out, 1.3 calls ≈ $0.0005), and every response carries a `usage` block. A frontier
tier at 10–30× the price per token would cost hundreds a month. Human review,
not tokens, is the real cost.

**Latency:** dominated by model round-trips. The v3-era measurement was about
2s for a single call, 4–6s with a tool call, and p50 2.9s. Documents are
independent, so throughput is set by concurrency.

**Highest-leverage reduction: right-size the model.** Run the smallest tier
that passes the eval, and send only `partially_answered` or low-confidence
charts to a frontier model. That captures the 10–30× gap on the easy majority
without hurting accuracy. Secondary levers: cache the static system prompt and
policy text, cap output tokens, and keep skipping the LLM when retrieval is
empty.

## 4. Failure-mode audit

**Architecture:** patient-scoped TF-IDF retrieval, then a retrieval floor, then
the tool-calling loop, then the answer gate (parse, schema, grounding) with
repair, then typed JSON.

1. **Hallucinated or unsupported content** (a code recalled from memory, or a
   question the context only touches answered anyway). **Controls:** the
   retrieval floor, verbatim citations, every code and number traced to a
   source, the v4 rule that a passing mention is not support (the metformin
   probe), and `partially_answered`, so gaps aren't hidden under `answered`.
   **Still open:** a real quote that doesn't *entail* the claim. That needs an
   entailment or LLM-judge check (§5).
2. **Malformed structured output** (truncation, renamed field, value out of
   range). **Control:** a strict tool schema, Pydantic validation, and bounded
   repair, ending in `error_invalid_output`, never a silently bad record.
3. **Tool or dependency failure.** **Controls:** a real wall-clock budget per
   tool call (`TOOL_TIMEOUT_SECONDS`). When it's exceeded, the model gets an
   error result and degrades gracefully. LLM API errors get jittered backoff,
   then `error_llm_unavailable` (503). In production: a circuit breaker, rate
   limiting, and tools run out of process so a hung call is cancelled.

A fourth worth naming: **silent drift** after a model or prompt change.
Control: the eval runs in CI, with alerts on shifts in the status mix.

## 5. Evaluation approach (no exact-match answer key)

- **Faithfulness (no gold codes needed):** every suggested code cites chart
  text, and an LLM judge asks "does this quote justify this code under
  MEAT?", with humans auditing the judge. The Task 1 gate already enforces the
  deterministic half (verbatim quotes, codes traced to a source).
- **Expert-adjudicated sample:** certified coders label a stratified sample.
  Report **precision and recall separately**: misses are lost legitimate
  revenue, over-coding is audit exposure.
- **Inter-rater ceiling:** measure coder-to-coder agreement (Cohen's κ) first.
  The model is good enough when its agreement with coders approaches it.
- **Hallucination rate:** the share of suggested codes with no valid MEAT
  support in the cited chart. This should gate deployment.
- **Calibration:** low-confidence and `partially_answered` suggestions should
  be the error-prone ones, so the review queue can sort by confidence. That's
  why confidence means "support for the returned answer", with 0.0 on
  refusals.
- **Regression harness:** `run_eval.py` is the toy version: expected values,
  chunk-level citations, tool arguments, and pass^k over `--runs`. A
  held-out set no prompt was tuned on keeps it honest. Its first run failed
  on a bad eval spec, not a bad answer: the judge needs auditing too.

## 6. Deployment call

- **Hosting:** a container in a BAA-covered private VPC, an internal load
  balancer, autoscaling, and a BAA-covered zero-retention model endpoint.
- **Access control:** SSO/OIDC with roles; secrets in a managed store.
- **Monitoring:** structured logs of chunk IDs, tool calls, status, confidence
  and latency, with no raw query text. Alerts on the status mix (including
  the `partially_answered` rate), invalid-output rate, p95 latency, cost/day.
- **Rollback:** prompt, model and index released together and canaried, with
  the prior release kept warm so rollback is a config flip. The eval is a CI
  gate.

**Deploy as-is? No.** It's a strong demo, not a clinical system. Five things
gate real data or real users:

1. PHI handling: BAA, encryption, minimization, audit logs.
2. Clinical embeddings and scoping by chart ID. TF-IDF misses paraphrased
   evidence.
3. Authentication, authorization and rate limiting.
4. The §5 adjudicated eval showing acceptable precision, recall and
   hallucination rate.
5. A human-in-the-loop step enforced in code, so no code reaches a payer
   without a qualified reviewer's sign-off.

An internal pilot on synthetic data behind access control is fine tomorrow.
