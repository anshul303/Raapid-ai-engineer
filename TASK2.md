# Task 2 — Written Answers

These reference the Task 1 build in this repo where relevant.

## 1. Debug it

**The parsing logic.** An early version of my output handling did essentially
this (the anti-pattern I deliberately designed *out* of the final build):

```python
text = response.content[0].text
data = json.loads(text)                 # trust the model emitted clean JSON
answer = data["answer"]                 # trust the key exists
confidence = data["confidence"]         # trust the type
```

**How it fails in production.** Three real failure shapes, all observed with
LLMs:
- The model wraps the JSON in prose or a ```json fence → `json.loads` raises
  `JSONDecodeError`.
- The model returns a partial/truncated payload because it hit `max_tokens`
  mid-object → `JSONDecodeError` again, or a dict missing `citations`.
- The model renames a field (`"confidence_score"` instead of `"confidence"`),
  or returns `confidence` as the string `"high"` → `KeyError` / a type error,
  or worse, silently flows a bad value downstream.

**Detection.** In the fragile version the symptom is an unhandled 500 (or a
confidence of `"high"` sailing into a numeric comparison and throwing later,
far from the cause). You'd catch it in logs as a spike in 500s correlated with
longer answers (the truncation case) or with a model/prompt change (the renamed
field case).

**Immediate fix.** Wrap parsing, validate against a declared schema, and on
failure feed the validation error back to the model and ask it to re-emit
(bounded retries), then fall back to a typed error status instead of crashing.
That is exactly what `src/llm_client.py` + `src/schema.py` do.

**The underlying design flaw.** The real bug isn't the missing `try/except` —
it's that the model's output was treated as a trusted data structure instead of
an **untrusted string that merely claims to be JSON**. The structural fix is to
stop free-formatting JSON in prose at all and instead make the final answer a
**tool call whose input schema the API enforces** (`submit_answer`), then
*still* validate with Pydantic as defense in depth. You remove the whole class
of "the model formatted it wrong" bugs rather than patching each instance, and
you keep a repair loop for the residual cases (e.g. a value out of its allowed
range).

## 2. RAG vs. long-context vs. fine-tuning for HCC risk-adjustment coding

- **RAG** is the right default and what I'd ship first. HCC coding must be
  grounded in *this patient's* chart plus *current-year* coding guidelines, and
  it must be auditable ("which sentence justifies this code?"). RAG gives you
  per-claim citations, lets you update guidelines/policy by re-indexing (no
  retraining), and keeps the model from coding on parametric medical knowledge
  instead of documented evidence. The MEAT requirement (code only what's
  monitored/evaluated/assessed/treated this year) is fundamentally a retrieval +
  grounding problem.
- **Long-context** is a complement, not a competitor: when a single chart is
  large but you need holistic reasoning across it (de-duping conditions across
  encounters, catching a condition addressed in one note and contradicted in
  another), stuffing the whole chart in a long window avoids retrieval misses.
  The tradeoff is cost and latency scale with tokens, and "lost in the middle"
  recall degradation. Best used *with* RAG: retrieve the candidate chart
  sections, then give the model a generous window over them.
- **Fine-tuning** earns its place for **behavior and format**, not for facts:
  teaching the model RAAPID's house style, the exact MEAT/ICD-10 specificity
  rules, when to query vs. code, and consistent structured output. You do *not*
  fine-tune to memorize codes or a patient's data — that reintroduces
  hallucination and staleness. It's worth it once you have a large, high-quality
  labeled set of charts→codes with coder rationales.

**What shifts the recommendation.** As **data volume** grows, RAG's
re-index-don't-retrain economics win harder, and fine-tuning a small model to
hit accuracy at lower per-call cost becomes attractive (fine-tune the
*retriever/reader* behavior, keep facts in RAG). As **accuracy requirements**
rise (audit exposure, False Claims Act risk), you move toward **RAG + fine-tuned
format/judgment + mandatory human review**, and you add long-context for the
hard synthesis cases. The end state for a mature system is usually all three
layered, not one chosen.

## 3. Cost & latency estimate

**Stated workload:** 50,000 chart summaries/month, ~2,000 tokens context each,
1 LLM call + 1 tool call per document.

**Token math (per doc):** ~2,000 input tokens + say ~400 output tokens. The
tool call is a local function — negligible compute, no token cost beyond the
extra round-trip's tokens, which I'll fold into a ~2,600 input / ~500 output
effective total to account for the tool-result turn.

- Input: 50,000 × 2,600 = **130M input tokens/month**
- Output: 50,000 × 500 = **25M output tokens/month**

**Cost at a small/fast tier** (order-of-magnitude; use current published
Anthropic pricing for the exact model at run time — e.g. a Haiku-class model):
at roughly ~$1/M input and ~$5/M output, that's ≈ **$130 + $125 ≈ $250–$300 /
month**. At a frontier tier (~$3/M in, ~$15/M out) the same workload is ≈
**$390 + $375 ≈ $750–$800+/month**, i.e. ~3× more. These are LLM tokens only;
embeddings for retrieval are pennies and can be precomputed.

**Latency:** dominated by the LLM round-trips. A small-tier single call is
typically ~1–3s; with a tool call it's ~2 calls, so ~2–5s/doc wall-clock. Since
docs are independent, throughput is a concurrency decision, not a per-doc one —
batch/parallelize to hit the monthly volume comfortably.

**Single highest-leverage cost reduction:** **right-size the model** — use the
smallest tier that still passes the eval set, and reserve the frontier model
(via a confidence/complexity router) only for the charts where the small model
is low-confidence. That's the ~3× swing above, captured without materially
hurting accuracy because the easy majority of charts don't need the big model.
(Secondary levers: prompt-cache the static system prompt + guidelines, and cap
output tokens.)

## 4. Failure-mode audit of the Task 1 architecture

Architecture: retriever → sufficiency guardrail → Claude tool-calling loop →
schema validation/repair → typed JSON response (see `ARCHITECTURE.md`).

1. **Hallucinated / ungrounded answer** (model answers from parametric
   knowledge when retrieval is thin). **Control:** retrieval-sufficiency
   guardrail that refuses before the LLM call when nothing clears the
   similarity threshold, *plus* mandatory per-claim citations and a grounding-
   first system prompt. A reviewer can spot-check each cited quote against the
   chunk.
2. **Malformed / schema-invalid structured output** (truncation, renamed field,
   out-of-range value). **Control:** API-enforced tool input schema +
   Pydantic validation + a bounded repair loop that feeds the validation error
   back, falling through to a typed `error_invalid_output` status rather than a
   crash or a silently-bad record.
3. **Tool / dependency failure** (eligibility service times out, ICD-10 service
   down). **Control:** tool errors are caught and returned to the model as an
   error `tool_result` so it degrades gracefully ("eligibility could not be
   verified") instead of failing the whole request; LLM API failures get
   exponential-backoff retry then a distinct `error_llm_unavailable` (503).
   Add a circuit breaker + rate limiter in production so a flapping dependency
   doesn't amplify load.

(A fourth worth naming for a real deployment: **silent quality drift** after a
model/prompt change — controlled by running the eval set in CI and alerting on
refusal-rate / invalid-output-rate shifts.)

## 5. Evaluation approach (no exact-match answer key)

HCC correctness is a judgment call, so I'd evaluate on several axes rather than
a single accuracy number:

- **Grounding / faithfulness (automatable):** every suggested code must cite a
  chunk; check that the cited text actually supports the code (an LLM-as-judge
  "does this quote justify this code under MEAT?" scorer, spot-audited by
  humans). This is the hallucination-rate proxy and it *doesn't* need a gold
  code set — it checks internal consistency against the chart.
- **Expert-adjudicated sample:** certified coders label a stratified sample of
  charts; measure **precision and recall against their codes separately**.
  Recall matters for capture (missed HCCs = lost legitimate revenue); precision
  matters for compliance (over-coding = audit/FCA risk). Report them apart, not
  as one F1, because the business treats the two errors very differently.
- **Inter-rater agreement baseline:** because coders themselves disagree,
  measure human–human agreement (Cohen's κ) first and treat it as the ceiling;
  the model is "good enough" when model–coder agreement approaches coder–coder
  agreement, not when it hits 100%.
- **Hallucination rate specifically:** % of suggested codes with no valid MEAT
  support in the cited chart, measured on the audited sample — this is the
  number compliance cares about and should gate deployment.
- **Calibration:** bucket by the model's confidence and check that low-
  confidence suggestions really are the error-prone ones, so the human-review
  queue can be prioritized by confidence.
- **Regression harness:** freeze a labeled chart set and run it on every
  prompt/model change (the Task 1 `run_eval.py` is the toy version of this).

## 6. Deployment call

**How I'd deploy for RAAPID's team to use tomorrow:**
- **Hosting:** containerize the FastAPI app, run it in a HIPAA-eligible/
  BAA-covered environment (e.g. a private VPC on a cloud with a signed BAA),
  behind an internal load balancer — not public internet. Stateless app →
  horizontal autoscaling; the model API is called over the provider's
  BAA-covered endpoint.
- **Access control:** SSO/OIDC, role-based access, no anonymous access; secrets
  (API keys) in a managed secret store, never in the image or `.env` in the
  repo.
- **Monitoring/logging:** structured request/response logs capturing query,
  retrieved chunk IDs, tool calls, status, confidence, and latency (PHI-aware
  redaction/access controls on those logs); dashboards for refusal rate,
  invalid-output rate, confidence distribution, p95 latency, and cost/day;
  alerts on anomalies in any of them.
- **Rollback:** version the prompt, model ID, and index together as a release;
  deploy behind a feature flag / canary to a small % of traffic; keep the prior
  release warm so rollback is a config flip, not a redeploy. Run the eval
  harness in CI as a release gate.

**Is deploying as-is a good idea? No.** As-is it's a strong *demo*, not a
production clinical system. Before real users or real data touch it I'd want, at
minimum: (1) a BAA-covered environment and PHI handling (encryption,
minimization, audit logging) — the current build uses only synthetic data and
has none of that; (2) the retrieval upgrade (clinical embeddings + persistent
vector store + metadata scoping to the correct chart) since lexical TF-IDF will
miss paraphrased evidence on a real corpus; (3) authn/authz + rate limiting;
(4) the expert-adjudicated eval from §5 showing acceptable precision/recall and
hallucination rate; and (5) an enforced **human-in-the-loop** step so no
suggested code is submitted to a payer without a qualified reviewer signing off.
With synthetic data behind access control it's fine to pilot internally
tomorrow; with real PHI or real payer submissions, those five are gating.
