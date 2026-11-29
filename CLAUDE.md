# RAAPID Take-Home — Applied AI Engineer

This repo is the submission for RAAPID's Applied AI Engineer take-home assignment. Source PDF: `project info/RAAPID_Applied_AI_Engineer_Take_Home_Assignment (1).pdf`.
Markdown transcription (read this instead of the PDF): `project info/PROBLEM_STATEMENT.md`. This is a job-application deliverable — treat it as portfolio-quality, not a throwaway script.

## Task 1 — Build (grounded RAG microservice)

Must all be demonstrable, not just described:

- Ingest 5-10 mock clinical-note/policy-style docs (synthetic only, no real PHI)
- NL query → retrieve only relevant chunks (in-memory vector store / embedding similarity is enough, no hosted vector DB needed)
- Answer strictly from retrieved context, with inline citations back to source chunk
- At least one real tool/function call wired into the reasoning loop (mock ICD-10 lookup / eligibility check / calculator) — not just described in a prompt
- Schema-enforced JSON output, validated, with a retry/repair path on parse/validation failure
- Deliberate chunking strategy (size/overlap reasoning) + a plan for docs exceeding context window
- Prompt v1 → v2 iteration documented (what changed, why)
- At least 2 explicit failure-mode handlers (empty retrieval, tool timeout, malformed JSON, rate limit, etc.)
- Refusal / low-confidence path when retrieved context doesn't support an answer
- Confidence or missing-information signal in the JSON output
- Small eval set (5-10 queries) with expected answers/citations + pass/fail or scored results runnable on demand
- At least one live end-to-end run demoed, including a case that triggers the refusal/low-confidence path
- Note on token cost, latency, and how this scales to thousands of docs/day

## Task 2 — Written answers (1-2 pages total)

1. **Debug it** — walk through a real or illustrative parsing failure in the Task 1 logic (malformed response / unexpected field / partial JSON); detection, immediate fix, and the underlying design flaw that allowed it.
2. **RAG vs long-context vs fine-tuning** for HCC risk-adjustment coding — when each applies, what shifts the recommendation as data volume/accuracy requirements change.
3. **Cost & latency estimate** for a stated workload (e.g. 50k chart summaries/month, ~2k tokens context, 1 LLM call + 1 tool call/doc), plus the single highest-leverage cost reduction.
4. **Failure-mode audit** of the Task 1 architecture — 3 realistic failure modes + specific engineering control for each.
5. **Evaluation approach** for HCC code correctness/hallucination rate, given no exact-match answer key.
6. **Deployment call** — hosting, access control, monitoring/logging, rollback plan; go/no-go on deploying as-is.

## Deliverables

- Code/repo + 1-2 page architecture note (architecture, prompt/reasoning design, grounding & guardrails, eval results, known limitations, productionization plan)
- Task 2 written answers
- 5-10 min walkthrough video (recorded outside this session)
- Eval results / supporting appendices

## Constraints

- Mock/synthetic data only — never real PHI/PII, even as examples
- Favor clear, demoable, explainable engineering over framework-hidden magic — the assignment explicitly grades "fundamental understanding of how these systems fail," so handwritten logic for grounding/guardrails/retry is worth more here than a black-box chain

## Working agreements

- Don't pause for clarifying questions on routine implementation choices — make the call and note it. Only ask when the decision is genuinely consequential (tech stack, scope cuts, destructive actions).
