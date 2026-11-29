# Walkthrough Video — Script & Steps (target 6–8 min)

Legend: **[SHOW]** = what's on screen · **[SAY]** = narration (read or paraphrase).

## Before you hit record (setup checklist)

1. **Decide the backend for recording.** Local Ollama answers can take 20s–several
   minutes per query — painful on camera. Two good options:
   - *Smoothest:* set `LLM_PROVIDER=anthropic` + your key in `.env` so live
     queries return in a few seconds. (Mention on camera that it also runs
     fully local on Ollama with no key — that's the `auto` default.)
   - *Fully local story:* keep Ollama, but **pre-warm** the model once before
     recording (run one throwaway query so it's loaded), demo only the fast
     paths live (the instant refusal + one short ICD-10 query), and show the
     already-saved `data/eval/eval_results.json` for the rest.
2. **Pre-run the eval** so `data/eval/eval_results.json` exists:
   `.venv/bin/python -m scripts.run_eval`
3. Open these in tabs/windows ready to go: a terminal in the project dir,
   `ARCHITECTURE.md`, `data/corpus/` (one clinical note + one policy doc),
   `src/prompts.py`, and `src/llm_client.py` (or `ollama_client.py`).
4. Have the server ready to start: `.venv/bin/uvicorn app.main:app`.

---

## 0:00 — Intro (~30s)

**[SHOW]** `README.md` top, or just your terminal in the repo.

**[SAY]** "Hi, this is my submission for RAAPID's Applied AI Engineer take-home.
The brief was a grounded GenAI micro-service that queries clinical and policy
documents *without inventing facts that aren't in the source*. I built it in
Python with FastAPI, and deliberately hand-wrote the retrieval, grounding,
schema-enforcement, and guardrail logic rather than hiding it in a framework —
because the assignment specifically grades understanding of how these systems
fail. Everything I show is live and runnable. Let me walk through it."

## 0:30 — Architecture in one breath (~1 min)

**[SHOW]** The ASCII diagram in `README.md` or `ARCHITECTURE.md §1`.

**[SAY]** "The flow is: a natural-language query goes to an in-memory retriever
that returns only the most relevant chunks from the ingested corpus. There's a
guardrail right here — if nothing clears a similarity threshold, we *refuse
before ever calling the model*, so there's nothing to hallucinate from. If
retrieval is good, the chunks go into a tool-calling agent loop where the model
can call real functions — an ICD-10 lookup, an eligibility check, a calculator —
and then it must return its answer through a schema-enforced JSON object with
inline citations, a confidence score, and a status. Invalid output gets fed back
and repaired. One more thing: the generation backend is pluggable — it runs on a
local Ollama model with no API key, or on hosted Claude — same logic either way."

## 1:30 — Grounding: the corpus & chunking (~1 min)

**[SHOW]** `data/corpus/` file list, open `clinical_note_patient_001.txt` and
`policy_home_oxygen_therapy.txt` briefly.

**[SAY]** "Here's the corpus — eight synthetic documents, five clinical-note
style and three policy/guideline style. Everything is fabricated — no real PHI,
which the assignment requires. These get split into ~600-character chunks with
20% overlap — small enough to keep one clinical fact per chunk so retrieval
stays specific, with overlap so a fact straddling a boundary isn't severed. The
reasoning for size and overlap, and the plan for documents larger than the
context window, is written up in the architecture note."

## 2:30 — Live run #1: a grounded answer with a tool call (~1.5 min)

**[SHOW]** Terminal. Run the demo or a single query. If running one query live:

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; import json; \
print(RagPipeline().answer_query('What ICD-10 code applies to patient 004 morbid obesity?').model_dump_json(indent=2))"
```

**[SAY]** (while it runs) "I'll ask for the ICD-10 code for patient 004's morbid
obesity. Watch the output." (when it returns) "Notice three things. First, the
answer is grounded — it only states what's in the chart. Second, there's a
**citation** pointing at the exact source chunk and document. Third — and this
is the real-tool requirement — it actually **called the `icd10_lookup`
function**; you can see the tool call and its result, `E66.01`, right in the
JSON. The model didn't recall that code from memory, it called a tool. And the
whole thing is a validated JSON object, not free text."

## 4:00 — Live run #2: the refusal / low-confidence path (~1 min)

**[SHOW]** Run the two refusal cases (the weather one is instant — pre-LLM):

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; \
r=RagPipeline().answer_query('What is tomorrow\\'s weather forecast?'); \
print(r.status, r.confidence, '-', r.answer)"
```

**[SAY]** "This is the guardrail the assignment asks to see. I ask something the
corpus can't support — tomorrow's weather. Retrieval finds nothing above
threshold, so it refuses *without* calling the model: status
`refused_insufficient_context`, confidence zero. It doesn't guess." (optionally
run the A1c cross-contamination case) "And here's a subtler one — I ask for
patient 002's A1c, which only exists in a *different* patient's note. It still
refuses rather than pulling the wrong patient's number. That confidence and
status field is exactly what a human reviewer would act on."

## 5:00 — Structured output, failure handling & tests (~1.5 min)

**[SHOW]** `src/schema.py` (the `QueryResponse` + status enum), then run tests:

```bash
.venv/bin/python -m pytest -v
```

**[SAY]** "The output contract is a Pydantic schema — confidence must be 0–1,
status must be one of a fixed set. If the model returns something invalid, the
error is fed back and it gets a bounded number of repair attempts before we fall
back to a typed error status — never a crash or a bad record. I handle five
failure modes explicitly: empty retrieval, malformed output, the model answering
in prose instead of calling the tool, a tool timeout, and the LLM backend being
unavailable. These aren't just claims — here are 30 unit tests, all green, no
network needed. The agent-loop tests use a fake client to prove the repair path
and the tool-timeout handling deterministically."

## 6:30 — Evaluation & an honest failure (~1 min)

**[SHOW]** `data/eval/eval_set.json` briefly, then `data/eval/eval_results.json`
(or the saved terminal output showing `9/10 passed`).

**[SAY]** "There's a ten-query eval set with expected documents, keywords, and
refusal and tool flags, including three refusal traps. On the local 12B model it
scores 9 out of 10. The one failure is worth showing on purpose: on a question
that *was* answerable and *was* retrieved, the small local model over-refused.
That's a real limitation — but notice it fails in the *safe* direction, a
false-negative a human catches, not a hallucination. The hosted model handles
it. An earlier run also caught a bug in my *own* eval, which I fixed — writing a
good eval is itself error-prone, which is exactly why it's runnable and
inspectable, not a one-time assertion."

## 7:30 — API, safety, productionization & close (~1 min)

**[SHOW]** Start the server, open `http://127.0.0.1:8000/docs`, fire one
`/query`. Show `/health` returning the resolved `llm_backend`.

**[SAY]** "It's a real service — here's the FastAPI endpoint and interactive
docs. A reviewer runs it with one command; with an API key it uses hosted
Claude, without one it falls back to local Ollama automatically. On safety: this
surfaces *suggested* codes for a human reviewer — a human stays in the loop
before anything touches a real chart or payer submission, because HCC capture is
a compliance risk, not just a quality one. And running locally means data never
leaves the machine, which matters for PHI. The architecture note covers the full
productionization plan — clinical embeddings, a persistent vector store,
monitoring, and a BAA-covered deployment. Task 2 has my written answers on
debugging, cost, failure modes, and the deployment call. Thanks for watching."

---

## Quick-reference command list (paste-ready)

```bash
# tests (fast, no key, no network)
.venv/bin/python -m pytest -v

# one grounded query with a tool call
.venv/bin/python -c "from src.pipeline import RagPipeline; \
print(RagPipeline().answer_query('What ICD-10 code applies to patient 004 morbid obesity?').model_dump_json(indent=2))"

# instant refusal (pre-LLM, 0s)
.venv/bin/python -c "from src.pipeline import RagPipeline; \
r=RagPipeline().answer_query('What is tomorrow weather forecast?'); print(r.status, r.confidence, '-', r.answer)"

# full scripted demo (5 queries incl. 2 refusals)
.venv/bin/python -m scripts.demo

# eval (shows 9/10)
.venv/bin/python -m scripts.run_eval

# the service
.venv/bin/uvicorn app.main:app
#   then open http://127.0.0.1:8000/docs  and  http://127.0.0.1:8000/health
```

## Timing cheat-sheet (local Ollama `gemma4:12b-mlx`, approximate)

- Empty-retrieval refusal (weather): **~0s** (never calls the model) — safe live.
- Simple ICD-10 query: **~20–30s** — OK live if pre-warmed.
- Refusal via the model (A1c trap): **~30–60s**.
- Multi-tool / long reasoning (q4-style): **up to several minutes** — show the
  saved eval result instead of running live.
- On the Anthropic backend, all of the above are **a few seconds** each.
