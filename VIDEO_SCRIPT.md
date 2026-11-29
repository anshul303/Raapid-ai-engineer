# Walkthrough Video — Script & Steps (target 7–8 min)

Legend: **[SHOW]** = what's on screen · **[SAY]** = narration (read or paraphrase).

## Before recording

1. Use the hosted backend so answers take seconds: put `LLM_PROVIDER=openai` and
   `OPENAI_API_KEY` in `.env`, with `PROMPT_VERSION` unset (v4). Mention on
   camera that `auto` falls back to local Ollama with no key.
2. Run the eval ahead of time so the results file exists:
   `.venv/bin/python -m scripts.run_eval --runs 3`. Also have
   `data/eval/eval_results_prompt_v1.json` from `--prompt v1`.
3. Open in tabs:
   - `ARCHITECTURE.md`
   - one clinical note and one policy doc in `data/corpus/`
   - `src/prompts.py`, `src/agent_core.py`, `src/guardrails.py`
   - `data/demo/demo_transcript.md`
4. Server ready: `.venv/bin/uvicorn app.main:app`.

---

## 0:00 — Intro (~30s)

**[SAY]** "This is my submission for RAAPID's Applied AI Engineer take-home: a
grounded micro-service that queries clinical and policy documents *without
inventing facts*. Retrieval, grounding, schema enforcement and guardrails are
hand-written Python, not a framework chain, because the brief grades how these
systems fail. Everything is live."

## 0:30 — Architecture (~1 min)

**[SHOW]** The diagram in `ARCHITECTURE.md` §1.

**[SAY]** "The query goes to an in-memory TF-IDF retriever, scoped to the
patient it names. If nothing clears the similarity floor, we refuse *before
calling the model*. Otherwise the chunks go into a tool-calling loop, with an
ICD-10 lookup, an eligibility check and a calculator, each with a real
wall-clock timeout. The model must answer through a strict-schema
`submit_answer` call. Then a gate in code checks it: it parses, it validates,
and it's grounded. Anything that fails goes back for repair."

## 1:30 — Corpus and chunking (~45s)

**[SHOW]** `data/corpus/` and one note.

**[SAY]** "Eight synthetic documents, no real PHI. The chunks are about 600
characters with 20% overlap: one clinical fact per chunk, and the overlap keeps
facts on a boundary intact. A test asserts every character is indexed. That
test exists because the first chunker silently dropped 15 to 30 percent of
every note. The story is in the appendix."

## 2:15 — Live run #1: grounded answer with a tool call (~1 min)

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; \
print(RagPipeline().answer_query('What is patient 001\'s kidney-related diagnosis and what ICD-10 code applies?').model_dump_json(indent=2))"
```

**[SAY]** "Three things to notice. Inline `[chunk_id]` citations, with
verbatim quotes. A real `icd10_lookup` call returning E11.22: the code comes
from the tool, not from memory. And status, confidence and
`missing_information`, which are what a reviewer acts on."

## 3:15 — The gate rejecting an unsourced code (~1 min)

**[SHOW]** `src/guardrails.py`, then run:

```bash
.venv/bin/python -c "
from src.pipeline import RagPipeline; from src.agent_core import finalize_submission
p=RagPipeline(); sc=p.vector_store.search('patient 001 kidney ICD-10',6); c=sc[0][0]
r,e=finalize_submission({'answer':f'Code is N18.9 [{c.chunk_id}].','citations':[{'chunk_id':c.chunk_id,'document_id':c.document_id,'document_title':c.document_title,'quote':'the'}],'confidence':0.95,'status':'answered','missing_information':None},'q',sc,[])
print(r); print(e)"
```

**[SAY]** "Here I hand the gate what a confidently wrong model would produce: a
code the lookup tool never returned, backed by a one-word 'quote'. Both fields
are schema-valid, and the original gate accepted this. That was my own audit
finding. Now it's rejected with the reason named, the quote is too short and
N18.9 isn't in any source, and in the live loop that message goes back to the
model for repair. The prompt *asks* for grounding, and the code *enforces*
it."

## 4:15 — Refusals (~1 min)

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; p=RagPipeline(); \
[print(q, '->', (r:=p.answer_query(q)).status, r.confidence, '|', r.missing_information) for q in \
['What are the common side effects of metformin?', 'What was patient 002\'s hemoglobin A1c at the last visit?']]"
```

**[SAY]**

- **Metformin.** "Patient 001's chart mentions metformin and 'GI side
  effects', but it never lists side effects. Before v4 the model returned
  `answered` with an answer that said it couldn't name them. A downstream
  system trusts `answered`, so that's the worst failure. Prompt v4 says a
  passing mention isn't support. Now it refuses, confidence zero, and
  `missing_information` says what source is needed."
- **The A1c.** "That value exists only in *another* patient's note. Patient
  scoping means the model never sees it, so it refuses without an LLM call."
- **Confidence.** "Confidence means support for the answer returned, so every
  refusal is zero. A real partial answer gets its own `partially_answered`
  status."

## 5:15 — Tests and failure handling (~45s)

```bash
.venv/bin/python -m pytest -q
```

**[SAY]** "All green, no network. The agent-loop tests drive a fake OpenAI
client through every repair path: truncated JSON, prose instead of the tool,
a fabricated chunk, a paraphrased quote, an unsourced code, a submit sent
alongside a tool call, and a tool that blows its timeout. The full table is
in the appendix."

## 6:00 — Evaluation (~1 min)

**[SHOW]** `data/eval/eval_set.json`, then `eval_results.json`.

**[SAY]** "Ten queries, scored on:

- refusal behavior
- chunk-level citations
- expected values, like E11.22 and the 100 percent furosemide increase
- tool use

Four are refusal traps, and three of those actually reach the model. Over
three runs, v4 passes all ten every time; v1 gets seven out of ten. The history is the
useful part. The first run was 6 out of 10, and none of it was the model's
fault: chunking dropped text, and policy chunks crowded out the chart. Then
my audit found the old 10 out of 10 was too easy to pass. Keyword checks
would have accepted a wrong code. So the eval got stricter, and it reports
pass^k because outputs vary between runs."

## 7:00 — Safety, productionization, close (~45s)

**[SHOW]** `/docs` on the running server; `/health`.

**[SAY]** "It's a real FastAPI service. Outputs are *suggestions*: a coder
signs off before anything touches a chart or a payer, because a false HCC is
compliance exposure. Against real PHI, this would need a BAA-covered
environment, minimization, zero-retention API terms and audit logs. The note
covers scaling: about $26 a month in tokens for 50,000 charts, where review
labor is the real cost. Task 2 covers debugging, cost, failure modes and the
deployment call: not as-is, and here's what's gating it. Thanks."

---

## Quick-reference commands

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.demo                     # transcript: data/demo/demo_transcript.md
.venv/bin/python -m scripts.run_eval --runs 3
.venv/bin/python -m scripts.run_eval --prompt v1 --out data/eval/eval_results_prompt_v1.json
.venv/bin/uvicorn app.main:app                       # /docs, /health
```

Timing on `gpt-6-luna`: 2–6s per query, and refusals before the LLM take about
0s. On local Ollama, show the saved results instead: 20s to several minutes
per query.
