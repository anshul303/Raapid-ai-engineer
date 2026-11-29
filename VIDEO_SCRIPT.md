# Walkthrough Video — Script & Steps (target 9 min)

Legend: **[SHOW]** = what's on screen · **[SAY]** = narration (read or paraphrase).

The evaluation is the centerpiece (5:00–8:00, about a third of the video). The
build sections before it set up what the eval measures, and the eval section
shows the numbers behind each design choice.

## Before recording

1. Use the hosted backend so answers take seconds: put `LLM_PROVIDER=openai` and
   `OPENAI_API_KEY` in `.env`, with `PROMPT_VERSION` unset (v4). Mention on
   camera that `auto` falls back to local Ollama with no key.
2. Refresh the saved results so the comparison table is current:
   ```bash
   .venv/bin/python -m scripts.run_eval --runs 3      # v4 -> eval_results.json
   .venv/bin/python -m scripts.run_eval --set holdout --runs 3   # -> eval_results_holdout.json
   .venv/bin/python -m scripts.run_eval --prompt v3   # -> eval_results_prompt_v3.json
   .venv/bin/python -m scripts.run_eval --prompt v1   # -> eval_results_prompt_v1.json
   .venv/bin/python -m scripts.compare_evals          # check the table renders
   ```
3. Open in tabs:
   - `ARCHITECTURE.md`
   - one clinical note and one policy doc in `data/corpus/`
   - `src/prompts.py`, `src/guardrails.py`
   - `data/eval/eval_set.json`, `docs/APPENDIX.md` §D (eval history)
4. Server ready: `.venv/bin/uvicorn app.main:app`.
5. Widen the terminal to about 120 columns so the comparison table doesn't wrap.

---

## 0:00 — Intro (~30s)

**[SAY]** "This is my submission for RAAPID's Applied AI Engineer take-home: a
grounded micro-service that queries clinical and policy documents *without
inventing facts*. Retrieval, grounding, schema enforcement and guardrails are
hand-written Python, not a framework chain, because the brief grades how these
systems fail. I'll show the build quickly, then spend most of the time on the
evaluation: every prompt and guardrail change here was driven by an eval
result, and I'll show the numbers."

## 0:30 — Architecture (~1 min)

**[SHOW]** The diagram in `ARCHITECTURE.md` §1.

**[SAY]** "The query goes to an in-memory TF-IDF retriever, scoped to the
patient it names. If nothing clears the similarity floor, we refuse *before
calling the model*. Otherwise the chunks go into a tool-calling loop, with an
ICD-10 lookup, an eligibility check and a calculator, each with a real
wall-clock timeout. The model must answer through a strict-schema
`submit_answer` call. Then a gate in code checks it: it parses, it validates,
and it's grounded. Anything that fails goes back for repair."

## 1:30 — Corpus and chunking (~30s)

**[SHOW]** `data/corpus/` and one note.

**[SAY]** "Eight synthetic documents, no real PHI. The chunks are about 600
characters with 20% overlap, so each chunk holds one clinical fact and the
overlap keeps facts on a boundary intact. A test asserts every character is
indexed. I'll come back to why that test exists when we get to the eval."

## 2:00 — Live run #1: grounded answer with a tool call (~1 min)

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; \
print(RagPipeline().answer_query('What is patient 001\'s kidney-related diagnosis and what ICD-10 code applies?').model_dump_json(indent=2))"
```

**[SAY]** "Three things to notice. Inline `[chunk_id]` citations, with
verbatim quotes. A real `icd10_lookup` call returning E11.22: the code comes
from the tool, not from memory. And status, confidence and
`missing_information`, which are what a reviewer acts on."

## 3:00 — The gate rejecting an unsourced code (~1 min)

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
are schema-valid, and the original gate accepted this. Now it's rejected with
the reason named: the quote is too short and N18.9 isn't in any source. In
the live loop that message goes back to the model for repair. The prompt
*asks* for grounding, and the code *enforces* it."

## 4:00 — Refusals (~1 min)

```bash
.venv/bin/python -c "from src.pipeline import RagPipeline; p=RagPipeline(); \
[print(q, '->', (r:=p.answer_query(q)).status, r.confidence, '|', r.missing_information) for q in \
['What are the common side effects of metformin?', 'What was patient 002\'s hemoglobin A1c at the last visit?']]"
```

**[SAY]**

- **Metformin.** "Patient 001's chart mentions metformin and 'GI side
  effects', but it never lists side effects. It refuses at confidence zero,
  and `missing_information` says what source is needed. Remember this one:
  the eval shows that earlier prompts got it wrong."
- **The A1c.** "That value exists only in *another* patient's note. Patient
  scoping means the model never sees it, so it refuses without an LLM call."
- **Confidence.** "Confidence means support for the answer returned, so every
  refusal is zero. A real partial answer gets its own `partially_answered`
  status."

---

## 5:00 — EVALUATION (~3 min, the centerpiece)

### 5:00 — What the eval checks (~30s)

**[SHOW]** `data/eval/eval_set.json`, scrolled to q1.

**[SAY]** "Ten cases. Each one says what a correct answer must contain, and
every expected field here is checked:

- **Refusal or answer:** did it refuse exactly when it should?
- **Chunk-level citations:** not just the right document, but the chunk that
  holds the deciding fact. q1 must cite the chunk with stage 3a CKD.
- **Expected values:** q1 must contain E11.22, and q5 the 100 percent
  furosemide increase. Keywords alone would pass a wrong code.
- **Tool use:** q1 must call `icd10_lookup` and q5 the calculator.
- **Refusal hygiene:** a refusal has no citations and confidence zero.

Four cases are refusal traps. Two are decided in code before the model
runs: a cross-patient A1c question, and a PII request, which must come back
as a policy refusal, not just 'not enough context'. The other two reach the
model, which is where refusals actually fail: an HCC mapping the corpus
doesn't contain, and metformin."

### 5:30 — Live eval run (~45s)

**[SHOW]** Run it and narrate while it streams (about 35 seconds):

```bash
.venv/bin/python -m scripts.run_eval --runs 1 --out /tmp/eval_live.json
```

**[SAY]** "Each line is one case: pass or fail, status, confidence and tools.
Notice q6 at zero seconds, refused before the model, and q8 and q9 refused by
the model at confidence zero. The summary counts refusals by where they
happened, because a refusal by the model is the one that can regress. The
saved run uses three repeats and reports pass^k, meaning a case only counts
if it passes every run, because outputs vary between runs."

### 6:15 — Prompt versions, compared on the same eval (~45s)

**[SHOW]**

```bash
.venv/bin/python -m scripts.compare_evals
```

**[SAY]** "This is the prompt iteration, measured. Same ten cases, three
prompt versions; `--prompt` switches the version without code changes.

- **v1** scores 80%. It failed to produce a valid structured answer on q8,
  and answered the metformin question it should have refused.
- **v3** scores 90%. It's structurally clean, but on q9 it returns 'the
  context doesn't say' labelled as a partial answer. A downstream system
  trusting that status gets a non-answer.
- **v4** scores 97%: nine of ten pass every run. q8 slipped once, a partial
  answer that only restates the premise. I left that visible rather than
  tune it away, because it's the case only an entailment check can catch.

But these ten are the cases I iterated on, so they're a regression set. The
honest number is the held-out set: seven cases written after v4 was frozen,
including the eligibility tool and two new refusal traps. v4 passes all seven
on every run. The first held-out run actually scored 90%, and the failure was
my eval spec, not the model, which is worth showing too."

### 7:00 — What the eval caught (~45s)

**[SHOW]** `docs/APPENDIX.md` §D, the eval history table.

**[SAY]** "The more useful part is what the eval caught that I would have
missed:

- **A data bug, not a model bug.** The first run was 6 out of 10. The chunker
  silently dropped 15 to 30 percent of every note, so the facts weren't
  retrievable. That's the test from the chunking section.
- **A tool bug.** The new value check caught the ICD lookup returning the
  generic E11.9 for diabetic CKD, because it took the first table match. For
  HCC coding, the unspecified code is exactly the wrong fallback.
- **A model failure that survived a prompt fix.** The first v4 run still
  failed q8 on two of three runs, by restating the question's premise. A
  single run would have missed it.
- **A bug in my own eval.** q4 required the BMI value, which the question
  never asks for. Evals are code, and they have bugs too."

### 7:45 — What this eval doesn't prove (~15s)

**[SAY]** "Ten cases over eight synthetic documents is a regression harness,
not a benchmark. It can't measure a hallucination rate. Task 2 covers how I'd
measure that for HCC codes, with clinician-adjudicated samples and an
entailment check for whether a quote actually supports the claim."

---

## 8:00 — Tests (~30s)

```bash
.venv/bin/python -m pytest -q
```

**[SAY]** "All green, with no network. The agent-loop tests drive a fake
OpenAI client through every repair path: truncated JSON, prose instead of the
tool, a fabricated chunk, a paraphrased quote, an unsourced code, and a tool
that times out. The eval scorer has its own tests too, so a scoring bug can't
quietly inflate the numbers."

## 8:30 — Safety, productionization, close (~45s)

**[SHOW]** `/docs` on the running server; `/health`.

**[SAY]** "It's a real FastAPI service. Outputs are *suggestions*: a coder
signs off before anything touches a chart or a payer, because a false HCC is
compliance exposure. Against real PHI, this would need a BAA-covered
environment, data minimization, zero-retention API terms and audit logs. In
production, this eval runs in CI as a release gate, so a prompt or model
change that drops a case doesn't ship. About $26 a month in tokens covers
50,000 charts; review labor is the real cost. Task 2 covers the deployment
call: not as-is, and here's what's gating it. Thanks."

---

## Quick-reference commands

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.demo                     # transcript: data/demo/demo_transcript.md
.venv/bin/python -m scripts.run_eval --runs 3        # v4, pass^3 -> data/eval/eval_results.json
.venv/bin/python -m scripts.run_eval --set holdout --runs 3   # held-out -> eval_results_holdout.json
.venv/bin/python -m scripts.run_eval --prompt v1     # -> data/eval/eval_results_prompt_v1.json
.venv/bin/python -m scripts.compare_evals            # side-by-side table from saved results, no API calls
.venv/bin/uvicorn app.main:app                       # /docs, /health
```

Timing on `gpt-6-luna`: 2–8s per query, and refusals before the LLM take about
0s. A single live eval run takes about 35 seconds. On local Ollama, skip the
live eval and show `compare_evals` on the saved results instead: 20s to
several minutes per query.
