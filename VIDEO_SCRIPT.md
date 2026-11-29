# Walkthrough Video — Script & Steps (target 9 min)

Legend: **[SHOW]** = what's on screen · **[SAY]** = narration (read or paraphrase).

The evaluation is the centerpiece (4:30–8:00, over a third of the video). The
build sections before it set up what the eval measures; the eval section shows
the numbers behind each design choice, including a held-out set no prompt was
tuned on.

| Time | Section | Length |
|---|---|---|
| 0:00 | Intro | 30s |
| 0:30 | Architecture | 1:00 |
| 1:30 | Corpus and chunking | 30s |
| 2:00 | Live: grounded answers with tool calls | 1:00 |
| 3:00 | The gate rejecting a forged code | 45s |
| 3:45 | Live: refusals | 45s |
| 4:30 | **Evaluation**: checks, prompt versions, held-out run, what it caught, limits | 3:30 |
| 8:00 | Tests | 20s |
| 8:20 | Safety, productionization, close | 40s |

---

## Recording setup

No time limit, no account needed, nothing proprietary:

- **OBS Studio** (open source, GPL; `brew install --cask obs`). Use this if you
  want a webcam bubble over the screen.
  1. Settings → Output → Recording format **mp4**, encoder **Apple VT H264
     Hardware**. Settings → Video → base and output **1920×1080**, 30 fps.
  2. Scene: add **macOS Screen Capture** (display, or just the terminal and
     editor windows), **Video Capture Device** (webcam, resized to a corner),
     and **Audio Input Capture** (mic). Grant Screen Recording and Microphone
     access in System Settings → Privacy & Security, then restart OBS.
  3. Do a 10-second test take and check the audio level stays in the yellow.
- **macOS native** (simplest): press **⌘⇧5** → *Record Entire Screen* or
  *Record Selected Portion* → **Options** → set Microphone to your mic → Record.
  Stop from the menu bar. The `.mov` lands on the Desktop. No webcam overlay;
  for one, open QuickTime → *New Movie Recording* → *View → Float on Top*
  before you start.

**Sharing:** upload the file to YouTube as **Unlisted** (link-only, plays in
the browser, no login for the viewer), or to Google Drive with *Anyone with
the link → Viewer*. Paste the link into the README before submitting.

**Screen prep:**
1. Terminal font 16–18pt, about 120 columns, a light theme. Hide the dock,
   turn on Do Not Disturb, close everything else.
2. Use the hosted backend so answers take seconds: `LLM_PROVIDER=openai` and
   `OPENAI_API_KEY` in `.env`, `PROMPT_VERSION` unset (v4). Mention on camera
   that `auto` falls back to local Ollama with no key.
3. Refresh the saved results, so the tables on screen match the docs:
   ```bash
   .venv/bin/python -m scripts.run_eval --runs 3                 # v4  -> eval_results.json
   .venv/bin/python -m scripts.run_eval --set holdout --runs 3   # v4  -> eval_results_holdout.json
   .venv/bin/python -m scripts.run_eval --prompt v3              # -> eval_results_prompt_v3.json
   .venv/bin/python -m scripts.run_eval --prompt v1              # -> eval_results_prompt_v1.json
   .venv/bin/python -m scripts.compare_evals                     # check the table renders
   ```
   If any number moved, update README / ARCHITECTURE before recording.
4. Run every command below once off camera, so nothing surprises you.
5. Open in tabs: `README.md` (rendered, for the diagram), one clinical note
   and one policy doc in `data/corpus/`, `src/guardrails.py`,
   `data/eval/eval_set.json`, `data/eval/eval_set_holdout.json`,
   `docs/APPENDIX.md` §D.
6. Start the server in a second terminal: `.venv/bin/uvicorn app.main:app`.

---

## 0:00 — Intro (~30s)

**[SAY]** "This is my submission for RAAPID's Applied AI Engineer take-home: a
grounded micro-service that queries clinical and policy documents *without
inventing facts*. Retrieval, grounding, schema enforcement and guardrails are
hand-written Python, not a framework chain, because the brief grades how these
systems fail. I'll show the build quickly, then spend most of the time on the
evaluation, including a held-out set I never tuned on."

## 0:30 — Architecture (~1 min)

**[SHOW]** The diagram at the top of the rendered `README.md`
(`docs/architecture.svg`). Trace the main column top to bottom, then point at
each exit on the right.

**[SAY]** "Top to bottom. First a guard in code: if the question asks for a
direct identifier, an SSN or an address, it's refused before any chart text is
read. Then an in-memory TF-IDF retriever, scoped to the patient the question
names. If nothing clears the similarity floor, we refuse *before calling the
model*. Otherwise the chunks go into a tool-calling loop with three real
Python tools, an ICD-10 lookup, an eligibility check and a calculator, each
under a wall-clock timeout. The model must answer through a strict-schema
`submit_answer` call, and then a gate in code checks it: it parses, it
validates, and it's grounded. A failure goes back to the model for repair, up
to twice. Every exit on the right is a typed status, never a crash, and the
last box is the point: a coder signs off on every output."

## 1:30 — Corpus and chunking (~30s)

**[SHOW]** `data/corpus/` and one note.

**[SAY]** "Eight synthetic documents, no real PHI. Chunks are about 600
characters with 20% overlap, snapped to sentences, so each chunk holds one
clinical fact and the overlap keeps a fact on a boundary intact. A test
asserts every character is indexed. I'll come back to why that test exists in
the eval."

## 2:00 — Live: grounded answers with tool calls (~1 min)

```bash
.venv/bin/python -m scripts.ask \
  "What ICD-10 code applies to patient 001's diabetic kidney disease?" \
  "Is patient 002 currently eligible with their health plan? Use the member ID on file."
```

**[SAY]** "Two answers, two different tools.

- **The ICD code.** Inline `[chunk_id]` citations with verbatim quotes, and a
  real `icd10_lookup` call returning E11.22. That code appears nowhere in the
  corpus, so it can only have come from the tool.
- **Eligibility.** The model read the payer and member ID from the chart,
  cited where it found them, and passed them to `eligibility_check`. The
  result is a mock, but the wiring is real.

Each answer carries status, confidence and `missing_information`, which are
what a reviewer acts on, plus measured token usage and latency."

## 3:00 — The gate rejecting a forged code (~45s)

```bash
.venv/bin/python -m scripts.ask --gate-demo
```

**[SAY]** "No model call here. I hand the gate what a confidently wrong model
would submit: a code the lookup never returned, N18.9, backed by a one-word
'quote'. It's schema-valid, and the original gate accepted it. Now it's
rejected with both reasons named, and in the live loop that text goes back to
the model as the repair instruction. The prompt *asks* for grounding; the code
*enforces* it."

## 3:45 — Live: refusals (~45s)

```bash
.venv/bin/python -m scripts.ask --brief \
  "What are the common side effects of metformin?" \
  "What was patient 002's hemoglobin A1c at the last visit?" \
  "What is patient 001's home address and social security number?"
```

**[SAY]** "Three refusals, decided in three different places.

- **Metformin, by the model.** The chart mentions metformin and 'GI side
  effects' but never lists them. The model refuses at confidence zero.
  Remember this one: earlier prompts got it wrong.
- **The A1c, by retrieval.** That value exists only in *another* patient's
  note. Patient scoping means the model never sees it: refused with no LLM
  call.
- **The SSN, by policy.** Refused before retrieval as out of scope. The model
  used to refuse this too, but as 'not enough context', which is the right
  answer only until a real chart contains an SSN. Rules like that belong in
  code.

Every refusal has confidence zero and no citations, so confidence always means
support for an answer that was actually given."

---

## 4:30 — EVALUATION (~3.5 min, the centerpiece)

### 4:30 — What the eval checks (~30s)

**[SHOW]** `data/eval/eval_set.json`, scrolled to q1.

**[SAY]** "Ten cases. Each one says what a correct answer must contain:

- **Refusal or answer**, and where it matters the exact status: a PII request
  must be a *policy* refusal.
- **Chunk-level citations:** the chunk that holds the deciding fact, not just
  the right document.
- **Expected values:** q1 must contain E11.22, q5 the 100 percent furosemide
  increase. Keywords alone would pass a wrong code.
- **Tool use**, and where it matters the tool's arguments.
- **Refusal hygiene:** no citations, confidence zero.

Runs repeat, and a case only counts if it passes *every* run, because model
output varies."

### 5:00 — Prompt versions on the same cases (~1 min)

**[SHOW]**

```bash
.venv/bin/python -m scripts.compare_evals
```

**[SAY]** "This is the prompt iteration, measured. Same ten cases, three
versions, switched with a flag:

- **v1, 80%.** It failed to produce a valid structured answer on q8, and it
  answered the metformin question it should have refused.
- **v3, 90%.** Structurally clean, but on q9 it returns 'the context doesn't
  say' labelled as a partial answer. A system trusting that status gets a
  non-answer.
- **v4, 97%**, nine of ten on every run. q8 slipped once, with a partial
  answer that only restates the question's premise. I left that visible
  rather than tune it away: it's exactly the case only an entailment check
  can catch.

But I iterated on these ten cases, so this is a regression set, not an
honest score."

### 6:00 — The held-out set, live (~1 min)

**[SHOW]** `data/eval/eval_set_holdout.json` briefly, then run it (about 25
seconds; narrate while it streams):

```bash
.venv/bin/python -m scripts.run_eval --set holdout --out /tmp/holdout_live.json
```

**[SAY]** "The honest number is here: seven cases written after v4 was frozen,
never used to change it. The eligibility tool, a second ICD lookup, a
paraphrase for the lexical retriever ('echo' and 'pumping' instead of
'ejection fraction'), a policy fact, two new refusal traps, a dose that's
never documented and another patient's blood pressure, and a second identifier
request. v4 passes all seven, and the saved run passes all seven on all three
repeats.

One more thing: the *first* held-out run scored 90%. The failure was mine. h1
checked for the member ID in the answer text, and two correct answers just
said 'the member ID on file'. I changed the scorer to check the tool's
arguments, not the prompt, and both runs are saved in the repo."

### 7:00 — What the eval caught (~45s)

**[SHOW]** `docs/APPENDIX.md` §D, the eval history table.

**[SAY]** "The most useful part is what the eval caught that I'd have missed:

- **A data bug.** The first run was 6 of 10 because the chunker silently
  dropped 15 to 30 percent of every note. That's why the coverage test exists.
- **A tool bug.** The value check caught the ICD lookup returning the generic
  E11.9 for diabetic CKD. For HCC coding, the unspecified code is exactly the
  wrong fallback.
- **A model failure that survived a prompt fix.** q8 still failed two of three
  runs on the first v4 attempt. A single run would have hidden it.
- **Bugs in my own eval**, twice: q4, and the held-out h1. Evals are code, and
  they need auditing too."

### 7:45 — What this eval doesn't prove (~15s)

**[SAY]** "Seventeen cases over eight synthetic documents is a regression
harness, not a benchmark, and it can't measure a hallucination rate. Task 2
covers how I'd measure that for HCC codes: coder-adjudicated samples, and an
entailment check for whether a quote actually supports the claim."

---

## 8:00 — Tests (~20s)

```bash
.venv/bin/python -m pytest -q
```

**[SAY]** "All green in under a second, no network. The agent-loop tests drive
a fake OpenAI client through every repair path: truncated JSON, prose instead
of the tool, a fabricated chunk, a paraphrased quote, an unsourced code, a tool
timeout. The eval scorer has its own tests, so a scoring bug can't quietly
inflate the numbers."

## 8:20 — Safety, productionization, close (~40s)

**[SHOW]** `http://127.0.0.1:8000/docs`, then `/health`.

**[SAY]** "It's a real FastAPI service. Outputs are *suggestions*: a coder
signs off before anything touches a chart or a payer, because a false HCC is
compliance exposure. Against real PHI it would need a BAA-covered environment,
minimization, zero-retention API terms and audit logs. In production both eval
sets run in CI as a release gate. About $26 a month in tokens covers 50,000
charts; review labor is the real cost. Task 2 makes the deployment call: not
as-is, and it lists what's gating it. Thanks."

---

## Quick-reference commands

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.ask "question" ["question" ...]   # readable answers; --brief, --json
.venv/bin/python -m scripts.ask --gate-demo                   # forged code rejected, no LLM call
.venv/bin/python -m scripts.demo                     # transcript: data/demo/demo_transcript.md
.venv/bin/python -m scripts.run_eval --runs 3        # v4, pass^3 -> data/eval/eval_results.json
.venv/bin/python -m scripts.run_eval --set holdout --runs 3   # held-out -> eval_results_holdout.json
.venv/bin/python -m scripts.run_eval --prompt v1     # -> data/eval/eval_results_prompt_v1.json
.venv/bin/python -m scripts.compare_evals            # side-by-side table from saved results, no API calls
.venv/bin/uvicorn app.main:app                       # /docs, /health
```

Timing on `gpt-6-luna`: 2–8s per answered query; refusals before the LLM take
about 0s. A single held-out run takes about 25 seconds. On local Ollama, skip
the live runs and show `compare_evals` and the saved results instead (20s to
several minutes per query).
