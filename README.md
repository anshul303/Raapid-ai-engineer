# RAAPID Grounded RAG Micro-Service

A small, demonstrable grounded-RAG service for querying unstructured clinical
and policy documents **without inventing facts that aren't in the source
material**. Built for the RAAPID Applied AI Engineer take-home.

The retrieval, chunking, schema validation/repair, tool-calling loop, and
refusal/confidence logic are all **hand-written and visible** — not hidden
inside a framework chain — because the point of the exercise is to show how
these systems fail and how you engineer around it.

## What it does

Natural-language query → retrieve only relevant chunks from an in-memory
vector store → answer **strictly** from retrieved context with inline
citations → call real tools (ICD-10 lookup / eligibility check / calculator)
inside the reasoning loop → return a **schema-validated JSON object** with a
confidence score, or **refuse** when the context doesn't support an answer.

## Architecture at a glance

```
query
  │
  ▼
TF-IDF retriever (in-memory, patient-scoped,  ──►  guardrail: is retrieval sufficient?
  ≤3 chunks per document)                           │ no → refuse (no LLM call)
  │ yes                                             ▼
  ▼                                          refused_insufficient_context
gpt-6-luna tool-calling agent loop (OpenAI Responses API)
  ├─ icd10_lookup / eligibility_check / calculator  (real function calls)
  └─ submit_answer  (strict JSON schema, enforced at decode time)
        │
        ▼
final-answer gate: parse → Pydantic → grounding
   (verbatim ≥3-word quotes, inline markers, every code/number traced to a chunk/tool output)
        │ fail → feed error back, repair (≤2 attempts) → else error_invalid_output
        │ pass
        ▼
QueryResponse JSON  { answer (inline [chunk_id] markers), citations[],
                      tool_calls[], confidence, status, missing_information, usage }
```

`status` is one of `answered`, `partially_answered` (an answer that also names
a gap in `missing_information`), `refused_insufficient_context`,
`refused_out_of_scope`, `error_invalid_output`, or `error_llm_unavailable`.
`confidence` means how well the context supports the returned answer: 0.0 for
every refusal, and multiplied by 0.6 for a partial answer.

See `ARCHITECTURE.md` for the 2-page note, and `docs/APPENDIX.md` for the
failure-mode table, chunking bug, prompt changelog v1→v4, eval history and
audit fixes.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Retrieval is **local** (TF-IDF via scikit-learn) and never needs an API key.
The **generation backend is pluggable** via `LLM_PROVIDER` in `.env`:

- **`auto` (default) — just works.** Uses hosted OpenAI (`gpt-6-luna`) if
  `OPENAI_API_KEY` is set, otherwise falls back to local Ollama. A reviewer
  with a key runs it with their key; a reviewer without one runs it locally —
  no config change needed either way. The resolved backend is shown at
  `GET /health` and printed by the demo/eval scripts.
- **`ollama` — force fully local, no API key.** Needs the Ollama app running
  with a tool-capable model pulled. This repo is configured for
  `gemma4:12b-mlx`; set `OLLAMA_MODEL` to whatever you have (it must advertise
  the `tools` capability — check with `ollama show <model>`). Runs offline.
- **`openai` — force hosted.** Needs `OPENAI_API_KEY=...` in `.env`; model is
  `OPENAI_MODEL` (default `gpt-6-luna`). ~3s/query, ≈$0.0004/query.

> Bring your own key: never commit a real `OPENAI_API_KEY`. `.env` is
> gitignored; `.env.example` ships the empty variable names. Each user supplies
> their own key (or uses Ollama).

Both backends share one tool registry and one final-answer gate
(`src/agent_core.py`); each client file owns only its wire format.

## Run

**Unit tests (no API key, no network):**
```bash
.venv/bin/python -m pytest -q
```
All green. They cover:

- chunking, including full-corpus coverage
- retrieval ranking and patient scoping ("patient 3", "pt 2")
- tools, including the wall-clock timeout
- schema validation, and the citation and unsourced-fact checks
- every agent-loop repair path, via a fake OpenAI client

**The API server:**
```bash
.venv/bin/uvicorn app.main:app --reload
# POST http://127.0.0.1:8000/query  {"query": "..."}
# GET  http://127.0.0.1:8000/health
# Interactive docs at http://127.0.0.1:8000/docs
```

**Live end-to-end demo** includes a refusal before the LLM and one by the
model. It runs on whatever `LLM_PROVIDER` resolves to, and the last recorded
run is in `data/demo/demo_transcript.md`:
```bash
.venv/bin/python -m scripts.demo
```

**Eval harness.** It scores 10 queries on refusal, chunk-level citations,
expected values (e.g. `E11.22`), keywords and tool use, and writes
`data/eval/eval_results.json`. Latest v4 result on `gpt-6-luna`: **97% over 3 runs (9/10 every run)**, p50 2.9s; v1 scores 80% and v3 90% on the same set. The one miss is q8 in 1 of 3 runs (a premise-restating partial answer), a known model variance documented in `docs/APPENDIX.md` §D rather than tuned away.

The 10 main cases are the ones the prompts were iterated on, so they are a
regression set, not an unbiased score. A separate **held-out set** of 7 cases
(`data/eval/eval_set_holdout.json`) was written after v4 was frozen and never
used to change the prompt. It covers `eligibility_check`, a second ICD lookup,
a paraphrase probe, a policy-only fact, two new refusal traps and a second
identifier request. v4 scores **100% over 3 runs (7/7 every run)**. The first
held-out run scored 90%, caused by a wrong eval spec rather than a wrong
answer (§D); both results are saved.
```bash
.venv/bin/python -m scripts.run_eval                      # one run, prompt v4
.venv/bin/python -m scripts.run_eval --runs 3             # pass rate + pass^k per case
.venv/bin/python -m scripts.run_eval --set holdout --runs 3 # held-out cases, never used for tuning
.venv/bin/python -m scripts.run_eval --prompt v1 --out data/eval/eval_results_prompt_v1.json
.venv/bin/python -m scripts.compare_evals                # v1 vs v3 vs v4 side by side, from saved results
```
`PROMPT_VERSION=v1|v2|v3|v4` selects the system prompt for the demo and the
API as well.

> Note: on a local Ollama model, generation is the slow part (a 12B model can
> take tens of seconds to a few minutes per query); the hosted OpenAI
> backend is seconds. Retrieval and the guardrail/refusal paths are instant
> either way.

## Layout

| Path | What |
|------|------|
| `data/corpus/` | 8 synthetic docs: 5 clinical-note-style, 3 policy/guideline-style |
| `data/eval/eval_set.json` | 10 eval queries: expected chunk groups, documents, values, keywords, refusal & tool flags |
| `data/eval/eval_set_holdout.json` | 7 held-out queries, written after v4 was frozen |
| `data/demo/demo_transcript.md` | Recorded live demo run (incl. refusals) |
| `docs/APPENDIX.md` | Failure-mode table, chunking bug, prompt changelog, eval history, audit fixes |
| `src/corpus.py`, `src/chunking.py` | Loading + deliberate chunking strategy |
| `src/retriever.py` | In-memory TF-IDF store with patient scoping + per-document cap |
| `src/tools.py` | Mock ICD-10 lookup, eligibility check, safe calculator; wall-clock tool timeout |
| `src/prompts.py` | System prompts **v1 → v4** + changelog, selected by `PROMPT_VERSION` |
| `src/agent_core.py` | Shared tool registry, tool execution, final-answer gate |
| `src/openai_client.py` | OpenAI Responses API agent loop (`gpt-6-luna`), retry/backoff |
| `src/ollama_client.py` | Local Ollama backend — same contract, different wire format |
| `src/llm.py` | Backend dispatcher (`LLM_PROVIDER`) |
| `src/guardrails.py` | Direct-identifier guard, retrieval floor, citation + unsourced-fact checks, confidence |
| `src/schema.py` | Pydantic `QueryResponse` + strict `submit_answer` schema |
| `src/pipeline.py` | Orchestration + the two pre-LLM failure-mode handlers |
| `app/main.py` | FastAPI service, status→HTTP-code mapping |
| `scripts/` | `demo.py`, `run_eval.py`, `compare_evals.py` |
| `tests/` | Unit tests, all green, no network needed |

## Safety / scope

- **Synthetic data only.** Every "patient" and policy excerpt in `data/corpus/`
  is fabricated. No real PHI/PII. See `ARCHITECTURE.md` for the PHI handling
  that would be required against real data, and where a human stays in the loop.
- This is a demo, not a cleared clinical system. HCC codes / coverage
  determinations it surfaces are **suggestions for a human reviewer**, never a
  final submission.

Task 2 written answers are in `TASK2.md`.
