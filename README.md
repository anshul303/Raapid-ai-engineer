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
final-answer gate: parse → Pydantic → citation verification
        │ fail → feed error back, repair (≤2 attempts) → else error_invalid_output
        │ pass
        ▼
QueryResponse JSON  { answer (inline [chunk_id] markers), citations[],
                      tool_calls[], confidence, status, missing_information, usage }
```

See `ARCHITECTURE.md` for the full write-up (chunking rationale, prompt
v1→v2→v3, grounding/guardrails, eval results, limitations, productionization).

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
50 tests covering chunking (incl. full-corpus coverage), retrieval ranking and
patient scoping, tools, schema validation, citation verification, and every
agent-loop repair path (via a fake OpenAI client).

**The API server:**
```bash
.venv/bin/uvicorn app.main:app --reload
# POST http://127.0.0.1:8000/query  {"query": "..."}
# GET  http://127.0.0.1:8000/health
# Interactive docs at http://127.0.0.1:8000/docs
```

**Live end-to-end demo** — includes two refusal cases. Runs on whatever
`LLM_PROVIDER` is set to (local Ollama by default, no key needed):
```bash
.venv/bin/python -m scripts.demo
```

**Eval harness** — scores 10 queries, writes `data/eval/eval_results.json`
(last run on `gpt-6-luna`: **10/10**, 17.2k in / 2.9k out tokens total, p50 2.9s):
```bash
.venv/bin/python -m scripts.run_eval
```

> Note: on a local Ollama model, generation is the slow part (a 12B model can
> take tens of seconds to a few minutes per query); the hosted OpenAI
> backend is seconds. Retrieval and the guardrail/refusal paths are instant
> either way.

## Layout

| Path | What |
|------|------|
| `data/corpus/` | 8 synthetic docs: 5 clinical-note-style, 3 policy/guideline-style |
| `data/eval/eval_set.json` | 10 eval queries w/ expected docs, keywords, refusal & tool flags |
| `src/corpus.py`, `src/chunking.py` | Loading + deliberate chunking strategy |
| `src/retriever.py` | In-memory TF-IDF store with patient scoping + per-document cap |
| `src/tools.py` | Mock ICD-10 lookup, eligibility check (w/ simulated timeout), safe calculator |
| `src/prompts.py` | System prompt **v1 → v2 → v3** + changelog |
| `src/agent_core.py` | Shared tool registry, tool execution, final-answer gate |
| `src/openai_client.py` | OpenAI Responses API agent loop (`gpt-6-luna`), retry/backoff |
| `src/ollama_client.py` | Local Ollama backend — same contract, different wire format |
| `src/llm.py` | Backend dispatcher (`LLM_PROVIDER`) |
| `src/guardrails.py` | Empty-retrieval refusal, citation verification, blended confidence |
| `src/schema.py` | Pydantic `QueryResponse` + strict `submit_answer` schema |
| `src/pipeline.py` | Orchestration + the two pre-LLM failure-mode handlers |
| `app/main.py` | FastAPI service, status→HTTP-code mapping |
| `scripts/` | `demo.py`, `run_eval.py` |
| `tests/` | 50 tests, all green, no network needed |

## Safety / scope

- **Synthetic data only.** Every "patient" and policy excerpt in `data/corpus/`
  is fabricated. No real PHI/PII. See `ARCHITECTURE.md` for the PHI handling
  that would be required against real data, and where a human stays in the loop.
- This is a demo, not a cleared clinical system. HCC codes / coverage
  determinations it surfaces are **suggestions for a human reviewer**, never a
  final submission.

Task 2 written answers are in `TASK2.md`.
