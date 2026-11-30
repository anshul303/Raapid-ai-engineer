# RAAPID Grounded RAG Micro-Service

**Grounded answers from clinical and policy documents, without inventing facts.**
Submission for RAAPID's Applied AI Engineer take-home.

> [!IMPORTANT]
> ## 🎬 [▶ Watch the 6-minute walkthrough video](https://drive.google.com/file/d/1oDL0HEGGWCw90AO5WrxrB9Jb-wi1anNf/view?usp=sharing)
> Architecture, live demo, the answer gate, refusals and the eval, narrated (1080p, Google Drive).

Retrieval, chunking, schema validation and repair, the tool-calling loop, and
refusal and confidence logic are **hand-written and visible**, not hidden in a
framework chain, because the assignment grades how these systems fail and how
you engineer around it.

| Held-out eval | Main eval (v4) | Unit tests | Cost per query | Median latency |
|:---:|:---:|:---:|:---:|:---:|
| **7/7** every run, 3 runs | **97%**, 9/10 every run | **119** passing, offline | **≈ $0.0005** | **2.9 s** |

---

## Deliverables

| Deliverable | Where |
|---|---|
| **Task 1 code** (grounded RAG micro-service) | This repo: [`src/`](src), [`app/main.py`](app/main.py), [`scripts/`](scripts), [`tests/`](tests) |
| **Architecture note** (1–2 pages): architecture, prompt and reasoning design, grounding and guardrails, eval results, known limitations, productionization | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| **Task 2 written answers**: debug it, RAG vs long-context vs fine-tuning, cost and latency, failure-mode audit, evaluation, deployment call | [`TASK2.md`](TASK2.md) |
| **Walkthrough video** (6 min, 1080p, narrated) | **[▶ Watch on Google Drive](https://drive.google.com/file/d/1oDL0HEGGWCw90AO5WrxrB9Jb-wi1anNf/view?usp=sharing)** · source: [`video/`](video) ([how it's built](video/README.md)) |
| **Eval results** | Main set: [`data/eval/eval_results.json`](data/eval/eval_results.json) · held-out: [`data/eval/eval_results_holdout.json`](data/eval/eval_results_holdout.json) · prompt baselines: [`v1`](data/eval/eval_results_prompt_v1.json), [`v3`](data/eval/eval_results_prompt_v3.json) |
| **Live end-to-end run** (includes refusals) | [`data/demo/demo_transcript.md`](data/demo/demo_transcript.md) |
| **Appendix**: failure-mode table, chunking bug, prompt changelog v1→v4, eval history, audit fixes | [`docs/APPENDIX.md`](docs/APPENDIX.md) |
| **Prompt versions** v1 → v4 with changelog | [`src/prompts.py`](src/prompts.py) |

---

## Architecture

![Request flow: identifier guard, patient-scoped TF-IDF retrieval, tool-calling agent loop, deterministic answer gate with repair, validated QueryResponse, human sign-off. Each pre-LLM check and failure exits to a typed refusal or error status.](docs/architecture.svg)

Every response is a validated `QueryResponse` JSON object with inline
`[chunk_id]` citations, verbatim quotes, the tool calls made, a `status`, a
`confidence` and a `missing_information` field:

| `status` | Meaning |
|---|---|
| `answered` | Fully supported by retrieved context |
| `partially_answered` | Supported in part; the gap is named in `missing_information`, confidence × 0.6 |
| `refused_insufficient_context` | The context doesn't answer it (decided by retrieval or by the model) |
| `refused_out_of_scope` | Off-topic, or a request for a direct identifier (refused in code before retrieval) |
| `error_invalid_output` | Still failing the answer gate after 2 repair attempts |
| `error_llm_unavailable` | Model API down after retries (HTTP 503) |

`confidence` means how well the context supports the returned answer, so it is
0.0 on every refusal.

---

## How the assignment maps to the code

| Requirement | Implementation |
|---|---|
| Ingest 5–10 synthetic documents | 8 docs in [`data/corpus/`](data/corpus): 5 clinical notes, 3 policies. No real PHI |
| Retrieve only relevant chunks | In-memory TF-IDF, patient-scoped, ≤3 chunks per document ([`src/retriever.py`](src/retriever.py)) |
| Answer strictly from context, with citations | Verbatim-quote and inline-marker checks; every code and number traced to a chunk or tool output ([`src/guardrails.py`](src/guardrails.py)) |
| A real tool call in the loop | `icd10_lookup`, `eligibility_check`, `calculator`, each under a wall-clock timeout ([`src/tools.py`](src/tools.py)) |
| Schema-enforced JSON with retry/repair | Strict `submit_answer` schema → Pydantic → grounding, repaired up to 2× ([`src/agent_core.py`](src/agent_core.py)) |
| Chunking strategy, docs over the context window | ≤600-char windows, 120 overlap, boundary-snapped; a test asserts full coverage ([`src/chunking.py`](src/chunking.py), `ARCHITECTURE.md` §1) |
| Prompt v1 → v2 iteration | v1 → v4, each measured on the same eval ([`src/prompts.py`](src/prompts.py), `APPENDIX.md` §C) |
| ≥2 failure-mode handlers | Empty retrieval, identifier requests, tool timeout, malformed or truncated JSON, rate limits, LLM outage ([`src/pipeline.py`](src/pipeline.py), `APPENDIX.md` §A) |
| Refusal / low-confidence path | Three refusal routes plus `partially_answered` |
| Confidence / missing-information signal | `confidence` and `missing_information` on every response |
| Eval set with scored results | 10 main + 7 held-out cases; `--runs N` for pass^k ([`scripts/run_eval.py`](scripts/run_eval.py)) |
| Live run including a refusal | [`data/demo/demo_transcript.md`](data/demo/demo_transcript.md), and replayed in the video |
| Human in the loop, PHI handling | `ARCHITECTURE.md` §3 |
| Token cost, latency, scale | Measured `usage` on every response; `ARCHITECTURE.md` §6, `TASK2.md` §3 |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY, or leave it empty to use local Ollama
```

| Do | Command |
|---|---|
| Run the tests (no key, no network) | `.venv/bin/python -m pytest -q` |
| Ask questions | `.venv/bin/python -m scripts.ask "What ICD-10 code applies to patient 001's diabetic kidney disease?"` |
| See the gate reject a forged answer (no LLM call) | `.venv/bin/python -m scripts.ask --gate-demo` |
| Run the end-to-end demo | `.venv/bin/python -m scripts.demo` → `data/demo/demo_transcript.md` |
| Run the eval | `.venv/bin/python -m scripts.run_eval --runs 3` |
| Run the held-out eval | `.venv/bin/python -m scripts.run_eval --set holdout --runs 3` |
| Compare prompt versions | `.venv/bin/python -m scripts.compare_evals` |
| Start the API | `.venv/bin/uvicorn app.main:app --reload` → `POST /query`, `GET /health`, docs at `/docs` |

`PROMPT_VERSION=v1|v2|v3|v4` selects the system prompt for the API, demo and
eval (`--prompt` on the eval).

### Backends

Retrieval is local (scikit-learn) and never needs a key. Generation is set by
`LLM_PROVIDER` in `.env`:

- **`auto`** (default): hosted OpenAI (`gpt-6-luna`) when `OPENAI_API_KEY` is
  set, otherwise local Ollama. The resolved backend shows at `GET /health`.
- **`openai`**: hosted, about 3 s and $0.0005 per query.
- **`ollama`**: fully local and offline. Needs a tool-capable model
  (`OLLAMA_MODEL`, default `gemma4:12b-mlx`; check with `ollama show <model>`).
  Expect tens of seconds or more per query.

Both backends share one tool registry and one answer gate
([`src/agent_core.py`](src/agent_core.py)); each client owns only its wire
format. Never commit a real key: `.env` is gitignored.

---

## Evaluation

Each case checks:
- refusal versus expectation, and the exact status where it matters
- chunk-level citations
- exact values such as `E11.22`
- keywords
- tool use, and the tool's arguments where it matters

Every run is repeated, and a case counts only if it passes **every** run.

| Run | Pass rate | Passed every run |
|---|---|---|
| v4, **held-out** (never used for tuning), 3 runs | 100% | 7/7 |
| v4, main, 3 runs | 97% | 9/10 |
| v3, main, 1 run | 90% | — |
| v1, main, 1 run | 80% | — |

The main set is what the prompts were iterated on, so it is a regression set;
the held-out set is the honest number. v4's one miss (q8, 1 of 3 runs, a
partial answer that only restates the premise) is left visible: it needs an
entailment check, not more prompt tuning. The first held-out run scored 90%
because of a wrong eval spec, not a wrong answer, and both runs are saved. See
[`docs/APPENDIX.md`](docs/APPENDIX.md) §D for the full history.

---

## Repository layout

| Path | What |
|---|---|
| [`src/pipeline.py`](src/pipeline.py) | Orchestration and the pre-LLM guards (identifier guard, retrieval floor) |
| [`src/retriever.py`](src/retriever.py), [`src/chunking.py`](src/chunking.py), [`src/corpus.py`](src/corpus.py) | Loading, chunking, patient-scoped TF-IDF retrieval |
| [`src/agent_core.py`](src/agent_core.py) | Tool registry, tool execution, the answer gate |
| [`src/openai_client.py`](src/openai_client.py), [`src/ollama_client.py`](src/ollama_client.py), [`src/llm.py`](src/llm.py) | Backends (Responses API with retry/backoff; Ollama) and the dispatcher |
| [`src/guardrails.py`](src/guardrails.py) | Identifier guard, citation and unsourced-fact checks, confidence |
| [`src/schema.py`](src/schema.py) | Pydantic `QueryResponse` and the strict `submit_answer` schema |
| [`src/tools.py`](src/tools.py) | Mock ICD-10 lookup, eligibility check, safe calculator, wall-clock timeout |
| [`src/prompts.py`](src/prompts.py) | System prompts v1 → v4 with changelog |
| [`app/main.py`](app/main.py) | FastAPI service, status → HTTP code mapping |
| [`scripts/`](scripts) | `ask.py`, `demo.py`, `run_eval.py`, `compare_evals.py` |
| [`data/corpus/`](data/corpus), [`data/eval/`](data/eval), [`data/demo/`](data/demo) | Synthetic documents, eval sets and results, recorded demo |
| [`docs/`](docs) | Architecture diagram and appendix |
| [`video/`](video) | Remotion source for the walkthrough video |
| [`tests/`](tests) | 119 unit tests, no network |

---

## Safety and scope

- **Synthetic data only.** Every patient and policy excerpt is fabricated; no
  real PHI or PII.
- **Suggestions, not decisions.** HCC codes and coverage reads are for a
  qualified reviewer to sign off, never a final submission. `ARCHITECTURE.md`
  §3 covers the human-in-the-loop point and the PHI handling real data would
  need.
- **Not deployable as-is.** [`TASK2.md`](TASK2.md) §6 lists what must be in
  place first: BAA-covered hosting, clinical embeddings, authentication and
  rate limiting, an adjudicated eval, and sign-off enforced in code.
