# Appendix — Supporting Detail for the Architecture Note

## A. Failure-mode handling

| # | Failure mode | Handling | Test |
|---|---|---|---|
| 1 | Empty or weak retrieval | Refuse before the LLM call (`is_retrieval_sufficient`) | `test_schema_and_guardrails.py` |
| 2 | Output fails the schema (out-of-range value, unknown status, empty answer) | Pydantic error goes back to the model; repair ≤2×, else `error_invalid_output` | `test_agent_loop.py` |
| 3 | Partial or truncated JSON (output token limit hit mid-call) | Parse failure caught before validation and sent to the same repair loop | `test_truncated_json_arguments_are_repaired` |
| 4 | Ungrounded citation: made-up `chunk_id`, wrong document, paraphrased quote, quote under 3 words, uncited answer, inline marker pointing at an unretrieved chunk | `verify_citations` rejects it, then repair | `test_agent_loop.py` |
| 5 | **Unsourced fact:** an ICD-10 code or number in the answer that is in no retrieved chunk, the query, or any tool output (e.g. a "remembered" `N18.9`) | Rejected by the gate with the offending value named, then repair | `test_agent_loop.py` / guardrail tests |
| 6 | Prose instead of `submit_answer` | Detected (no function call); the model is nudged to repair | `test_plain_text_response_is_repaired` |
| 7 | `submit_answer` sent in the same turn as a domain tool | The tool runs; that submit is rejected and must be resent | `test_submit_in_same_turn_as_domain_tool_is_deferred` |
| 8 | **Tool timeout:** a real wall-clock budget, `TOOL_TIMEOUT_SECONDS` (2s default), enforced by `call_with_timeout` on a thread pool. Member `TIMEOUT` simulates a downstream that takes 3× the budget; the mock itself never raises | Becomes an error tool result the model adapts to, never a 500 | `test_tools.py`, `test_tool_timeout_is_fed_back_not_crashed` |
| 9 | Bad tool arguments or unknown tool | Error tool result | `test_agent_loop.py` |
| 10 | LLM API unavailable, rate-limited, or 5xx | Backoff with jitter (SDK retries off so the two don't multiply), then `error_llm_unavailable` (503). A bad key or unknown model gives 503 immediately | — |
| 11 | Hostile calculator input (`9**9**9`) | Caps on exponent and expression length in the AST evaluator | `test_calculator_rejects_huge_exponent` |
| 12 | Status/content mismatch (`answered` while naming a gap) | Rewritten to `partially_answered` without another model call. A `partially_answered` with no stated gap is rejected | gate tests |

Limitation of #8: Python can't kill a thread, so a hung tool keeps running in
the background. The timeout bounds the request's latency, not the work. In
production, tools would run out of process or use client-side socket timeouts.

## B. The chunking bug

The original chunker advanced each window by a fixed stride from the previous
*start*, while boundary snapping moved the *end* backward. Every snap opened a
gap, and **15–30% of every clinical note was never indexed**. That included
patient 002's PaO2/SpO2 paragraph, and the bariatric-history sentence behind a
q9 failure first blamed on "small-model over-refusal". The next window now
starts `overlap` characters before the *snapped* end.
`test_real_corpus_is_fully_indexed` asserts every non-whitespace character
lands in a chunk. The old coverage test chunked `"A" * 1000`, which has no
boundaries to snap to, so it could never fail.

Two retrieval fixes followed from the same investigation:

- **Contextual chunk headers.** Note bodies never say "Patient 002", so chunks
  after the first lost their patient identity.
- **Patient scoping plus a per-document cap.** Patient 003's decisive "denies
  active suicidal ideation" sentence ranked 7th lexically, and a 3-chunk policy
  could take every slot.

The scoping regex now also accepts "pt 2", "pt. 002", "patient #3" and
"patient no. 4"; a leading `\b` stops it matching inside words like "opt 3".

## C. Prompt changelog, v1 → v4

The full text and rationale are in `src/prompts.py` (`PROMPT_CHANGELOG`). Run
any version with `PROMPT_VERSION=v1|v2|v3|v4`, or with
`scripts.run_eval --prompt vN`.

- **v1:** "cite your sources, respond with JSON." No structure.
- **v2:**
  - Grounding became rule #1, with a negative example: don't recall ICD codes,
    call `icd10_lookup`.
  - Two refusal statuses.
  - The final answer goes through the `submit_answer` tool.
  - "Only the shown chunks exist."
- **v3**, from the first `gpt-6-luna` run:
  - Refusals carry empty citations (enforced in code).
  - A single inline `[chunk_id]` format, checked by the gate.
  - A partial-answer rule: q2 had refused outright and thrown away the
    PaO2/SpO2 finding it *could* support.
  - Quotes are checked word for word.
- **v4**, from the audit probes:
  - *"What are the common side effects of metformin?"* came back `answered`
    with an answer that said it couldn't name any. A response that a consumer
    trusts as answered but that contains no answer is the worst of both
    worlds. v4 says that context which only *mentions* the subject is not
    support, so refuse.
  - Real partial answers use `partially_answered`.
  - Every code and number must come from a chunk or a tool result.

Measured effect on the same 10-case eval: v1 70% in each of two runs (one case ended in `error_invalid_output` each time, q2 in one run and q4 in the other; q8, q9 not refused in both), v3 80% (q8, q9 given as non-answer partials), v4 100% over 3 runs. (Re-measured after the identifier guard, which takes q7 out of the model's hands for every prompt: v1 80%, v3 90%, v4 97%. See §D.)

## D. Eval history

| When | Prompt | Result | What failed |
|---|---|---|---|
| First `gpt-6-luna` run | v2 | 6/10 | q2, q3 retrieval (chunking gap, policy crowd-out); q6, q7 refusals that cited their evidence |
| After the fixes in §B and v3 | v3 | 10/10, 17.2k in / 2.9k out tokens, p50 2.9s, ≈$0.0004/query | — |
| After the audit, first v4 run | v4 | 83% over 3 runs, 8/10 every run | q8 restated the question's premise as a partial answer (2/3 runs); q4's expected value "42.3" was an eval bug (the question asks for the MEAT element, not the BMI) |
| After the premise rule + q4 fix | v4 | 100% over 3 runs, 10/10 every run; 67.2k in / 11.5k out tokens, p50 3.4s | — |
| After the identifier guard + exact-status check on q7 (this version) | v4 | 97% over 3 runs, 9/10 every run; 59.4k in / 10.5k out, p50 2.9s | q8 premise-restating partial, 1 of 3 runs. Left in, not tuned away: it is the case only an entailment check can catch |
| Held-out set, first run | v4 | 90% over 3 runs, 6/7 every run (`eval_results_holdout_first_run.json`) | h1, 2 of 3 runs: an eval-spec error. It required the member ID in the answer text, and correct answers said "the member ID on file" |
| Held-out set, h1 scored on the tool call | v4 | 100% over 3 runs, 7/7 every run; p50 1.7s | — |

Why a held-out set. The main ten were iterated on: q8 and q9 were added from
probes, and v4 was written to fix them. A 100% there says the fixes stuck,
not that the system generalises. The held-out cases were written after v4
was frozen, and nothing was changed in the prompt because of them. The one
change they prompted was to the scorer (h1), and it is recorded above.

Why the eval changed after the audit. The v3-era 10/10 was weaker than it
looked:

- The keyword checks would have passed a wrong ICD code or a wrong percentage.
- Citations were scored per document.
- Only one refusal case actually reached the model.

What changed:

- **Values checked:** `expected_values` (e.g. `E11.22`, `100%`).
- **Chunk-level citation groups:** each group must have at least one cited
  chunk, and every expected document must be cited.
- **Two new refusals that reach the model**, replacing two weak cases:
  - q8 asks for an HCC category mapping the corpus doesn't contain. It replaces
    the weather query, which never reached the model; weather is still
    covered by a unit test.
  - q9 asks for metformin side effects. It replaces the bariatric lookup,
    which is now covered by the chunk-coverage test.
- **`--runs N`**, reporting each case's pass rate and pass^k (passed in all
  k runs), because model output varies between runs.
- The q6 note now says what it actually tests: patient scoping plus the
  retrieval floor, decided before the LLM. Its top score is 0.105 against a
  0.12 floor, a narrow margin that the retrieval tests guard.

## E. Audit findings and fixes

| Finding | Fix |
|---|---|
| The gate accepted a fabricated `N18.9` with the quote `"the"` | 3-word minimum on quotes; codes and numbers must come from chunks, the query, or tool outputs |
| Refusal confidence was 0.0 before the LLM but 1.0 from the model | Confidence now means support for the returned answer; every refusal is 0.0 |
| The partial-answer cap flattened every partial to exactly 0.6 | Multiplied by 0.6 instead of clamped |
| Metformin side effects came back `answered` with no answer | Prompt v4 refusal rule, plus the `partially_answered` status |
| The eval had no value checks, document-level citations, one run | `expected_values`, chunk groups, `--runs`, pass^k |
| "pt 2" bypassed patient scoping | Broader regex, with tests |
| The PII request was refused as "insufficient context", which would flip to an answer on a chart that contains an SSN | Deterministic identifier guard before retrieval, `refused_out_of_scope`, exact-status eval check |
| `eligibility_check` was never exercised; no chart had a member ID | Synthetic member ID in patient 002's note; held-out h1 and the demo call it, scored on its arguments |
| The 100% eval was measured on the set the prompts were tuned on | Held-out set, never used for tuning |
| The tool "timeout" was a raised exception | A real wall-clock timeout |
| v1 couldn't be run | `PROMPT_VERSION` / `--prompt` |
| No recorded live run | `data/demo/demo_transcript.md` |
| Write-ups ran past 1–2 pages | Note trimmed; detail moved here |

## F. Local vs hosted latency

- **Hosted `gpt-6-luna`** (v3-era): about 2s for a single-call answer and
  4–6s with tool calls (2–3 model calls); p50 2.9s.
- **Local Ollama `gemma4:12b-mlx`** on a Mac: $0 marginal cost and all data
  stays on the machine, which suits PHI. But it takes about 20s for a simple
  answer and 2–4 minutes for multi-tool cases.
- **Refusals before the LLM** return in about 0s on either backend.
