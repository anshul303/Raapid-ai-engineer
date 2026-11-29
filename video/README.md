# Walkthrough video (Remotion)

A ~6-minute, 1080p walkthrough of the RAAPID take-home, built in code with
[Remotion](https://www.remotion.dev): architecture, chunking, the answer gate,
refusals, prompt iteration, the held-out eval, tests, cost and the deployment
call.

The terminal segments are **replays of real runs**, not mock-ups. Each was
captured from the actual commands against `gpt-6-luna`, with the time every
output line was printed, and is replayed at that real speed. The
captures live in `src/data/captures/*.json` and carry their capture time,
which is shown in each terminal's title bar.

## Commands

```bash
npm install
npm run dev                                   # Remotion Studio preview
npx remotion render Walkthrough out/raapid-walkthrough.mp4 --codec=h264 --crf=18
```

## How it is put together

| Path | What |
|---|---|
| `src/data/narration.json` | The script, one entry per scene. Drives captions, voiceover and scene length |
| `scripts/voiceover_openai.py` | Narration with OpenAI `gpt-4o-mini-tts` (voice `marin`), steered by delivery instructions |
| `scripts/voiceover.mjs` | `--measure` re-times scenes from the audio files; without it, a macOS `say` scratch track |
| `public/vo/*.m4a` | The voiceover, one file per scene id |
| `src/timing.ts` | Scene lengths from the audio; `cue()` times each reveal to the word it matches in the narration |
| `src/components/Terminal.tsx` | Replays a capture: types the command, prints lines at their recorded times |
| `src/scenes/*` | One component per scene |
| `src/data/chunks_policy.json` | Real chunk boundaries from `src/chunking.py`, for the chunking visual |

## Narration

The voice is OpenAI `gpt-4o-mini-tts-2025-12-15`, voice `marin`, chosen over
`cedar` from a 30-second audition. From the repo root, with `OPENAI_API_KEY`
in `.env`:

```bash
.venv/bin/python video/scripts/voiceover_openai.py --voice marin   # -> video/public/vo/<id>.m4a
(cd video && node scripts/voiceover.mjs --measure)                 # re-time scenes to the audio
```

To audition voices without touching the video:
`--scenes title,problem --preview video/out/voice-preview-<voice>.m4a`.

To use your own voice instead, record `public/vo/<id>.m4a` for each scene,
reading the `text` in `src/data/narration.json`, then run
`node scripts/voiceover.mjs --measure` and render again. Visual cues are placed
by where a phrase falls in the narration text, so they stay in step with any
reading at a steady pace.

## Re-capturing the live runs

From the repo root, with `OPENAI_API_KEY` set, re-run each terminal's command
through `video/scripts/capture.py`, which records every output line with the
time it was printed:

```bash
COLUMNS=86 .venv/bin/python video/scripts/capture.py ans_icd \
  .venv/bin/python -m scripts.ask "What ICD-10 code applies to patient 001's diabetic kidney disease?"
```

`COLUMNS` sets how `scripts/ask.py` wraps: 86 for the answers, 72 for the
gate demo.
