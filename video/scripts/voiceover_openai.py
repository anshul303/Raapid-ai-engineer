"""Narrate the video with OpenAI text-to-speech (gpt-4o-mini-tts).

Run from the repo root (needs OPENAI_API_KEY in .env):

    # audition: first scenes only, one file to listen to
    .venv/bin/python video/scripts/voiceover_openai.py --voice marin --scenes title,problem \
        --preview video/out/voice-preview-marin.m4a

    # full narration -> video/public/vo/<id>.m4a, then re-time the scenes
    .venv/bin/python video/scripts/voiceover_openai.py --voice marin
    (cd video && node scripts/voiceover.mjs --measure)
"""
import argparse
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
MODEL = "gpt-4o-mini-tts-2025-12-15"

INSTRUCTIONS = """Voice: a calm, confident senior engineer walking a hiring panel through their own project.
Tone: clear, warm and precise. Matter-of-fact, never salesy or dramatic.
Pacing: measured and steady, slightly brisk; a short natural pause at the end of each sentence.
Emphasis: land lightly on the key word of each claim, such as numbers, "never", "code", "honest".
Pronunciation: say acronyms letter by letter (T-F-I-D-F, B-A-A, C-I, I-D). Say "RAAPID" as "rapid".
Say "JSON" as "jay-son". Say "E11.22" as "E eleven point two two"."""

# Spell out what the model could misread; captions keep the written form.
SPOKEN = [
    (r"E11\.22", "E eleven point two two"),
    (r"\bA1c\b", "A one C"),
]


def spoken(text: str) -> str:
    for pattern, replacement in SPOKEN:
        text = re.sub(pattern, replacement, text)
    return text


PCM_RATE = 24000  # the API's raw PCM output: 24 kHz, 16-bit, mono


def synthesize(client: OpenAI, voice: str, text: str, out_wav: Path) -> None:
    # Raw PCM, wrapped in a WAV header here: the API's streamed WAV carries a
    # placeholder length that breaks joining and some decoders.
    response = client.audio.speech.create(
        model=MODEL, voice=voice, input=spoken(text), instructions=INSTRUCTIONS, response_format="pcm"
    )
    write_wav(out_wav, response.content)


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(PCM_RATE)
        w.writeframes(pcm)


def to_m4a(wav: Path, m4a: Path) -> None:
    m4a.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(wav), str(m4a)], check=True)


def concat_wavs(parts: list, out: Path, gap_seconds: float = 0.7) -> None:
    silence = b"\x00\x00" * int(PCM_RATE * gap_seconds)
    pcm = b""
    for i, part in enumerate(parts):
        with wave.open(str(part)) as src:
            pcm += src.readframes(src.getnframes())
        if i < len(parts) - 1:
            pcm += silence
    write_wav(out, pcm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="marin")
    parser.add_argument("--scenes", help="comma-separated scene ids (default: all)")
    parser.add_argument("--preview", type=Path, help="write one concatenated file instead of per-scene files")
    args = parser.parse_args()

    load_dotenv(ROOT.parent / ".env")
    client = OpenAI()
    narration = json.loads((ROOT / "src/data/narration.json").read_text())
    wanted = set(args.scenes.split(",")) if args.scenes else None
    scenes = [s for s in narration if wanted is None or s["id"] in wanted]

    with tempfile.TemporaryDirectory() as tmp:
        wavs = []
        for scene in scenes:
            wav = Path(tmp) / f"{scene['id']}.wav"
            synthesize(client, args.voice, scene["text"], wav)
            wavs.append(wav)
            if not args.preview:
                to_m4a(wav, ROOT / "public/vo" / f"{scene['id']}.m4a")
            print(f"{args.voice}: {scene['id']}")
        if args.preview:
            joined = Path(tmp) / "preview.wav"
            concat_wavs(wavs, joined)
            to_m4a(joined, args.preview)
            print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
