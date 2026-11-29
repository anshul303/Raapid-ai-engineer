"""Run a command and record each output line with the time it was printed,
for replay in the video's terminal component.

Run from the repo root:
    COLUMNS=86 .venv/bin/python video/scripts/capture.py ans_icd \
        .venv/bin/python -m scripts.ask "What ICD-10 code applies to patient 001's diabetic kidney disease?"

Writes video/src/data/captures/<name>.json.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src" / "data" / "captures"


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("usage: capture.py <name> <command...>")
    name, cmd = sys.argv[1], sys.argv[2:]
    start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    lines = []
    for line in proc.stdout:
        lines.append({"t": round(time.time() - start, 2), "text": line.rstrip("\n")})
    proc.wait()
    shown = " ".join(cmd).replace(".venv/bin/python", "python")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(
            {
                "command": shown,
                "captured_at": time.strftime("%Y-%m-%d %H:%M"),
                "total": round(time.time() - start, 2),
                "lines": lines,
            },
            indent=1,
        )
    )
    print(f"{name}: {len(lines)} lines in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
