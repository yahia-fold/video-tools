#!/usr/bin/env python3
"""Single entry point for the heavy video tools.

Usage:
    python scripts/entry.py --tool transcribe --input in/audio.wav \
        --params '{"model":"small","language":"ar"}' --out out

Every tool module exposes run(inputs, params, out_dir, weights_dir) and returns
a dict with "outputs" (list of produced files) and "metrics" (timings, sizes).

The script prints one JSON object on the last line of stdout so a CI job or a
caller can parse the result without reading the tool logs.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

TOOLS = {
    "transcribe": "tools.transcribe",   # WhisperX: ASR + word alignment (+ optional diarization)
    "diarize": "tools.diarize",         # pyannote speaker diarization
    "upscale": "tools.upscale",         # Real-ESRGAN
    "restore": "tools.restore",         # GFPGAN face restore
    "wav2lip": "tools.wav2lip",         # Wav2Lip lip sync
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one video tool on local files.")
    ap.add_argument("--tool", required=False, help="one of: " + ", ".join(TOOLS))
    ap.add_argument("--list", action="store_true", help="list available tools and exit")
    ap.add_argument("--input", action="append", default=[],
                    help="input file path; repeat for tools that take two inputs")
    ap.add_argument("--params", default="{}",
                    help="JSON object with tool parameters, or @path/to/params.json")
    ap.add_argument("--out", default="out", help="output directory")
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS_DIR", "weights"),
                    help="directory holding model weights")
    args = ap.parse_args()

    if args.list:
        print(json.dumps({"tools": sorted(TOOLS)}))
        return 0
    if not args.tool:
        ap.error("--tool is required (or use --list)")

    if args.params.startswith("@"):
        params = json.loads(Path(args.params[1:]).read_text())
    else:
        params = json.loads(args.params or "{}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(args.weights)

    inputs = [str(Path(p)) for p in args.input]
    for p in inputs:
        if not Path(p).is_file():
            print(json.dumps({"ok": False, "error": f"input not found: {p}"}))
            return 2

    module = importlib.import_module(TOOLS[args.tool])
    started = time.time()
    try:
        result = module.run(inputs=inputs, params=params, out_dir=out_dir,
                            weights_dir=weights_dir)
    except Exception:
        print(json.dumps({
            "ok": False,
            "tool": args.tool,
            "error": traceback.format_exc().strip().splitlines()[-1],
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - started, 2),
        }))
        return 1

    result.setdefault("outputs", [])
    result.update({
        "ok": True,
        "tool": args.tool,
        "elapsed_seconds": round(time.time() - started, 2),
        "outputs": [
            {"path": str(p), "bytes": Path(p).stat().st_size} for p in result["outputs"]
        ],
    })
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
