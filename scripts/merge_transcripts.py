#!/usr/bin/env python3
"""Stitch transcripts of split pieces back into one, with absolute timestamps.

Each piece was transcribed on its own, so its times start at 0. This adds the
offset of that piece (sum of the durations of the pieces before it) and writes
one transcript.json / .srt / .vtt / .txt.

    python scripts/merge_transcripts.py split_001.wav split_002.wav \
        --transcripts out1/transcript.json out2/transcript.json --out merged
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools.common import dump_json, write_srt, write_vtt  # noqa: E402


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pieces", nargs="+", help="the split media files, in order")
    ap.add_argument("--transcripts", nargs="+", required=True, help="their transcript.json files")
    ap.add_argument("--out", default="merged")
    args = ap.parse_args()
    if len(args.pieces) != len(args.transcripts):
        ap.error("give one transcript per piece")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    segments, offset = [], 0.0
    for piece, transcript in zip(args.pieces, args.transcripts):
        data = json.loads(Path(transcript).read_text())
        for seg in data["segments"]:
            shifted = dict(seg)
            shifted["start"] = round(seg["start"] + offset, 3)
            shifted["end"] = round(seg["end"] + offset, 3)
            if seg.get("words"):
                shifted["words"] = [
                    {**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                    for w in seg["words"]
                ]
            segments.append(shifted)
        offset += duration(Path(piece))

    outputs = [
        dump_json({"segments": segments, "total_seconds": round(offset, 2)}, out_dir / "transcript.json"),
        write_srt(segments, out_dir / "transcript.srt"),
        write_vtt(segments, out_dir / "transcript.vtt"),
    ]
    (out_dir / "transcript.txt").write_text(
        "\n".join((s.get("text") or "").strip() for s in segments), encoding="utf-8")
    print(json.dumps({"ok": True, "segments": len(segments), "total_seconds": round(offset, 2),
                      "outputs": [str(p) for p in outputs]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
