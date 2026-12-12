"""Shared helpers for the tool modules."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def ensure_wav16k(src: Path, out_dir: Path, force: bool = False) -> Path:
    """Return a 16 kHz mono wav for src, converting with ffmpeg when needed.

    force=True converts even a .wav source, for tools that need a known sample rate.
    """
    src = Path(src)
    if src.suffix.lower() == ".wav" and not force:
        return src
    dst = out_dir / (src.stem + ".16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", str(dst)],
        check=True,
    )
    return dst


def media_duration(path: Path) -> float:
    """Duration in seconds, or 0.0 when ffprobe is unavailable or cannot read it.

    Duration only feeds metrics and the realtime factor, so a missing ffprobe should
    not fail a job; the tools that actually need ffmpeg (wav2lip) install it in CI.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return float(out)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return 0.0


def srt_timestamp(seconds: float) -> str:
    ms = int(round(max(seconds, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, path: Path, speaker_prefix: bool = True) -> Path:
    lines = []
    for i, seg in enumerate(segments, start=1):
        text = (seg.get("text") or "").strip()
        speaker = seg.get("speaker")
        if speaker_prefix and speaker:
            text = f"[{speaker}] {text}"
        lines.append(str(i))
        lines.append(f"{srt_timestamp(seg['start'])} --> {srt_timestamp(seg['end'])}")
        lines.append(text)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def write_vtt(segments, path: Path) -> Path:
    def ts(seconds: float) -> str:
        ms = int(round(max(seconds, 0) * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

    lines = ["WEBVTT", ""]
    for seg in segments:
        text = (seg.get("text") or "").strip()
        speaker = seg.get("speaker")
        if speaker:
            text = f"[{speaker}] {text}"
        lines.append(f"{ts(seg['start'])} --> {ts(seg['end'])}")
        lines.append(text)
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def dump_json(obj, path: Path) -> Path:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return Path(path)
