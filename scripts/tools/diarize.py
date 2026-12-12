"""pyannote speaker diarization (speaker turns only, no transcript).

params:
    model         default "pyannote/speaker-diarization-3.1"
    min_speakers / max_speakers  optional hints
Needs HF_TOKEN in the environment (the pyannote models are gated).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .common import dump_json, ensure_wav16k, media_duration


def run(inputs, params, out_dir: Path, weights_dir: Path):
    import torch
    from pyannote.audio import Pipeline

    out_dir = Path(out_dir)
    audio = ensure_wav16k(Path(inputs[0]), out_dir, force=True)
    duration = media_duration(audio)

    token = os.environ.get("HF_TOKEN") or params.get("hf_token")
    if not token:
        raise RuntimeError("pyannote models are gated; set HF_TOKEN")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = params.get("model", "pyannote/speaker-diarization-3.1")

    t0 = time.time()
    pipeline = Pipeline.from_pretrained(model_name, token=token)
    pipeline.to(torch.device(device))
    load_seconds = round(time.time() - t0, 2)

    t0 = time.time()
    # Hand pyannote a waveform instead of a path: with a path, pyannote.audio 4
    # decodes through torchcodec, which needs FFmpeg shared libs it often cannot
    # find on a CI runner.
    import soundfile as sf
    data, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T.copy())
    output = pipeline(
        {"waveform": waveform, "sample_rate": sample_rate},
        min_speakers=params.get("min_speakers"),
        max_speakers=params.get("max_speakers"),
    )
    # pyannote.audio 3.x returns an Annotation; 4.x returns DiarizeOutput.
    annotation = getattr(output, "speaker_diarization", output)
    diar_seconds = round(time.time() - t0, 2)

    turns = [
        {"start": round(segment.start, 3), "end": round(segment.end, 3), "speaker": label}
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]
    speakers = sorted({t["speaker"] for t in turns})

    rttm = out_dir / "diarization.rttm"
    with rttm.open("w", encoding="utf-8") as fh:
        for t in turns:
            fh.write(
                f"SPEAKER {Path(audio).stem} 1 {t['start']:.3f} "
                f"{t['end'] - t['start']:.3f} <NA> <NA> {t['speaker']} <NA> <NA>\n"
            )

    payload = {
        "duration_seconds": round(duration, 2),
        "speakers": speakers,
        "turns": turns,
        "timings": {"load_seconds": load_seconds, "diarize_seconds": diar_seconds},
        "realtime_factor": round(duration / max(diar_seconds, 0.001), 2),
        "model": model_name,
        "device": device,
    }
    outputs = [dump_json(payload, out_dir / "diarization.json"), rttm]
    return {
        "outputs": outputs,
        "metrics": {
            "audio_seconds": round(duration, 2),
            "timings": payload["timings"],
            "realtime_factor": payload["realtime_factor"],
            "speakers": speakers,
            "turns": len(turns),
        },
    }
