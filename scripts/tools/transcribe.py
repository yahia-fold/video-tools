"""WhisperX transcription + word-level alignment (+ optional pyannote diarization).

params:
    model        faster-whisper size or HF id (default "small"; "medium", "large-v3", ...)
    language     ISO code, e.g. "ar"; omit for auto-detect
    align        bool, word-level alignment with a wav2vec2 model (default true)
    diarize      bool, add speaker labels (default false; needs HF_TOKEN)
    min_speakers / max_speakers   optional hints for diarization
    batch_size   ASR batch size (default 8)
    compute_type "int8" on CPU, "float16" on GPU; auto if omitted
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .common import dump_json, ensure_wav16k, media_duration, write_srt, write_vtt


def run(inputs, params, out_dir: Path, weights_dir: Path):
    import torch
    import whisperx

    out_dir = Path(out_dir)
    audio = ensure_wav16k(Path(inputs[0]), out_dir)
    duration = media_duration(audio)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = params.get("compute_type") or ("float16" if device == "cuda" else "int8")
    model_name = params.get("model", "small")
    language = params.get("language") or None
    timings = {}

    t0 = time.time()
    model = whisperx.load_model(
        model_name, device,
        compute_type=compute_type,
        language=language,
        download_root=params.get("download_root") or os.environ.get("HF_HOME"),
    )
    timings["load_model_seconds"] = round(time.time() - t0, 2)

    t0 = time.time()
    result = model.transcribe(
        str(audio),
        batch_size=int(params.get("batch_size", 8)),
        language=language,
        print_progress=False,
    )
    timings["transcribe_seconds"] = round(time.time() - t0, 2)
    language = result.get("language", language)

    t0 = time.time()
    if params.get("align", True):
        align_model, metadata = whisperx.load_align_model(
            language_code=language, device=device,
            model_dir=params.get("align_model_dir"),
        )
        result = whisperx.align(
            result["segments"], align_model, metadata, str(audio), device,
            return_char_alignments=False, print_progress=False,
        )
        del align_model
    timings["align_seconds"] = round(time.time() - t0, 2)

    if params.get("diarize"):
        from whisperx.diarize import DiarizationPipeline

        token = os.environ.get("HF_TOKEN") or params.get("hf_token")
        if not token:
            raise RuntimeError("diarize=true needs HF_TOKEN (pyannote models are gated)")
        t0 = time.time()
        diar = DiarizationPipeline(
            model_name=params.get("diarize_model", "pyannote/speaker-diarization-3.1"),
            token=token, device=device,
        )
        diarize_segments = diar(
            str(audio),
            min_speakers=params.get("min_speakers"),
            max_speakers=params.get("max_speakers"),
        )
        import whisperx as wx
        result = wx.assign_word_speakers(diarize_segments, result)
        timings["diarize_seconds"] = round(time.time() - t0, 2)

    segments = result["segments"]
    speakers = sorted({s.get("speaker") for s in segments if s.get("speaker")})
    payload = {
        "language": language,
        "duration_seconds": round(duration, 2),
        "speakers": speakers,
        "segments": segments,
        "timings": timings,
        "realtime_factor": round(duration / max(sum(
            v for k, v in timings.items() if k.endswith("_seconds")), 0.001), 2),
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
    }

    outputs = [
        dump_json(payload, out_dir / "transcript.json"),
        write_srt(segments, out_dir / "transcript.srt"),
        write_vtt(segments, out_dir / "transcript.vtt"),
    ]
    (out_dir / "transcript.txt").write_text(
        "\n".join((s.get("text") or "").strip() for s in segments), encoding="utf-8")
    outputs.append(out_dir / "transcript.txt")

    return {
        "outputs": outputs,
        "metrics": {
            "audio_seconds": round(duration, 2),
            "timings": timings,
            "realtime_factor": payload["realtime_factor"],
            "segments": len(segments),
            "words": sum(len(s.get("words") or []) for s in segments),
            "speakers": speakers,
            "language": language,
        },
    }
