"""Wav2Lip lip sync: a face video (or a still image) + a voice track -> talking video.

TEST-ONLY: the upstream Wav2Lip code and weights are restricted to research, academic
and personal use. Output from this tool must not be published, monetised or given to a
client without separate rights. It is here to test whether lip sync is viable at all.

Based on the Wav2Lip inference script (Rudrabha/Wav2Lip), vendored under
scripts/wav2lip_vendor/ so the job does not depend on a git clone at run time.

params:
    checkpoint        "wav2lip.pth" (default, sharper sync) or "wav2lip_gan.pth" (nicer skin)
    static            force still-image mode; auto-detected for .jpg/.png/.jpeg/.webp
    fps               output fps for still images (default 25)
    pads              [top, bottom, left, right] face padding (default [0, 10, 0, 0])
    box               [y1, y2, x1, x2] fixed face box, skips detection
    resize_factor     downscale input frames before work (default 1)
    nosmooth         disable temporal smoothing of the face box
    wav2lip_batch_size / face_det_batch_size   memory knobs
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEL_STEP_SIZE = 16


def _vendor_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "wav2lip_vendor"


def _prepare_detector_weights(weights_dir: Path) -> None:
    """The vendored S3FD detector looks for s3fd.pth next to its own module."""
    target = _vendor_dir() / "face_detection" / "detection" / "sfd" / "s3fd.pth"
    source = Path(weights_dir) / "s3fd.pth"
    if not target.is_file():
        if not source.is_file():
            raise FileNotFoundError(f"missing s3fd weights: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def _get_smoothened_boxes(boxes, T):
    import numpy as np
    boxes = np.array(boxes, dtype="float32")
    for i in range(len(boxes)):
        if i + T > len(boxes):
            window = boxes[len(boxes) - T:]
        else:
            window = boxes[i: i + T]
        boxes[i] = np.mean(window, axis=0)
    return boxes


def run(inputs, params, out_dir: Path, weights_dir: Path):
    import cv2
    import numpy as np
    import torch

    vendor = _vendor_dir()
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import audio as w2l_audio          # noqa: E402  (vendored)
    import face_detection              # noqa: E402  (vendored)
    from models import Wav2Lip         # noqa: E402  (vendored)

    _prepare_detector_weights(Path(weights_dir))

    out_dir = Path(out_dir)
    face_path = Path(inputs[0])
    audio_path = Path(inputs[1])

    checkpoint_name = params.get("checkpoint", "wav2lip.pth")
    checkpoint_path = Path(weights_dir) / checkpoint_name
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing weights: {checkpoint_path}")

    static = bool(params.get("static", face_path.suffix.lower() in IMG_EXT))
    pads = params.get("pads") or [0, 10, 0, 0]
    box = params.get("box") or [-1, -1, -1, -1]
    resize_factor = int(params.get("resize_factor", 1))
    nosmooth = bool(params.get("nosmooth", False))
    face_det_batch_size = int(params.get("face_det_batch_size", 16))
    wav2lip_batch_size = int(params.get("wav2lip_batch_size", 64))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- input frames -------------------------------------------------
    if static:
        frame = cv2.imread(str(face_path))
        if frame is None:
            raise ValueError(f"cannot read image: {face_path}")
        full_frames = [frame]
        fps = float(params.get("fps", 25))
    else:
        cap = cv2.VideoCapture(str(face_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        # Wav2Lip holds every frame in RAM; refuse inputs that cannot fit rather
        # than dying halfway through on the runner.
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if resize_factor > 1:
            w0, h0 = w0 // resize_factor, h0 // resize_factor
        budget = float(params.get("max_frame_ram_gb", 8)) * 1024 ** 3
        if frame_count and w0 and h0 and frame_count * w0 * h0 * 3 > budget:
            est = frame_count * w0 * h0 * 3 / 1024 ** 3
            raise MemoryError(
                f"this video needs about {est:.1f} GB of RAM for its {frame_count} frames "
                f"at {w0}x{h0}; the limit here is {budget / 1024 ** 3:.0f} GB. "
                f"Use resize_factor=2 (or 4), a shorter clip, or split it first.")
        full_frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                cap.release()
                break
            if resize_factor > 1:
                frame = cv2.resize(frame, (frame.shape[1] // resize_factor,
                                           frame.shape[0] // resize_factor))
            full_frames.append(frame)
    if not full_frames:
        raise ValueError("no frames read from the face input")

    # ---- audio -> mel chunks -----------------------------------------
    scratch = out_dir.parent / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="w2l_", dir=str(scratch)))
    wav_path = audio_path
    if audio_path.suffix.lower() != ".wav":
        wav_path = work / "audio.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
                        "-ac", "1", "-ar", "16000", str(wav_path)], check=True)

    t0 = time.time()
    wav = w2l_audio.load_wav(str(wav_path), 16000)
    mel = w2l_audio.melspectrogram(wav)
    if np.isnan(mel.reshape(-1)).sum() > 0:
        raise ValueError("mel contains NaN (silent or synthetic audio) - add a little noise")
    mel_idx_multiplier = 80.0 / fps
    mel_chunks = []
    i = 0
    while True:
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + MEL_STEP_SIZE > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - MEL_STEP_SIZE:])
            break
        mel_chunks.append(mel[:, start_idx: start_idx + MEL_STEP_SIZE])
        i += 1
    full_frames = full_frames[:len(mel_chunks)]

    # ---- face boxes ---------------------------------------------------
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
                                            flip_input=False, device=device)
    if box[0] == -1:
        frames_for_detection = [full_frames[0]] if static else full_frames
        predictions = []
        bs = face_det_batch_size
        while True:
            try:
                for j in range(0, len(frames_for_detection), bs):
                    predictions.extend(detector.get_detections_for_batch(
                        np.array(frames_for_detection[j: j + bs])))
                break
            except RuntimeError:
                if bs == 1:
                    raise RuntimeError("face detection ran out of memory; lower the frame size")
                bs //= 2
        del detector
        rects = []
        pady1, pady2, padx1, padx2 = pads
        for rect, image in zip(predictions, frames_for_detection):
            if rect is None:
                raise ValueError("face not detected in one of the frames")
            y1 = max(0, rect[1] - pady1)
            y2 = min(image.shape[0], rect[3] + pady2)
            x1 = max(0, rect[0] - padx1)
            x2 = min(image.shape[1], rect[2] + padx2)
            rects.append([x1, y1, x2, y2])
        if not nosmooth:
            rects = _get_smoothened_boxes(rects, T=5)
        faces = [[image[int(y1): int(y2), int(x1): int(x2)],
                  (int(y1), int(y2), int(x1), int(x2))]
                 for image, (x1, y1, x2, y2) in zip(frames_for_detection, rects)]
    else:
        y1, y2, x1, x2 = box
        faces = [[f[y1: y2, x1: x2], (y1, y2, x1, x2)] for f in full_frames]

    # ---- model --------------------------------------------------------
    t0 = time.time()
    model = Wav2Lip()
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model = model.to(device).eval()
    load_seconds = round(time.time() - t0, 2)

    frame_h, frame_w = full_frames[0].shape[:2]
    silent_avi = work / "silent.avi"
    writer = cv2.VideoWriter(str(silent_avi), cv2.VideoWriter_fourcc(*"DIVX"),
                             fps, (frame_w, frame_h))

    t0 = time.time()
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    def flush():
        if not img_batch:
            return
        imgs = np.asarray(img_batch)
        mels = np.asarray(mel_batch)
        masked = imgs.copy()
        masked[:, imgs.shape[1] // 2:] = 0
        imgs = np.concatenate((masked, imgs), axis=3) / 255.0
        mels = np.reshape(mels, [len(mels), mels.shape[1], mels.shape[2], 1])
        img_t = torch.FloatTensor(np.transpose(imgs, (0, 3, 1, 2))).to(device)
        mel_t = torch.FloatTensor(np.transpose(mels, (0, 3, 1, 2))).to(device)
        with torch.no_grad():
            pred = model(mel_t, img_t)
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        for p, f, c in zip(pred, frame_batch, coords_batch):
            y1, y2, x1, x2 = c
            frame = f.copy()
            p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
            frame[y1:y2, x1:x2] = p
            writer.write(frame)

    for i, m in enumerate(mel_chunks):
        idx = 0 if static else i % len(full_frames)
        frame_to_save = full_frames[idx].copy()
        face, coords = faces[idx].copy()
        face = cv2.resize(face, (96, 96))
        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)
        if len(img_batch) >= wav2lip_batch_size:
            flush()
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
    flush()
    writer.release()
    gen_seconds = round(time.time() - t0, 2)

    # ---- mux audio ----------------------------------------------------
    dst = out_dir / f"{face_path.stem}_wav2lip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent_avi), "-i", str(wav_path),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-c:a", "aac", "-shortest", str(dst)],
        check=True,
    )

    frames = len(mel_chunks)
    return {
        "outputs": [dst],
        "metrics": {
            "frames": frames,
            "fps": round(fps, 3),
            "video_seconds": round(frames / fps, 2),
            "timings": {"load_seconds": load_seconds, "generate_seconds": gen_seconds},
            "frames_per_second": round(frames / max(gen_seconds, 0.001), 2),
            "device": device,
            "static": static,
            "checkpoint": checkpoint_name,
        },
    }
