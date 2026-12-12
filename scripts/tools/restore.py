"""GFPGAN face restoration / enhancement for images.

params:
    upscale     2 (default) or 4
    weight      blend weight of the restored face, 0..1 (default 0.5)
    only_center_face  bool (default false)
    arch        "clean" (default) or "original"
"""
from __future__ import annotations

import time
from pathlib import Path


def run(inputs, params, out_dir: Path, weights_dir: Path):
    import cv2
    import torch
    from gfpgan import GFPGANer

    out_dir = Path(out_dir)
    src = Path(inputs[0])
    model_path = Path(weights_dir) / "GFPGANv1.4.pth"
    if not model_path.is_file():
        raise FileNotFoundError(f"missing weights: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    upscale = int(params.get("upscale", 2))

    t0 = time.time()
    restorer = GFPGANer(
        model_path=str(model_path), upscale=upscale,
        arch=params.get("arch", "clean"), channel_multiplier=2,
        bg_upsampler=None, device=device,
    )
    load_seconds = round(time.time() - t0, 2)

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {src}")
    h, w = img.shape[:2]

    t0 = time.time()
    _, restored_faces, restored_img = restorer.enhance(
        img, has_aligned=False,
        only_center_face=bool(params.get("only_center_face", False)),
        paste_back=True, weight=float(params.get("weight", 0.5)),
    )
    enhance_seconds = round(time.time() - t0, 2)
    if restored_img is None:
        raise RuntimeError("GFPGAN found no face to restore in this image")

    dst = out_dir / f"{src.stem}_gfpgan.png"
    cv2.imwrite(str(dst), restored_img)
    oh, ow = restored_img.shape[:2]

    return {
        "outputs": [dst],
        "metrics": {
            "input_px": [w, h],
            "output_px": [ow, oh],
            "faces_found": len(restored_faces or []),
            "timings": {"load_seconds": load_seconds, "enhance_seconds": enhance_seconds},
            "device": device.type,
        },
    }
