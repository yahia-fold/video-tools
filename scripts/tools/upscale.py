"""Real-ESRGAN upscaling for images.

params:
    scale     2 or 4 (default 4)
    model     "x4plus" (default, photos) or "anime" (x4plus_anime_6B, line art / flat art)
    tile      tile size for low-RAM machines; 0 = one pass (default 0)
    outscale  final scale factor (default = scale)
"""
from __future__ import annotations

import time
from pathlib import Path

MODEL_FILES = {
    "x4plus": ("RealESRGAN_x4plus.pth", 23),
    "anime": ("RealESRGAN_x4plus_anime_6B.pth", 6),
}


def run(inputs, params, out_dir: Path, weights_dir: Path):
    import cv2
    import numpy as np
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    out_dir = Path(out_dir)
    src = Path(inputs[0])
    scale = int(params.get("scale", 4))
    key = params.get("model", "x4plus")
    filename, num_block = MODEL_FILES[key]
    model_path = Path(weights_dir) / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"missing weights: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=num_block,
                    num_grow_ch=32, scale=4)

    t0 = time.time()
    upsampler = RealESRGANer(
        scale=4, model_path=str(model_path), model=model,
        tile=int(params.get("tile", 0)), tile_pad=10, pre_pad=0,
        half=(device.type == "cuda"), device=device,
    )
    load_seconds = round(time.time() - t0, 2)

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {src}")
    h, w = img.shape[:2]

    t0 = time.time()
    out_img, _ = upsampler.enhance(img, outscale=float(params.get("outscale", scale)))
    enhance_seconds = round(time.time() - t0, 2)

    dst = out_dir / f"{src.stem}_x{scale}{params.get('model','x4plus')}.png"
    cv2.imwrite(str(dst), out_img)
    oh, ow = out_img.shape[:2]

    return {
        "outputs": [dst],
        "metrics": {
            "input_px": [w, h],
            "output_px": [ow, oh],
            "timings": {"load_seconds": load_seconds, "enhance_seconds": enhance_seconds},
            "megapixels_out": round(ow * oh / 1e6, 2),
            "device": device.type,
            "model": key,
        },
    }
