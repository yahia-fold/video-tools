#!/usr/bin/env bash
# Download every model weight the tools need into $WEIGHTS_DIR.
# Idempotent: files that already exist with a plausible size are skipped, so the
# Actions cache turns repeat runs into a no-op.
set -euo pipefail

WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
mkdir -p "$WEIGHTS_DIR"

fetch() {
  local url="$1" out="$2" min_bytes="${3:-1000000}"
  if [ -f "$out" ] && [ "$(stat -c%s "$out")" -ge "$min_bytes" ]; then
    echo "have   $out ($(du -h "$out" | cut -f1))"
    return 0
  fi
  echo "fetch  $out"
  curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "$out.part" "$url"
  mv "$out.part" "$out"
  local size
  size=$(stat -c%s "$out")
  if [ "$size" -lt "$min_bytes" ]; then
    echo "ERROR: $out is only $size bytes, download looks broken" >&2
    exit 1
  fi
}

# Wav2Lip generator + the S3FD face detector it uses
fetch "https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2lip/wav2lip.pth" \
      "$WEIGHTS_DIR/wav2lip.pth" 400000000
fetch "https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2lip/wav2lip_gan.pth" \
      "$WEIGHTS_DIR/wav2lip_gan.pth" 400000000
fetch "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/s3fd-619a316812.pth" \
      "$WEIGHTS_DIR/s3fd.pth" 80000000

# Real-ESRGAN x4plus (photos) and the anime 6B variant (flat art / line drawings)
fetch "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth" \
      "$WEIGHTS_DIR/RealESRGAN_x4plus.pth" 60000000
fetch "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth" \
      "$WEIGHTS_DIR/RealESRGAN_x4plus_anime_6B.pth" 15000000

# GFPGAN face restore + the facexlib detector/parser it loads from ./gfpgan/weights
fetch "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth" \
      "$WEIGHTS_DIR/GFPGANv1.4.pth" 300000000
mkdir -p gfpgan/weights
fetch "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth" \
      "gfpgan/weights/detection_Resnet50_Final.pth" 90000000
fetch "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth" \
      "gfpgan/weights/parsing_parsenet.pth" 70000000

echo "weights ready in $WEIGHTS_DIR"
du -sh "$WEIGHTS_DIR"
