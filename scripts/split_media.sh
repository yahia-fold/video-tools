#!/usr/bin/env bash
# Split a long media file into pieces that fit one run's duration cap.
#
#   ./scripts/split_media.sh talk.mp4 600 split/      # 10-minute pieces
#
# Uses stream copy, so it is fast and lossless. Run each piece through the
# workflow, then stitch the transcripts with scripts/merge_transcripts.py.
set -euo pipefail

SRC="${1:?usage: split_media.sh <media> [seconds_per_piece] [out_dir]}"
CHUNK="${2:-600}"
OUT="${3:-split}"
BASE="$(basename "$SRC")"
STEM="${BASE%.*}"
EXT="${BASE##*.}"

mkdir -p "$OUT"
ffmpeg -y -loglevel error -i "$SRC" -c copy -map 0 \
  -f segment -segment_time "$CHUNK" -reset_timestamps 1 \
  "$OUT/${STEM}_%03d.${EXT}"

ls -lh "$OUT"
