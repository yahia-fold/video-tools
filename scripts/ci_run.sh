#!/usr/bin/env bash
# The one script that does the work. The GitHub workflow calls exactly this,
# and it can be run by hand on any Linux box with ffmpeg + python deps:
#
#   TOOL=transcribe INPUT_URL=in/jfk.wav PARAMS='{"model":"small"}' \
#       ./scripts/ci_run.sh
#
# Env in:
#   TOOL              transcribe | diarize | upscale | restore | wav2lip
#   INPUT_URL         http(s) URL, file:// URL or local path of the main input
#   INPUT_URL_2       second input (wav2lip: the audio); optional otherwise
#   PARAMS            JSON object of tool parameters (default {})
#   MAX_INPUT_MB      reject inputs larger than this (default 300)
#   MAX_MEDIA_SECONDS reject media longer than this (default 900)
#   MAX_OUTPUT_MB     reject outputs larger than this (default 500)
#   WORKDIR           scratch dir (default work)
#   WEIGHTS_DIR       model weights dir (default weights)
#   HF_TOKEN          needed for diarize (gated pyannote models) and for
#                     transcribe with diarize=true
set -euo pipefail

TOOL="${TOOL:?set TOOL (transcribe|diarize|upscale|restore|wav2lip)}"
INPUT_URL="${INPUT_URL:?set INPUT_URL}"
INPUT_URL_2="${INPUT_URL_2:-}"
PARAMS="${PARAMS:-"{}"}"
MAX_INPUT_MB="${MAX_INPUT_MB:-300}"
MAX_MEDIA_SECONDS="${MAX_MEDIA_SECONDS:-900}"
MAX_OUTPUT_MB="${MAX_OUTPUT_MB:-500}"
WORKDIR="${WORKDIR:-work}"
export WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"

mkdir -p "$WORKDIR/in" "$WORKDIR/out"

fetch_input() {
  local url="$1" dst="$2" max_bytes=$((MAX_INPUT_MB * 1024 * 1024))
  case "$url" in
    file://*) cp "${url#file://}" "$dst"; return 0 ;;
    http://*|https://*)
      local len
      len=$(curl -fsIL --connect-timeout 20 --retry 2 "$url" \
            | awk 'tolower($1)=="content-length:"{v=$2} END{gsub(/\r/,"",v); print v}')
      if [ -n "${len:-}" ] && [ "$len" -gt "$max_bytes" ]; then
        echo "ERROR: input is $((len / 1024 / 1024)) MB, over the ${MAX_INPUT_MB} MB limit." >&2
        echo "       Re-encode smaller, split the media, or raise MAX_INPUT_MB." >&2
        exit 3
      fi
      curl -fL --retry 3 --connect-timeout 20 --max-filesize "$max_bytes" -o "$dst" "$url" || {
        echo "ERROR: download failed or the file is larger than ${MAX_INPUT_MB} MB." >&2
        exit 3
      }
      ;;
    *)
      if [ -f "$url" ]; then cp "$url" "$dst"; return 0; fi
      echo "ERROR: input not found and not a URL: $url" >&2
      exit 2
      ;;
  esac
}

check_duration() {
  local file="$1"
  command -v ffprobe >/dev/null 2>&1 || return 0
  local dur
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$file" 2>/dev/null || true)
  [ -n "${dur:-}" ] || return 0
  local whole=${dur%.*}
  if [ -n "${whole:-}" ] && [ "$whole" -gt "$MAX_MEDIA_SECONDS" ]; then
    echo "ERROR: media is ${whole}s, over the ${MAX_MEDIA_SECONDS}s limit for one run." >&2
    echo "       Split it into chunks (the tools are per-file) or raise MAX_MEDIA_SECONDS." >&2
    exit 4
  fi
}

INPUT_1="$WORKDIR/in/$(basename "${INPUT_URL%%\?*}")"
echo "== fetch input 1: $INPUT_URL"
fetch_input "$INPUT_URL" "$INPUT_1"
check_duration "$INPUT_1"

ENTRY_ARGS=(--tool "$TOOL" --input "$INPUT_1")

if [ -n "$INPUT_URL_2" ]; then
  INPUT_2="$WORKDIR/in/$(basename "${INPUT_URL_2%%\?*}")"
  echo "== fetch input 2: $INPUT_URL_2"
  fetch_input "$INPUT_URL_2" "$INPUT_2"
  check_duration "$INPUT_2"
  ENTRY_ARGS+=(--input "$INPUT_2")
fi

echo "== run $TOOL with $PARAMS"
set +e
python scripts/entry.py "${ENTRY_ARGS[@]}" --params "$PARAMS" --out "$WORKDIR/out" \
  | tee "$WORKDIR/result.json" | tail -n 1
STATUS=${PIPESTATUS[0]}
set -e

OUT_MB=$(du -sm "$WORKDIR/out" | cut -f1)
if [ "$OUT_MB" -gt "$MAX_OUTPUT_MB" ]; then
  echo "ERROR: outputs are ${OUT_MB} MB, over the ${MAX_OUTPUT_MB} MB artifact cap." >&2
  echo "       Lower the resolution/fps/scale, or raise MAX_OUTPUT_MB." >&2
  exit 5
fi

if [ -f "${GITHUB_STEP_SUMMARY:-/dev/null}" ]; then
  {
    echo "### video-tools: $TOOL"
    echo ""
    echo '```json'
    tail -n 1 "$WORKDIR/result.json"
    echo '```'
    echo ""
    echo "outputs: $(ls -lh "$WORKDIR/out" | tail -n +2 | awk '{print $9" ("$5")"}' | tr '\n' ' ')"
  } >> "$GITHUB_STEP_SUMMARY"
fi

exit "$STATUS"
