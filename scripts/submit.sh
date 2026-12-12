#!/usr/bin/env bash
# Trigger one run, wait for it, download the artifact into ./out-<run_id>.
#
#   ./scripts/submit.sh transcribe https://example.com/clip.mp4 '{"model":"small","language":"ar"}'
#   ./scripts/submit.sh wav2lip  https://example.com/face.mp4 https://example.com/voice.wav '{"pads":[0,10,0,0]}'
#
# Args: <tool> <input_url> [params_json | second_input_url] [second_input_url]
# Requires: gh CLI, logged in, run from inside the repo clone.
set -euo pipefail

TOOL="${1:?usage: submit.sh <tool> <input_url> [params_json] [second_input_url]}"
INPUT="${2:?usage: submit.sh <tool> <input_url> [params_json] [second_input_url]}"
THIRD="${3:-}"
FOURTH="${4:-}"

PARAMS='{}'
INPUT2=''
if [ -n "$THIRD" ]; then
  case "$THIRD" in
    \{*) PARAMS="$THIRD" ;;
    *)   INPUT2="$THIRD" ;;
  esac
fi
if [ -n "$FOURTH" ]; then
  case "$FOURTH" in
    \{*) PARAMS="$FOURTH" ;;
    *)   INPUT2="$FOURTH" ;;
  esac
fi

echo "== dispatch $TOOL"
gh workflow run video-tools.yml \
  -f tool="$TOOL" \
  -f input_url="$INPUT" \
  ${INPUT2:+-f input_url_2="$INPUT2"} \
  -f params="$PARAMS"

sleep 6
RUN_ID=$(gh run list --workflow=video-tools.yml --limit 1 --json databaseId --jq '.[0].databaseId')
echo "== run $RUN_ID"
gh run watch "$RUN_ID" --exit-status || {
  echo "run failed; fetching the report artifact if there is one"
  gh run download "$RUN_ID" -n "video-tools-$TOOL-$RUN_ID-report" -D "out-$RUN_ID" || true
  exit 1
}

echo "== download artifact"
gh run download "$RUN_ID" -n "video-tools-$TOOL-$RUN_ID" -D "out-$RUN_ID"
ls -lh "out-$RUN_ID"
