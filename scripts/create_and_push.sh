#!/usr/bin/env bash
# The only step that needs an account: create the GitHub repo and push this tree.
# Run from inside this directory. Needs a token with "repo" scope (classic) or
# "Contents: read and write" (fine-grained) for the target owner.
#
#   GH_OWNER=yahia-xxx GH_TOKEN=ghp_xxx ./scripts/create_and_push.sh
#
# Optional:
#   GH_REPO=video-tools      repo name (default video-tools)
#   HF_TOKEN=hf_xxx          stores the gated-model token as a repo secret
#   PRIVATE=1                create a private repo (NOT recommended: private repos on
#                            the Free plan get 2 vCPU/8 GB and are billed by the minute)
set -euo pipefail

OWNER="${GH_OWNER:?set GH_OWNER to the GitHub username or org}"
REPO="${GH_REPO:-video-tools}"
TOKEN="${GH_TOKEN:?set GH_TOKEN to a GitHub token with repo scope}"
PRIVATE_FLAG=false
[ "${PRIVATE:-0}" = "1" ] && PRIVATE_FLAG=true

echo "== 1. create repo $OWNER/$REPO (public=$([ "$PRIVATE_FLAG" = false ] && echo yes || echo no))"
curl -sf -X POST https://api.github.com/user/repos \
  -H "Authorization: Bearer $TOKEN" \
  -H "Accept: application/vnd.github+json" \
  -d "{\"name\":\"$REPO\",\"private\":$PRIVATE_FLAG,\"description\":\"Heavy video tools (WhisperX, pyannote, Real-ESRGAN, GFPGAN, Wav2Lip) on Actions runners\"}" \
  > /dev/null || echo "   (repo may already exist, continuing)"

echo "== 2. commit and push"
git init -b main >/dev/null 2>&1 || true
git add -A
git -c user.name="Instinct" -c user.email="instinct@users.noreply.github.com" \
  commit -m "video-tools: one Actions job for WhisperX, pyannote, Real-ESRGAN, GFPGAN, Wav2Lip" \
  >/dev/null 2>&1 || echo "   (nothing new to commit)"
git remote remove origin >/dev/null 2>&1 || true
git remote add origin "https://x-access-token:$TOKEN@github.com/$OWNER/$REPO.git"
git push -u origin main

echo "== 3. repo secret for gated pyannote models (optional)"
if [ -n "${HF_TOKEN:-}" ]; then
  printf '%s' "$HF_TOKEN" | gh secret set HF_TOKEN --repo "$OWNER/$REPO"
  echo "   HF_TOKEN set"
else
  echo "   skipped (no HF_TOKEN in env) - diarize and transcribe with diarize=true will fail until it is set"
fi

echo "== 4. smoke run (WhisperX tiny on an 11 s public clip)"
gh workflow run video-tools.yml --repo "$OWNER/$REPO" \
  -f tool=transcribe \
  -f input_url='https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav' \
  -f params='{"model":"tiny","language":"en"}'

sleep 8
RUN_ID=$(gh run list --repo "$OWNER/$REPO" --workflow=video-tools.yml --limit 1 --json databaseId --jq '.[0].databaseId')
echo "== run $RUN_ID"
echo "   watch:    gh run watch $RUN_ID --repo $OWNER/$REPO"
echo "   download: gh run download $RUN_ID --repo $OWNER/$REPO -n video-tools-transcribe-$RUN_ID -D out-$RUN_ID"
