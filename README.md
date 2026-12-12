# video-tools (GitHub Actions)

Live repo: **https://github.com/yahia-fold/video-tools** (public, account `yahia-fold`).
All five tools have run there and their artifacts came back verified.

Heavy video/audio tools that run on a free GitHub Actions runner instead of a small box:
WhisperX transcription + word alignment, pyannote diarization, Real-ESRGAN upscaling,
GFPGAN face restore, Wav2Lip lip sync.

Each run takes one media file (or two, for Wav2Lip), runs one tool, and returns the
output files as a downloadable artifact. It is a job queue, not a server.

**Wav2Lip is test-only.** Upstream restricts its code and weights to research, academic
and personal use, so its output must not go into a monetised channel, a client video or
anything published without separate rights. The other four tools are permissively
licensed.

## Why it exists

The machine Instinct runs on has 1 CPU core and 1.9 GB RAM. A public-repo GitHub
Actions runner has 4 vCPU, 16 GB RAM and 14 GB of disk, free and unlimited on public
repositories. That is the whole point: the heavy work moves to the runner.

## Trigger a run

```bash
# from anywhere with the gh CLI logged in, repo cloned and remote set
gh workflow run video-tools.yml \
  -f tool=transcribe \
  -f input_url='https://example.com/clip.mp4' \
  -f params='{"model":"small","language":"ar","diarize":false}'

gh run list --workflow=video-tools.yml --limit 3
gh run watch <run-id>                       # follow the log
gh run download <run-id> -n video-tools-transcribe-<run-id>   # outputs land in ./video-tools-.../
```

Or use the helper: `./scripts/submit.sh transcribe https://example.com/clip.mp4 '{"model":"small"}'`
which triggers the run, waits for it, and downloads the artifact into `./out-<run-id>/`.

## Tools and parameters

| tool | inputs | params (JSON) | output |
| --- | --- | --- | --- |
| `transcribe` | 1 audio or video file | `model` (tiny/base/small/medium/large-v3, default small), `language` (ISO code or omit), `align` (default true), `diarize` (default false, needs `HF_TOKEN` secret), `min_speakers`, `max_speakers`, `batch_size` | `transcript.json` (segments + word timings + speakers), `.srt`, `.vtt`, `.txt` |
| `diarize` | 1 audio or video file | `model` (default `pyannote/speaker-diarization-3.1`), `min_speakers`, `max_speakers`; needs `HF_TOKEN` | `diarization.json`, `diarization.rttm` |
| `upscale` | 1 image | `scale` (2 or 4, default 4), `model` (`x4plus` default, `anime`), `tile` (0 = one pass, lower it on small RAM), `outscale` | `*_x4x4plus.png` |
| `restore` | 1 image | `upscale` (2 default), `weight` (0..1, default 0.5), `only_center_face` | `*_gfpgan.png` |
| `wav2lip` (test-only, see above) | 2 inputs: face video **or** still image, then the audio file | `checkpoint` (`wav2lip.pth` default, `wav2lip_gan.pth`), `static` (auto for images), `fps` (25 for stills), `pads` `[top,bottom,left,right]`, `box`, `resize_factor`, `nosmooth`, `wav2lip_batch_size`, `face_det_batch_size` (drop to 1 on a small-RAM machine), `max_frame_ram_gb` (default 8) | `*_wav2lip.mp4` |

Input URLs must be publicly reachable over http(s) (a file the runner can curl), or a
path inside the repo. Nothing is uploaded from your machine to the runner: the input
lives at a URL and the output comes back as an artifact.

## Size and time caps

The run fails fast, with a clear message, before it burns time:

| input | default | env / workflow input |
| --- | --- | --- |
| input file size | 300 MB | `max_input_mb` |
| media duration | 900 s (15 min) | `max_media_seconds` |
| output size | 500 MB | `MAX_OUTPUT_MB` |

Failure messages say which cap was hit and what to change (split the file, re-encode
smaller, or raise the cap).

## Artifacts

- Name: `video-tools-<tool>-<run_id>`; a failure report is uploaded as
  `video-tools-<tool>-<run_id>-report` (`work/result.json` with the error).
- Retention: 3 days (kept short because a GitHub Free account has 500 MB of artifact
  storage; a big video would otherwise fill it).
- Download with `gh run download <run_id> -n <artifact-name>`.

## Repo layout

```
.github/workflows/video-tools.yml   the job: checkout, python, cache, weights, run, upload
scripts/ci_run.sh                   the work itself: fetch inputs, cap checks, run, size check
scripts/entry.py                    tool dispatch (--tool ... --input ... --params ... --out ...)
scripts/tools/                      transcribe.py diarize.py upscale.py restore.py wav2lip.py
scripts/wav2lip_vendor/             vendored Wav2Lip inference code (models, audio, S3FD detector)
scripts/fetch_weights.sh            downloads model weights into weights/ (cached between runs)
scripts/submit.sh                   trigger + wait + download in one command
scripts/split_media.sh              cut long media into per-run pieces
scripts/merge_transcripts.py        stitch piece transcripts with absolute timestamps
scripts/replay_workflow.py          run the workflow file locally, step by step
scripts/create_and_push.sh          creates the GitHub repo and pushes this tree
requirements.txt                    pinned deps (CPU torch)
```

## Run it outside Actions

Same script the workflow runs, on any Linux box with ffmpeg and the deps installed:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# basicsr 1.4.2 needs this one-line fix on torchvision >= 0.17
# (resolve the path without importing basicsr: importing it is what fails)
BASICSR=$(python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("basicsr").origin))')
sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' \
  "$BASICSR/data/degradations.py"
WEIGHTS_DIR=weights bash scripts/fetch_weights.sh

TOOL=transcribe INPUT_URL=in/jfk.wav PARAMS='{"model":"small"}' bash scripts/ci_run.sh
```

## Long media

The per-run duration cap is real (default 15 min). For anything longer, split first, run
the pieces, then stitch the transcripts back with absolute times:

```bash
./scripts/split_media.sh talk.mp4 600 split/          # lossless stream copy, 10-min pieces
# run each split/talk_00N.mp4 through the workflow with tool=transcribe
python scripts/merge_transcripts.py split/talk_000.mp4 split/talk_001.mp4 \
  --transcripts out-1/transcript.json out-2/transcript.json --out merged
```

Tested on a 29.5 s file cut into 12/12/5.5 s pieces: the merged SRT continues at 12.1 s
for the second piece instead of restarting at zero.

## Verify the workflow without a GitHub account

`scripts/replay_workflow.py` reads the workflow file, substitutes the same
`${{ inputs.* }}` / `${{ secrets.* }}` values the runner would, sets the job env, and runs
every `run:` step in order. Steps that use a GitHub-provided action (checkout,
setup-python, cache, upload-artifact) are reported and skipped, since there is nothing to
run locally.

```bash
python scripts/replay_workflow.py --skip "Install python deps" \
  --secrets '{"HF_TOKEN":"hf_..."}' \
  --inputs '{"tool":"transcribe","input_url":"in/jfk.wav","params":"{\"model\":\"tiny\"}"}'
# ... prints each step, then "REPLAY OK"
```

All five tools replay green on the box Instinct runs on (1 vCPU, 1.9 GB): transcribe,
diarize, upscale, restore, wav2lip. The size and duration caps were tested too: an 11 s
clip with `MAX_MEDIA_SECONDS=2` exits 4 with "media is 11s, over the 2s limit", and an
HTTP input with `MAX_INPUT_MB=0` exits 3 with "input is 0 MB, over the 0 MB limit".

## Known limits

See `docs/what-a-run-gives.md`: runner specs, minute and storage limits, queue
behaviour, what the four tools cannot do on a CPU runner, and the dead ends
(Hugging Face Spaces, GPU) with the reason for each.
