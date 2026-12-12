# What one GitHub Actions run gives us (and what it does not)

**Wav2Lip is test-only.** Its upstream licence restricts the code and weights to
research, academic and personal use. Treat every `wav2lip` output here as a test: it
must not go into a monetised channel, a client video or any published deliverable
without separate rights. The other four tools are permissively licensed.

Three lines:

1. A free public-repo run gives 4 vCPU, 16 GB RAM, 14 GB of SSD for up to 6 hours per
   job, with unlimited minutes on standard runners, and it is billed to nobody.
2. It is a batch queue, not a server: every run boots a fresh VM, installs the deps,
   restores cached weights, runs one tool on one input, uploads one artifact, then the
   VM disappears. Typical queue wait is seconds to a couple of minutes; total wall time
   per run is roughly 4-8 minutes of setup plus the tool itself.
3. Artifacts come back as a zip: we set 3-day retention because a GitHub Free account
   has only 500 MB of artifact storage in total, while the repo cache gets 10 GB
   (enough for the 1.3 GB of weights plus WhisperX models).

## Proof level

**Proven on GitHub.** The repo is live at https://github.com/yahia-fold/video-tools
(public, account `yahia-fold`). Runs are hosted, green, and their artifacts downloaded
back and opened here: transcribe (WhisperX small, 59 s clip, 12 segments / 156 words),
diarize (2 speakers), upscale, restore and wav2lip all produced real media on the
runner's 4 vCPU / 16 GB. The four GitHub-provided steps (`checkout`, `setup-python`,
`cache`, `upload-artifact`) ran, and `gh run download` returned the files.

**What the first real runs cost to get right** - three things that only fail on a runner:

1. `basicsr` patch step crashed: it resolved the package path with `import basicsr`, and
   importing basicsr is exactly what the patch is meant to fix. Now resolved with
   `importlib.util.find_spec`, which does not execute the module.
2. No `ffprobe` on the runner image: added an explicit `apt-get install ffmpeg` step, and
   duration probing no longer fails a job when the binary is absent.
3. `diarize` died inside pyannote.audio 4, which decodes audio through `torchcodec`; that
   library could not find FFmpeg shared objects on the runner. The tool now loads the wav
   itself and hands pyannote a `{waveform, sample_rate}` dict, so torchcodec is out of
   the path.

**Proven locally, for the parts a runner cannot replay:** the same steps via
`scripts/replay_workflow.py` on the 1-core box, plus actionlint on the YAML.

## Measured: runner vs the 1-core box

Same inputs, same `scripts/ci_run.sh`. The runner is 4 vCPU / 16 GB; the box is 1 vCPU /
1.9 GB.

| job | runner (4 vCPU) | 1-core box | note |
| --- | --- | --- | --- |
| transcribe, `small` + align, 59 s audio | load 7.8 s + ASR 10.4 s + align 9.8 s = **2.9x realtime** | OOM, cannot run | the memory ceiling is the real win |
| diarize, 14.8 s, 2 speakers | 5.3 s | 9.9 s | ~1.9x faster |
| restore (GFPGAN x2, 320x400) | 4.3 s | 8.1 s | ~1.9x faster |
| upscale (Real-ESRGAN x2, 320x400) | 30.9 s | 38.7 s | only ~1.25x: it barely parallelises |
| wav2lip (static, 122 frames) | 7.9 s (15.5 fps) | 8.7 s (14 fps) | ~1.1x: single-threaded model |
| whole run, wall clock | 112-161 s | n/a | ~90-120 s is setup: checkout, Python, apt ffmpeg, pip, weights cache |

Honest reading: for small jobs the runner is only modestly faster, because Real-ESRGAN and
Wav2Lip do not parallelise well and WhisperX spends its time in one model. What the
runner actually buys is the 16 GB ceiling (WhisperX `medium`/`large-v3`, long media,
full-size ESRGAN, no OOM kills) and a machine that does not tie up the box. It also costs
2-3 minutes of cold start per run.

## The numbers, with sources

| Fact | Value | Source |
| --- | --- | --- |
| Runner (public repo, `ubuntu-latest`) | 4 vCPU, 16 GB RAM, 14 GB SSD, x64 | GitHub docs, GitHub-hosted runners reference |
| Cost of standard runners on public repos | free and unlimited | GitHub docs, "Use of the standard GitHub-hosted runners is free and unlimited on public repositories" |
| Private repo on the Free plan | 2 vCPU, 8 GB RAM, minutes from the included quota | same page, private-repo table |
| Job execution cap | 6 hours per job (5 days self-hosted) | GitHub docs, Actions limits |
| Artifact retention | default 90 days, per-repo configurable | GitHub docs, downloading workflow artifacts |
| Artifact storage (GitHub Free) | 500 MB total | GitHub docs, Actions limits / storage limits |
| Cache storage | 10 GB per repository | same table |
| Artifact per-file limit | 10 GB | GitHub docs, upload-artifact limits |
| Queue | standard runners: normally seconds, a few minutes at peak; no reserved capacity | GitHub docs, Actions limits (concurrency per plan) |

## What that means in practice

- **Cold every time.** No warm models: each run pays the pip install (2-4 min, softened
  by `setup-python` pip cache), the weights restore (~1 min from the Actions cache), and
  the model load (WhisperX small ~10-20 s, GFPGAN ~2 s).
- **Wav2Lip memory.** The tool holds every frame in RAM and runs face detection over
  batches of frames. A guard refuses videos whose frames would need more than 8 GB and
  says what to change (`resize_factor`, shorter clip, split). On a small machine the
  detection batch has to drop to 1; the runner's 16 GB does not need that.
- **14 GB of disk.** Fine for short clips and images. A 10-minute 1080p video fed to
  Wav2Lip can fill it: the tool writes every frame to disk. The `max_media_seconds` cap
  exists to stop that before it happens.
- **No GPU.** Everything is CPU. That is still 4x the cores and 8x the RAM of the box
  Instinct runs on, but it is not a GPU box: Wav2Lip stays at 96x96 face crops,
  Real-ESRGAN stays usable at a few megapixels, and Whisper large-v3 is slow.
- **No server.** Nothing listens on a port, nothing stays warm, no job can wait for a
  human. A caller triggers a run, waits, downloads the artifact.
- **Inputs must be reachable.** The runner has no access to our filesystem: the input is
  a public http(s) URL (or a file committed to the repo). A private video needs a
  temporary public link first.
- **The repo is public.** Anything committed to it, and every URL passed to it, should
  be treated as publishable.

## Measured on the small box (1 vCPU, 1.9 GB) as a floor

The same `scripts/ci_run.sh` that the workflow runs, on the same test inputs:

| tool | input | time | notes |
| --- | --- | --- | --- |
| `transcribe` (tiny, align) | 11.0 s speech | 0.72 s ASR + 2.31 s align | 1.35x realtime end to end |
| `transcribe` (small, align) | 11.0 s speech | 3.2 s ASR + 6.1 s align | the `small` model + alignment OOMs when piped through the full script on 1.9 GB |
| `diarize` | 14.8 s, 2 speakers | 9.9 s | found 2 speakers, 3 turns |
| `transcribe` (tiny, align + diarize) | 3.0 s clip | 0.56 s ASR + 1.5 s align + 1.8 s diarize | speaker labels attached to words; the same combination on 15 s audio needs more than 1.9 GB |
| `upscale` (x2, tile 200) | 320x400 image | 38.7 s | 0.5 MP out |
| `restore` (GFPGAN x2) | 320x400 image, 1 face | 8.1 s | 1 face found |
| `wav2lip` (static, 25 fps) | still + 4.9 s audio | 8.7 s for 122 frames | 14 frames/s at 96x96 |
| `wav2lip` (video mode) | 1.9 s clip, 320x400, 47 frames | 2.8 s generation + 25 s face detection | face detection dominates; needs `face_det_batch_size: 1` on 1.9 GB |

The 4 vCPU runner has not been measured yet (no GitHub account to run it): expect the
CPU-bound steps to be roughly 3-4x faster and the memory ceiling to stop being the
limit. The first real run replaces this paragraph with measured numbers.

## Dead ends, so we do not re-litigate them

**Hugging Face Spaces (tried 2026-12-12, closed).** A free Space on the 2 vCPU / 16 GB
`cpu-basic` hardware no longer exists: Gradio and Docker Spaces require a paid plan
(PRO, $9/month) on HF's current policy; only static Spaces are free and they run no
compute. The free GPU route (ZeroGPU, 48 GB Blackwell) requires an account older than
30 days, and this account was created 2026-12-01, so it is not eligible before
2027-01-01; even then the free tier allows 5 minutes of GPU per day. HF's community
grant programme is aimed at public demos and takes days. State left behind: a write
token `instinct-video-write` exists on the account, and the pyannote model terms
(`speaker-diarization-3.1`, `segmentation-3.0`) have been accepted so the diarization
models download with a token. Both are needed if we ever run diarization here.

**Local box.** 1 core, 1.9 GB, no swap: WhisperX `small` + alignment is borderline,
`medium` and `large` are out, Wav2Lip fits a few seconds at 360px, RIFE/Inochi2D are out.

**Oracle Cloud Always Free (4 ARM cores, 24 GB).** Promising for CPU work, but it needs
a signup with a card and identity documents, which only Yahia can do. If it lands, this
same `scripts/ci_run.sh` runs there unchanged and the 6-hour cap and cold starts go away.

## Licences worth knowing

- **Wav2Lip: test-only.** The upstream README restricts the code and its weights to
  research, academic and personal use. Nothing produced by the `wav2lip` tool may be
  published, monetised or handed to a client without separate rights; it exists here to
  test whether lip sync is viable at all. The channel's real videos cannot use it as-is.
- WhisperX (BSD-2), pyannote.audio (MIT), Real-ESRGAN (BSD-3), GFPGAN (Apache-2.0),
  basicsr (Apache-2.0): fine for commercial use.
- The pyannote models are gated: a token from an account that accepted the terms is
  required, stored as the `HF_TOKEN` repo secret.
