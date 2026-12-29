# Smart Video Counter

**Count once. Annotate with a VLM. Validate honestly. Measure.**

[![CI](https://github.com/akmeonuzraa/smart-video-counter/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-green)

[![Demo poster](docs/assets/demo_poster.jpg)](demo/demo.mp4)

[Watch the 67-second demo (MP4, 8.5 MB)](demo/demo.mp4) · [Storyboard](demo/storyboard.md) ·
[Published static results page](web/index.html)

<!-- > **Honesty note:** all count ground truth is **AI-assisted (`svc-ai-assisted`)**, not verified by a
> named human (Kenza). Box GT on 3 frames was reviewed in Streamlit under generic `reviewer`
> (2 accepted) and `svc-ai-assisted` (1 corrected); none of these are named-human Kenza
> verifications. The VLM pre-labeling run was **bounded to one sampled frame per clip (3 of 30)**
> on **CPU-only fp32** because no reachable CUDA PyTorch wheel was available on this machine.
> Every number below is reproducible from the committed artifacts; full details in
> [`reports/report.md`](reports/report.md). -->

## Table of Contents

1. [Overview](#overview)
2. [Stack (Problem, Solution, Stack)](#stack-problem-solution-stack)
3. [Architecture (Diagram, Tree, Local Setup)](#architecture-diagram-tree-local-setup)
4. [Database and Auth](#database-and-auth)
5. [References](#references)
6. [Deployment](#deployment)
7. [Results & Metrics](#results--metrics)
8. [Dataset & Ground Truth](#dataset--ground-truth)
9. [Limitations & Roadmap](#limitations--roadmap)
10. [License & Acknowledgements](#license--acknowledgements)

## Why I built this

I saw an offer asking for projects like this one and thought, why not? I had worked on the topic in class, so I had the knowledge but not yet the practical skills.

I built Smart Video Counter to turn what I learn at university into something I can actually do. I had help from an AI agent along the way.

---

## Overview

Smart Video Counter is an offline computer-vision project that counts objects crossing a line in a
video **without counting the same tracked object twice**. A vision-language model
(`Qwen/Qwen2.5-VL-3B-Instruct`) pre-labels sampled frames for review in Streamlit, where the
configured YOLO detector also automatically proposes `person`/`car` boxes when a frame opens. The
project then reports counting error, annotation quality, and speed per frame — with separate count
GT and box GT and no hidden corrections.

**What it does:**

- **Count:** YOLO11m + ByteTrack + an ML-free line-crossing state machine with hysteresis,
  segment-bounds checks, interpolated crossing points, and `unique` mode (at most one event per
  `track_id` + line).
- **Annotate:** deterministic frame sampling + Qwen2.5-VL strict-JSON box proposals with a tolerant
  parser, coordinate normalization, provenance, latency logging, and one bounded repair retry.
- **Validate:** Streamlit app with automatic per-frame YOLO detection and a canvas box editor
  (accept / correct / skip), plus a separate **count-first, reveal-prediction-later** tab for count
  GT. Raw pre-labels are immutable.
- **Measure:** counting MAE/WAPE and direction accuracy, annotation P/R/F1@0.5 and human-effort
  stats, per-stage speed per frame, VLM latency, and environment metadata.

**Headline results (YOLO11m, CPU-only):**

| Metric | Value |
|---|---|
| Counting WAPE | **0.211** (Σ\|error\| / Σ GT = 4 / 19) |
| Counting MAE | **0.80** objects per (clip, class) |
| Exact pairs | **3 / 5** (60%) |
| Annotation F1@0.5 | **0.650** (3 evaluated frames, precision 1.000, recall 0.481) |
| Pipeline speed | **558.68 ms/frame** (1.8 FPS), p95 623.29 ms |

---

## Stack (Problem, Solution, Stack)

### Problem

Counting people and cars manually across video clips is slow, error-prone and hard to reproduce.
Naive frame-by-frame detection double counts the same object as it lingers near a counting line,
while vision-language pre-labels are fast to generate but can miss objects or emit malformed boxes.
A project also needs honest evaluation: ground truth that is not silently copied from the model's
own predictions, and timings that separate model load, inference, counting and rendering.

### Solution

Two offline pipelines share one manifest and file-backed JSON artifacts:

1. **Counting pipeline:** YOLO11m detects `person`/`car`, ByteTrack assigns persistent IDs, and a
   deterministic `LineCounter` state machine records at most one crossing per `(track_id, line_id)`.
2. **Annotation + validation pipeline:** deterministic sampling produces JPEGs; Qwen2.5-VL emits
   immutable pre-labels; Streamlit automatically runs YOLO detection on every sampled frame, shows
   VLM provenance separately, and lets a reviewer save explicit accept/correct/skip decisions and
   count GT.
3. **Evaluation:** joins predictions with the independent GT files and emits `metrics.json`,
   `report.md`, figures and timings; a static results page publishes them on Vercel.

### Stack

| Layer | Technology | Role |
|---|---|---|
| Language / packaging | Python 3.12, `uv`, Pydantic, PyYAML, Typer | Typed config and schemas, manifest, CLI |
| Detection | Ultralytics **YOLO11m** (`imgsz 1280`, `conf 0.3`, `iou 0.7`) | `person`/`car` detection and single-frame auto pre-fill in the UI |
| Tracking | **ByteTrack** (`configs/bytetrack.yaml`) | Persistent track IDs, low-score association |
| Counting | Pure Python (`src/svc/counting/`) | Signed distance, hysteresis, segment bounds, `unique`/`events`, interpolation |
| Video / overlay | OpenCV, `imageio-ffmpeg` | Decode, H.264 overlay with boxes, IDs, line and HUD |
| Pre-labeling | **Qwen/Qwen2.5-VL-3B-Instruct**, Transformers, PyTorch | Strict-JSON box proposals with provenance (CPU fp32 here; CUDA bf16/fp16 or 4-bit supported) |
| Validation UI | **Streamlit** + zero-dependency HTML/JS canvas component | Automatic detection on frame open, box editor, count-first GT protocol |
| Evaluation | SciPy (`linear_sum_assignment`), Matplotlib | Class-aware Hungarian matching at IoU ≥ 0.5, MAE/WAPE, charts |
| Quality / CI | pytest, Ruff, GitHub Actions | 106 unit tests, 3 integration tests, lint and format on every push |
| Publishing | Static HTML/CSS/JS on **Vercel** | Published metrics, figures, demo and provenance |

---

## Architecture (Diagram, Tree, Local Setup)

### Architecture diagram

```mermaid
flowchart TB
    M["data/manifests/videos.yaml<br/>clips · lines · classes · in_side · SHA-256"]

    subgraph COUNT["Counting pipeline — svc count"]
        C1["YOLO11m + ByteTrack<br/>detection/yolo_bytetrack.py"]
        C2["LineCounter state machine<br/>geometry.py · line_counter.py"]
        C3["data/outputs/&lt;id&gt;<br/>overlay.mp4 · counts.json · events.jsonl<br/>timings.csv · detected.json"]
        C1 --> C2 --> C3
    end

    subgraph ANNOT["Annotation + validation pipeline"]
        A1["svc sample → data/frames/&lt;id&gt;<br/>JPEGs + samples.json"]
        A2["svc prelabel → Qwen2.5-VL-3B<br/>prompts.py · vlm_labeler.py · parser.py"]
        A3["data/prelabels/&lt;id&gt; (IMMUTABLE)<br/>raw proposals + provenance"]
        U["svc ui (Streamlit)<br/>auto YOLO detect on every frame<br/>box editor + count-first GT tab"]
        A4["data/reviewed/&lt;id&gt; (box GT)<br/>data/ground_truth/counts/ (count GT)"]
        A1 --> A2 --> A3 --> U --> A4
        C3 -. "prediction-free svc preview" .-> U
    end

    E["svc evaluate → reports/<br/>metrics.json · report.md · figures/ · timings.csv"]
    W["web/ → static Vercel results page<br/>scripts/build_web.py"]

    M --> C1
    M --> A1
    C3 --> E
    A4 --> E
    E --> W
```

The legacy ASCII overview and full module contracts are in [`docs/architecture.md`](docs/architecture.md).

### Counting pipeline

1. **Detect and track:** YOLO11m detects `person`/`car`; ByteTrack assigns persistent IDs (tracker
   reset per video, tuned in [`configs/bytetrack.yaml`](configs/bytetrack.yaml)).
2. **Anchor:** each box reduces to its bottom-center point (configurable).
3. **Hysteresis:** a track's stable side of the line changes only after the anchor moves beyond
   `hysteresis_px = 8` for `min_confirm_frames = 2` consecutive frames.
4. **Segment bounds:** the crossing of the infinite line is interpolated between consecutive
   anchors and counted only if it projects onto the drawn segment.
5. **Count once:** `unique` mode emits at most one event per `(track_id, line_id)`; the first
   confirmed crossing sets direction (`IN` when entering `in_side`). `events` mode counts repeats.

Signed-distance convention: `d = ((bx-ax)(py-ay) - (by-ay)(px-ax)) / |B-A|`. Positive is the left
normal of `A→B` in image coordinates (y down): screen-left for a top→bottom line, screen-bottom for
a left→right line. All persisted geometry is normalized to `[0, 1]`.

### Design invariants and what each preview does

- **Manifest-driven:** clips, counting lines, `in_side`, classes and SHA-256 checksums live in
  `data/manifests/videos.yaml`; no geometry is hard-coded in the pipelines.
- **Immutable proposals:** raw VLM responses under `data/prelabels/` are never modified; every
  correction is written to a separate `data/reviewed/<id>/<frame>.json`.
- **Separate count GT and box GT:** the Count GT tab shows a prediction-free, line-only video
  (`svc preview`) and reveals the model's counts only after the reviewer enters theirs, so counting
  metrics are not anchored on the prediction.
- **Atomic artifacts and honest timing:** JSON writes are atomic (`.tmp` → replace); per-frame
  timings record `decode_ms`, `track_ms`, `count_ms`, `pipeline_ms`, `overlay_ms`, `total_ms`, with
  warm-up frames excluded from headline speed; VLM latency is reported separately in seconds per
  sampled frame.

| Preview | Exact behaviour |
|---|---|
| **🖼 Frame labels tab** (`svc ui`) | Opens every deterministic sample in `data/frames/<clip>/samples.json` (10 per clip, 30 total). On opening a frame it **automatically** runs `detect_frame()` — the configured YOLO11m filtered to the clip's `person`/`car` classes — and pre-fills the canvas editor with the detected boxes (cached per frame; **Reload** re-runs). No manual box selection is needed to preview automatic analysis. Immutable Qwen-VL pre-labels are shown separately in *Provenance*; *Show reference boxes* switches back to them. Saving reviewed GT still requires an explicit Accept / Save / Skip click. |
| **🔢 Count ground truth tab** (`svc preview`) | Plays `data/outputs/gt_preview/<clip>_line.mp4`, rendered with `tracked=[]` and `counts={}`: **only the counting line and IN/OUT labels**, no boxes, counters or predictions. The reviewer enters per-class IN/OUT counts first; *Reveal prediction* shows the model's counts only afterwards. |
| **🎬 Detected video tab** | *Detect and count this video* runs `count_video()` over every frame (YOLO11m + ByteTrack + counting + hysteresis) and displays `detected.json` totals and `overlay.mp4` with boxes, track IDs, line and live/total counts. |

### Components

| Layer | Modules | Responsibility |
|---|---|---|
| Config & contracts | `src/svc/config.py`, `schemas.py`, `cli.py`, `video.py`, `configs/` | Typed Pydantic settings/manifest, normalized geometry schemas, Typer CLI, video metadata. |
| Detection & tracking | `src/svc/detection/base.py`, `yolo_bytetrack.py`, `frame.py` | Ultralytics YOLO wrapper with `model.track(..., persist=True)`, class filtering, per-clip tracker reset, plus single-frame automatic detection for the UI. |
| Line counting | `src/svc/counting/geometry.py`, `line_counter.py`, `pipeline.py`, `viz/overlay.py` | ML-free state machine, crossing interpolation, `unique`/`events`, timing ledger, `detected.json` totals, H.264 overlay with live/total HUD. |
| Annotation | `src/svc/annotate/sampler.py`, `vlm_labeler.py`, `prompts.py`, `parser.py` | Deterministic sampling; lazy local Qwen2.5-VL load; tolerant JSON/coordinate parsing; latency and model provenance. |
| Validation UI | `src/svc/validation/store.py`, `service.py`, `streamlit_app.py`, `box_editor/index.html` | Atomic JSON I/O, review decisions and timers, canvas box editor with callback nonce, automatic per-frame YOLO pre-fill, count-GT protocol enforcement. |
| Evaluation | `src/svc/evaluation/counting_metrics.py`, `matching.py`, `annotation_metrics.py`, `speed.py`, `report.py` | Count MAE/WAPE, Hungarian matching at IoU ≥ 0.5, P/R/F1 and review-effort stats, latency quantiles, markdown/figure output. |
| Static web | `web/`, `scripts/build_web.py`, `vercel.json` | Pure HTML/CSS/JS publication of `reports/metrics.json`, figures and demo. |

### Project tree

```text
SmartVideoCounter/
├─ configs/                 # default.yaml, bytetrack.yaml
├─ apps/streamlit_app.py    # Streamlit launcher
├─ src/svc/
│  ├─ cli.py, config.py, schemas.py, video.py
│  ├─ detection/            # base.py, yolo_bytetrack.py, frame.py
│  ├─ counting/             # geometry.py, line_counter.py, pipeline.py
│  ├─ annotate/             # sampler.py, prompts.py, parser.py, vlm_labeler.py
│  ├─ validation/           # store.py, service.py, streamlit_app.py, box_editor/index.html
│  ├─ evaluation/           # matching.py, annotation_metrics.py, counting_metrics.py,
│  │                        # speed.py, report.py
│  └─ viz/overlay.py
├─ data/
│  ├─ manifests/videos.yaml, videos.example.yaml
│  ├─ prelabels/, reviewed/, ground_truth/counts/   # committed JSON artifacts
│  └─ raw/, frames/, outputs/                       # gitignored media
├─ reports/                 # metrics.json, report.md, figures/, timings.csv
├─ demo/                    # demo.mp4, storyboard.md
├─ docs/                    # PROJECT_PLAN.md, architecture.md, assets/
├─ web/                     # static Vercel results page (index.html, app.js, data.js, assets/)
├─ scripts/build_web.py     # stdlib sync of published artifacts into web/
├─ vercel.json              # static deployment config (outputDirectory: web)
└─ tests/                   # unit/ + integration/
```

### Local setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). On this Windows machine the uv
console-script shims hit application-control error 4551, so module invocation is shown below;
`uv run <cmd>` works on other platforms.

```bash
uv sync --extra count --extra annotate --extra validate --extra eval

# 1. Place the 3 benchmark clips under data/raw/ (see Dataset & Ground Truth), or point
#    data/manifests/videos.yaml at your own static-camera clips.
.venv/Scripts/python.exe -m svc sample                # frames + samples.json
.venv/Scripts/python.exe -m svc prelabel --limit 1    # bounded VLM sample (frame 0 per clip)
.venv/Scripts/python.exe -m svc ui                    # Streamlit: auto-detect + review + count GT

# 2. Counting + prediction-free previews + evaluation
.venv/Scripts/python.exe -m svc count pedestrians_summer_street
.venv/Scripts/python.exe -m svc preview
.venv/Scripts/python.exe -m svc evaluate              # reports/metrics.json, report.md, figures
```

`svc count` also accepts a raw video path plus `--line "x1,y1,x2,y2"`, `--classes`, `--mode`,
`--anchor`, `--in-side`, `--device`, `--warmup`, `--no-overlay`, `--config`, `--manifest`.
Outputs go to `data/outputs/<video_id>/`: `overlay.mp4`, `events.jsonl`, `counts.json`,
`timings.csv`, `detected.json`.

Run tests and linter (unit tests need no weights or GPU; integration tests need `--extra count`):

```bash
.venv/Scripts/python.exe -m pytest tests/unit -q
.venv/Scripts/python.exe -m pytest tests/integration -q
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

---

## Database and Auth

**There is no database and no authentication.** This is a single-reviewer, offline, file-backed
project: every artifact is a versioned JSON file under `data/`, written atomically via
`store.atomic_write_text()` (`.tmp` then replace) so a crash cannot leave a half-written file.

| Path | Contents | Written by |
|---|---|---|
| `data/manifests/videos.yaml` | Clip paths, SHA-256 checksums, counting lines, `in_side`, classes, Pexels sources | Maintainer (versioned) |
| `data/prelabels/<id>/<frame>.json` + `run.json` | Raw immutable Qwen-VL proposals, raw response, model/prompt/device/latency provenance | `svc prelabel` (never touched by UI) |
| `data/reviewed/<id>/<frame>.json` | Box GT with `status`, `reviewer`, `reviewed_at`, `review_seconds`, final boxes | Streamlit Accept / Save / Skip |
| `data/ground_truth/counts/<id>.json` | Per-class IN/OUT count GT, notes, `verified_by` | Streamlit Count GT tab |
| `data/outputs/<id>/` | `overlay.mp4`, `events.jsonl`, `counts.json`, `timings.csv`, `detected.json` | `svc count` |
| `reports/` | `metrics.json`, `report.md`, `figures/`, `timings.csv` | `svc evaluate` |

**Identity and provenance:** the Streamlit sidebar has a *Reviewer name* text field (default
`reviewer`) stored in `st.session_state["svc_reviewer"]` and recorded on every saved decision;
there are no accounts, passwords, roles or login flow. Count GT files are tagged
`verified_by: svc-ai-assisted`; box GT files are tagged `reviewer` or `svc-ai-assisted`. None are
named-human Kenza verifications. Clip integrity is checked against SHA-256 hashes in the manifest.

**If you need multi-user or hosted deployment:** replace the JSON store with an external database
and object storage (e.g. Postgres + S3/Supabase), add authentication, and move inference to a
worker/queue. The current design intentionally avoids these dependencies to stay auditable and
reproducible offline.

---

## References

**Models, tracker and tooling**

- Zhang, Y. et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.*
  ECCV 2022 · [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) ·
  [code](https://github.com/ifzhang/ByteTrack).
- Ultralytics (2024–). *YOLO11* · [documentation](https://docs.ultralytics.com/models/yolo11/).
- Bai, S. et al. (2025). *Qwen2.5-VL Technical Report.* ·
  [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) ·
  [QwenLM/Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL).
- Streamlit · [documentation](https://docs.streamlit.io/).
- Vercel · [static deployment](https://vercel.com/docs/deployments/static).

**Dataset and media credits**

- Pexels video [38045690](https://www.pexels.com/video/pedestrians-cross-busy-city-street-on-summer-day-38045690/)
  (`pedestrians_summer_street`),
  [37494789](https://www.pexels.com/video/dynamic-city-traffic-on-elevated-highway-bridge-37494789/)
  (`highway_bridge_traffic`),
  [2836277](https://www.pexels.com/video/people-waiting-to-cross-the-street-on-the-pedestrian-lane-2836277/)
  (`crosswalk_red_car`). Pexels licence: free to use, modify and redistribute.
- Clip mirror: [`aparsoft/yolo-streamlit-detection-tracking@sample-videos`](https://github.com/aparsoft/yolo-streamlit-detection-tracking).

**Project documents**

- [`docs/architecture.md`](docs/architecture.md) — module contracts, box-GT rubric, provenance.
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — original blueprint and storyboard.
- [`reports/report.md`](reports/report.md), [`reports/metrics.json`](reports/metrics.json),
  [`reports/figures/`](reports/figures/) — published evaluation.
- [`demo/storyboard.md`](demo/storyboard.md) — demo shot list and known run provenance.

---

## Deployment

### Static results page on Vercel (recommended for publishing)

**Live production URL:** <https://smart-video-counter.vercel.app> (public, no sign-in required).

The interactive Streamlit app needs a long-lived Python process (WebSockets), model weights and
file-backed GT, so it **cannot run on Vercel's serverless functions**. The published results are
therefore served as a pure static site from [`web/`](web/), configured by
[`vercel.json`](vercel.json) (`framework: null`, no install/build command,
`outputDirectory: web`, no Python at runtime):

1. Connect `https://github.com/akmeonuzraa/smart-video-counter` to Vercel (Framework: *Other*,
   Root Directory: `/`) or run `vercel` locally.
2. The page renders `reports/metrics.json`, the three figures, the demo video, Pexels attributions
   and provenance disclosures from committed assets under `web/`.
3. After `svc evaluate`, refresh with
   `.venv/Scripts/python.exe scripts/build_web.py` (stdlib-only sync from `reports/` and `demo/`)
   and commit the updated `web/` folder.
4. `web/assets/demo.mp4` is explicitly labelled as recorded with the earlier YOLOv8n run; all
   numbers on the page come from the current YOLO11m report.

### Running the interactive Streamlit app

- **Locally (simplest):** follow [Local setup](#local-setup), then
  `.venv/Scripts/python.exe -m svc ui`.
- **Streamlit Community Cloud or a container host (Render / Fly.io / Railway):** suitable for
  hosting the UI remotely; use a persistent volume for `data/` so reviewed GT survives restarts,
  and expect CPU-only speed unless GPU hardware is attached. Note that the Streamlit app has no
  authentication, so do not expose it publicly without adding an auth layer.

---

## Results & Metrics

Full report: [`reports/report.md`](reports/report.md) · raw metrics:
[`reports/metrics.json`](reports/metrics.json) · charts: [`reports/figures/`](reports/figures/) ·
per-frame timings: [`reports/timings.csv`](reports/timings.csv).

### Counting error (primary line, `unique` mode, 3 clips / 5 clip-class pairs)

| Metric | Value |
|---|---|
| WAPE | **0.211** (Σ\|error\| / Σ GT = 4 / 19) |
| MAE | **0.80** objects per (clip, class) |
| Exact match | **3 / 5** pairs (60%) |

| Clip | Class | GT IN / OUT | Pred IN / OUT | Signed error |
|---|---|---|---|---|
| `crosswalk_red_car` | person | 0 / 0 | 0 / 0 | +0 |
| `crosswalk_red_car` | car | 2 / 0 | 2 / 0 | +0 |
| `highway_bridge_traffic` | car | 6 / 4 | 6 / 5 | +1 |
| `pedestrians_summer_street` | person | 7 / 0 | 4 / 0 | **−3** |
| `pedestrians_summer_street` | car | 0 / 0 | 0 / 0 | +0 |

Errors come from two places: the dense summer-street crowd (several pedestrians in a tight group
were tracked with one ID or never reached the line before the 20 s clip ended) and one extra
receding car counted OUT on the highway bridge. These are tracker/detector limitations, not scoring
artifacts. For comparison, the lighter `yolov8n.pt @ 640` configuration scored 3 IN on pedestrians
and 6 IN / 4 OUT on the highway (4/5 exact pairs) at ~37 ms/frame on the same CPU.

### Annotation quality (3 reviewed frames, 1 per clip, IoU ≥ 0.5)

| Class | GT boxes | VLM boxes | TP | FP | FN | Precision | Recall | F1 | Count MAE/frame |
|---|---|---|---|---|---|---|---|---|---|
| person | 10 | 1 | 1 | 0 | 9 | 1.000 | 0.100 | 0.182 | 3.00 |
| car | 17 | 12 | 12 | 0 | 5 | 1.000 | 0.706 | 0.828 | 1.67 |
| **micro overall** | 27 | 13 | 13 | 0 | 14 | **1.000** | **0.481** | **0.650** | 4.67 |

2 of 3 frames were accepted as proposed and 1 was corrected (acceptance rate 0.667; median review
3.87 s, mean 7.29 s). High precision but low recall reflects the bounded CPU run: on the pedestrian
frame the VLM grouped ~9 people into 1 box, and one crosswalk frame produced a degenerate loop of
repeated boxes (`parse_ok=false`, 0 proposals kept after one repair retry). **VLM boxes are proposals,
not GT** — review is mandatory.

### Speed per frame (steady-state, 10 warm-up frames excluded, 1,770 measured frames)

| Stage | Mean ms | p50 ms | p95 ms | FPS (1000 / mean) |
|---|---|---|---|---|
| `decode_ms` | 2.36 | 2.22 | 3.34 | 423.6 |
| `track_ms` (YOLO11m + ByteTrack) | 558.58 | 556.60 | 623.18 | 1.8 |
| `count_ms` (state machine) | 0.11 | 0.10 | 0.17 | 9550.3 |
| **`pipeline_ms` (headline)** | **558.68** | **556.72** | **623.29** | **1.8** |
| `overlay_ms` (draw + H.264 encode) | 5.36 | 5.22 | 7.09 | 186.7 |
| `total_ms` (end-to-end) | 566.40 | 564.24 | 632.57 | 1.8 |

Environment: Windows 11, Python 3.12.10, Intel i7-11850H (16 logical CPUs), 31.7 GB RAM,
`torch 2.16.0+cpu` (**no CUDA available**; an NVIDIA T1200 4 GB is present but the PyTorch CUDA
index was unreachable from this network), `ultralytics 8.4.258`, `opencv-python 5.1.0.95`,
`transformers 5.27.1`, `streamlit 1.69.0`. Model: `yolo11m.pt`, `imgsz 1280`, `conf 0.3`,
`iou 0.7`. On CPU this is ~15× slower than `yolov8n.pt @ 640` (36.72 ms/frame, 27.2 FPS); switch
back in `configs/default.yaml` for real-time CPU use.

### VLM offline annotation latency (not video FPS)

| Clip | Model / device | Frames | Parse failures | Mean s/frame |
|---|---|---|---|---|
| `pedestrians_summer_street` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 0 | 118.62 |
| `highway_bridge_traffic` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 0 | 260.62 |
| `crosswalk_red_car` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 1 | 1316.71 |

### Metric definitions

- **Counting:** per `(clip, class)` on the primary line, signed error = `pred_total − gt_total`,
  `AE = |error|`, `RE = AE / gt_total` (n/a when GT = 0). `MAE` = mean AE over pairs;
  `WAPE` = Σ AE / Σ GT. Exact-match and direction-exact rates are also reported.
- **Annotation:** class-aware Hungarian matching on IoU at threshold 0.50; TP = same class and
  IoU ≥ 0.5; unmatched pre-labels = FP, unmatched reviewed boxes = FN; micro/per-class P/R/F1,
  mean matched IoU, per-frame count MAE; acceptance/correction rates and review seconds. Two of the
  three `review_seconds` values come from Streamlit UI reviews under `reviewer`; the third is an
  AI-assisted pass (`0.00 s`). None are named-human Kenza annotation times.
- **Speed:** `pipeline_ms` = YOLO + ByteTrack + counting, excluding decode, model load and overlay
  rendering/encoding; `total_ms` adds decode and overlay. Warm-up frames excluded; hardware and
  package versions recorded in `counts.json`, `run.json`, and the report. VLM latency is reported
  separately in seconds per sampled frame.

---

## Dataset & Ground Truth

Three 20 s clips (1280×720, 30 fps, no audio), taken from the first 20 seconds of Pexels videos
mirrored in the `sample-videos` release of
[`aparsoft/yolo-streamlit-detection-tracking`](https://github.com/aparsoft/yolo-streamlit-detection-tracking).
Pexels licence: free to use, modify and redistribute. SHA-256 checksums and counting lines are in
[`data/manifests/videos.yaml`](data/manifests/videos.yaml); raw MP4s are gitignored.

| Clip | Source (Pexels) | Classes | Primary line / IN side |
|---|---|---|---|
| `pedestrians_summer_street` | [38045690](https://www.pexels.com/video/pedestrians-cross-busy-city-street-on-summer-day-38045690/) | person, car | `x=0.50`, `y=0.40..0.96`, `negative` (screen-right; left→right walkers) |
| `highway_bridge_traffic` | [37494789](https://www.pexels.com/video/dynamic-city-traffic-on-elevated-highway-bridge-37494789/) | car | `y=0.55`, `x=0.02..0.98`, `positive` (screen-bottom; approaching traffic) |
| `crosswalk_red_car` | [2836277](https://www.pexels.com/video/people-waiting-to-cross-the-street-on-the-pedestrian-lane-2836277/) | person, car | `x=0.25`, `y=0.62..0.97`, `positive` (screen-left; right→left cars) |

**Sampling:** every 2.0 s → 10 frames per clip (30 sampled JPEGs; `data/frames/` is gitignored).
**Box GT rubric:** every clearly visible `person`/`car` at least ~20 px tall in 720p, tight box,
no duplicates; tiny distant blobs excluded. Vans/SUVs/pickups count as `car`; buses and large
trucks do not. Only the 3 bounded pre-labelled frames (frame 0 of each clip) have reviewed GT:
`data/reviewed/<clip>/000000.json` — two accepted directly from raw VLM proposals in the Streamlit
UI (`reviewer`, with recorded review seconds) and one AI-assisted correction (`svc-ai-assisted`).
Raw immutable VLM responses are committed under `data/prelabels/<clip>/000000.json` alongside
`run.json` provenance.

**Count-GT protocol ("count first, reveal later"):** the Streamlit Count GT tab plays a
prediction-free line-only preview (`svc preview`), collects per-class IN/OUT counts and notes, and
only reveals the model's prediction after the reviewer enters their numbers. Saving always writes
the reviewer's numbers. All three count GT files in `data/ground_truth/counts/` are tagged
`verified_by: svc-ai-assisted` with explicit notes; they are **not** human-verified Kenza counts.
The pedestrian crowd count (7 IN) carries an uncertainty of ±1 due to occlusion.

---

## Limitations & Roadmap

- Static camera only; a moving camera invalidates a fixed image-space line.
- Small curated set (3 clips × 20 s) and only one primary line per clip; results do not generalize.
- ByteTrack can switch IDs after long occlusions, causing double counts or missed counts; the
  dense pedestrian clip shows the latter.
- CPU-only fp32 VLM inference is extremely slow (2–22 minutes per frame), so pre-labeling was
  bounded to 3 frames. On a CUDA GPU with 4-bit quantization, throughput would be much higher.
- Qwen2.5-VL-3B proposals on these 3 CPU frames are high-precision but low-recall overall
  (F1@0.5 = 0.650; person recall 0.100) with one degenerate parse failure; the review step is
  mandatory, and these numbers are reported honestly.
- `yolo11m.pt @ 1280` improves the pedestrian count by 1 but is ~15× slower on CPU than
  `yolov8n.pt @ 640`; the default is a deliberate accuracy-over-speed choice for offline evaluation.
- No authentication or concurrency in the Streamlit app: single reviewer, file-backed storage.
- Demo video provenance: `demo/demo.mp4` reflects the earlier YOLOv8n run; the current YOLO11m
  metrics are in `reports/report.md` and on the static results page.

**Done:** Phases 0–8 (contracts/config, counting core, licensed dataset + AI-assisted count GT,
bounded Qwen-VL pre-labeling, Streamlit validation with automatic detection, evaluation report,
README/docs/demo, static Vercel page).

**Next (optional):** CUDA/4-bit VLM run over all 30 sampled frames; appearance-based track
reconciliation; multi-line and camera-motion support; external DB + auth for hosted multi-user use.

---

## License & Acknowledgements

**AGPL-3.0-only** — see [`LICENSE`](LICENSE). Ultralytics YOLO is distributed under AGPL-3.0;
this project keeps the same license. Model weights (`yolo11m.pt`, `Qwen/Qwen2.5-VL-3B-Instruct`)
and benchmark clips keep their own licenses and are not committed.

Thanks to Ultralytics (YOLO), ByteTrack, Qwen (Qwen2.5-VL), Streamlit, and the Pexels creators
whose clips are attributed in [References](#references) and
[Dataset & Ground Truth](#dataset--ground-truth).
