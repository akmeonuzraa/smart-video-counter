# Smart Video Counter

**Count once. Annotate with a VLM. Validate honestly. Measure.**

[![CI](https://github.com/akmeonuzraa/smart-video-counter/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-green)

Smart Video Counter is an offline computer-vision project that counts objects crossing a line in a
video without counting the same tracked object twice. A small open vision-language model
(Qwen2.5-VL-3B-Instruct) pre-labels sampled frames for review in Streamlit, and the project reports
counting error, annotation quality, and speed per frame.

> **Honesty note:** count ground truth and reviewed box ground truth in this repository were
> produced by an **AI-assisted reviewer (`svc-ai-assisted`)**, not verified by a named human (Kenza).
> The VLM pre-labeling run was **bounded to one sampled frame per clip (3 of 30)** on **CPU-only fp32**
> because this environment had no reachable CUDA PyTorch wheel. All numbers below are reproducible
> from the committed artifacts; details in [`reports/report.md`](reports/report.md).

---

## Demo

[![Demo poster](docs/assets/demo_poster.jpg)](demo/demo.mp4)

[Watch the 67-second demo (MP4, 3.2 MB)](demo/demo.mp4) · [Storyboard](demo/storyboard.md)

---

## What it does

- **Count:** YOLOv8n + ByteTrack + an ML-free line-crossing state machine with hysteresis,
  segment-bounds checks, interpolated crossing points, and `unique` mode (at most one event per
  `track_id` + line).
- **Annotate:** deterministic frame sampling + Qwen2.5-VL strict-JSON box proposals with a tolerant
  parser, coordinate normalization, provenance, latency logging, and one bounded repair retry.
- **Validate:** Streamlit app with a canvas box editor (accept / correct / skip) and a separate
  **count-first, reveal-prediction-later** tab for count GT. Raw pre-labels are immutable.
- **Measure:** counting MAE/WAPE and direction accuracy, annotation P/R/F1@0.5 and human-effort
  stats, per-stage speed per frame, VLM latency, and environment metadata.

---

## Results at a glance

Full report: [`reports/report.md`](reports/report.md) · raw metrics:
[`reports/metrics.json`](reports/metrics.json) · charts: [`reports/figures/`](reports/figures/) ·
per-frame timings: [`reports/timings.csv`](reports/timings.csv).

### Counting error (primary line, `unique` mode, 3 clips / 5 clip-class pairs)

| Metric | Value |
|---|---|
| WAPE | **0.211** (Σ\|error\| / Σ GT = 4 / 19) |
| MAE | **0.80** objects per (clip, class) |
| Exact match | **4 / 5** pairs (80%) |

| Clip | Class | GT IN / OUT | Pred IN / OUT | Signed error |
|---|---|---|---|---|
| `crosswalk_red_car` | person | 0 / 0 | 0 / 0 | +0 |
| `crosswalk_red_car` | car | 2 / 0 | 2 / 0 | +0 |
| `highway_bridge_traffic` | car | 6 / 4 | 6 / 4 | +0 |
| `pedestrians_summer_street` | person | 7 / 0 | 3 / 0 | **−4** |
| `pedestrians_summer_street` | car | 0 / 0 | 0 / 0 | +0 |

The only error is the dense summer-street crowd: several pedestrians in a tight group were tracked
with one ID or never reached the line before the 20 s clip ended. This is a real tracker limitation,
not a scoring artifact.

### Annotation quality (3 reviewed frames, 1 per clip, IoU ≥ 0.5)

| Class | GT boxes | VLM boxes | TP | FP | FN | Precision | Recall | F1 | Count MAE/frame |
|---|---|---|---|---|---|---|---|---|---|
| person | 15 | 1 | 0 | 1 | 15 | 0.000 | 0.000 | 0.000 | 4.67 |
| car | 18 | 12 | 0 | 12 | 18 | 0.000 | 0.000 | 0.000 | 2.67 |
| **micro overall** | 33 | 13 | 0 | 13 | 33 | **0.000** | **0.000** | **0.000** | 7.33 |

All 3 reviewed frames required corrections (acceptance rate 0.000). On this bounded CPU run,
Qwen2.5-VL grouped several people into a single oversized box or localized distant traffic instead of
the foreground cars, and one frame produced a degenerate loop of repeated boxes (`parse_ok=false`,
0 proposals kept after one repair retry). **This is why VLM boxes are proposals, never GT.** See
[`docs/architecture.md`](docs/architecture.md) and the VLM screenshots in the demo.

### Speed per frame (steady-state, 10 warm-up frames excluded, 1,770 measured frames)

| Stage | Mean ms | p50 ms | p95 ms | FPS (1000 / mean) |
|---|---|---|---|---|
| `decode_ms` | 2.42 | 2.32 | 3.54 | 413.6 |
| `track_ms` (YOLOv8n + ByteTrack) | 36.64 | 34.99 | 40.43 | 27.3 |
| `count_ms` (state machine) | 0.08 | 0.08 | 0.12 | 12042.5 |
| **`pipeline_ms` (headline)** | **36.72** | **35.06** | **40.53** | **27.2** |
| `overlay_ms` (draw + H.264 encode) | 4.96 | 4.89 | 6.45 | 201.7 |
| `total_ms` (end-to-end) | 44.10 | 42.47 | 48.75 | 22.7 |

Environment: Windows 11, Python 3.12.10, Intel i7-11850H (16 logical CPUs), 31.7 GB RAM,
`torch 2.16.0+cpu` (**no CUDA available**; an NVIDIA T1200 4 GB is present but the PyTorch CUDA
index was unreachable from this network), `ultralytics 8.4.258`, `opencv-python 5.1.0.95`,
`transformers 5.27.1`, `streamlit 1.69.0`. Model: `yolov8n.pt`, `imgsz 640`, `conf 0.25`, `iou 0.7`.

### VLM offline annotation latency (not video FPS)

| Clip | Model / device | Frames | Parse failures | Mean s/frame |
|---|---|---|---|---|
| `pedestrians_summer_street` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 0 | 118.62 |
| `highway_bridge_traffic` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 0 | 260.62 |
| `crosswalk_red_car` | Qwen2.5-VL-3B-Instruct / cpu fp32 | 1 | 1 | 1316.71 |

---

## Architecture

Smart Video Counter is **two offline pipelines sharing one manifest and file-backed JSON artifacts**.
Streamlit is a pure review UI — it never loads YOLO or Qwen-VL and never performs inference.

```text
                       data/manifests/videos.yaml
                       (clips, lines, classes, in_side)
                                   │
            ┌──────────────────────┴──────────────────────┐
            │                                             │
   COUNT PIPELINE                               ANNOTATE + VALIDATE PIPELINE
   svc count <video>                            svc sample (every 2 s)
      │                                             │  data/frames/<id>/*.jpg + samples.json
      ▼                                             ▼
   YOLOv8n + ByteTrack                          Qwen2.5-VL-3B-Instruct (local, offline)
   detection/yolo_bytetrack.py                  annotate/vlm_labeler.py + prompts.py
      │  boxes + persistent track IDs               │  strict JSON on 0–1000 scale
      ▼                                             ▼
   LineCounter state machine                    annotate/parser.py: clamp/normalize/validate
   counting/geometry.py + line_counter.py           │  (+1 bounded repair retry)
      │  signed distance, hysteresis,               ▼
      │  segment bounds, unique/events          data/prelabels/<id>/<frame>.json
      ▼                                         (IMMUTABLE raw proposals + provenance)
   data/outputs/<id>/                               │
     overlay.mp4 · events.jsonl                     ▼
     counts.json  · timings.csv                svc ui (Streamlit, validation/)
                                                 Tab 1: accept / correct / skip boxes
                                                 Tab 2: count first, reveal prediction later
      │                                             │
      │                                             ▼
      │                                         data/reviewed/<id>/<frame>.json (box GT)
      │                                         data/ground_truth/counts/<id>.json (count GT)
      └──────────────────────┬──────────────────────┘
                             ▼
                  svc evaluate / svc report
     evaluation/ → reports/metrics.json, report.md,
                   figures/*.png, timings.csv
```

### Components

| Layer | Modules | Responsibility |
|---|---|---|
| Config & contracts | `src/svc/config.py`, `schemas.py`, `cli.py`, `video.py`, `configs/` | Typed Pydantic settings/manifest, normalized geometry schemas, Typer CLI, video metadata; tracker hyperparameters in `configs/bytetrack.yaml`. |
| Detection & tracking | `src/svc/detection/base.py`, `yolo_bytetrack.py` | Ultralytics YOLOv8 wrapper with `model.track(..., persist=True)`, class filtering, per-clip tracker reset. |
| Line counting | `src/svc/counting/geometry.py`, `line_counter.py`, `pipeline.py`, `viz/overlay.py` | ML-free state machine, crossing interpolation, `unique`/`events` modes, frame timing ledger, H.264 overlay with boxes, track IDs, line, live counters and crossing flashes. |
| Annotation | `src/svc/annotate/sampler.py`, `vlm_labeler.py`, `prompts.py`, `parser.py` | Deterministic frame sampling; lazy local Qwen2.5-VL load (greedy, fixed seed, CUDA bf16/fp16 or 4-bit, CPU fp32); tolerant JSON/coordinate parsing; latency and model provenance. |
| Validation UI | `src/svc/validation/store.py`, `service.py`, `streamlit_app.py`, `box_editor/index.html` | Atomic JSON I/O, review decisions and timers, zero-dependency canvas box editor with callback nonce, prediction-free GT preview rendering, count-GT protocol enforcement. |
| Evaluation | `src/svc/evaluation/counting_metrics.py`, `matching.py`, `annotation_metrics.py`, `speed.py`, `report.py` | Count MAE/WAPE and direction accuracy; class-aware Hungarian matching at IoU ≥ 0.5; P/R/F1 and review-effort stats; latency quantiles and environment capture; markdown/figure/timings output. |

### Counting pipeline

1. **Detect and track:** YOLOv8 detects `person`/`car`; ByteTrack assigns persistent IDs (tracker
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

### Design invariants

- **Manifest-driven:** clips, counting lines, `in_side`, classes and SHA-256 checksums live in
  `data/manifests/videos.yaml`; no geometry is hard-coded in the pipelines.
- **Immutable proposals:** raw VLM responses under `data/prelabels/` are never modified; every
  correction is written to a separate `data/reviewed/<id>/<frame>.json`.
- **Separate count GT and box GT:** the Count GT tab shows a prediction-free, line-only video
  (`svc preview`) and reveals the model's counts only after the reviewer enters theirs, so counting
  metrics are not anchored on the prediction.
- **Atomic artifacts and honest timing:** JSON/status writes are atomic; per-frame timings record
  `decode_ms`, `track_ms`, `count_ms`, `pipeline_ms`, `overlay_ms`, `total_ms`, with warm-up frames
  excluded from headline speed; VLM latency is reported separately in seconds per sampled frame.

Full module contracts, provenance details and the box-GT rubric are in
[`docs/architecture.md`](docs/architecture.md).

---

## Quickstart

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). On this Windows machine the uv
console-script shims hit application-control error 4551, so module invocation is shown below;
`uv run <cmd>` works on other platforms.

```bash
uv sync --extra count --extra annotate --extra validate --extra eval

# 1. Place the 3 benchmark clips under data/raw/ (see Dataset below), or point
#    data/manifests/videos.yaml at your own static-camera clips.
.venv/Scripts/python.exe -m svc sample                # frames + samples.json
.venv/Scripts/python.exe -m svc prelabel --limit 1    # bounded VLM sample (frame 0 per clip)
.venv/Scripts/python.exe -m svc ui                    # Streamlit: review boxes + confirm count GT

# 2. Counting + prediction-free previews + evaluation
.venv/Scripts/python.exe -m svc count pedestrians_summer_street
.venv/Scripts/python.exe -m svc preview
.venv/Scripts/python.exe -m svc evaluate              # reports/metrics.json, report.md, figures
```

`svc count` also accepts a raw video path plus `--line "x1,y1,x2,y2"`, `--classes`, `--mode`,
`--anchor`, `--in-side`, `--device`, `--warmup`, `--no-overlay`, `--config`, `--manifest`.
Outputs go to `data/outputs/<video_id>/`: `overlay.mp4`, `events.jsonl`, `counts.json`, `timings.csv`.

Run tests and linter (the unit tests need no weights or GPU; integration tests need `--extra count`):

```bash
.venv/Scripts/python.exe -m pytest tests/unit -q
.venv/Scripts/python.exe -m pytest tests/integration -q
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

---

## Dataset & ground truth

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
`data/reviewed/<clip>/000000.json`, drafted from visually checked YOLOv8n detections with duplicate
 detections removed and one missed distant car added. Raw immutable VLM responses are committed
under `data/prelabels/<clip>/000000.json` alongside `run.json` provenance.

**Count-GT protocol ("count first, reveal later"):** the Streamlit Count GT tab plays a
prediction-free line-only preview (`svc preview`), collects per-class IN/OUT counts and notes, and
only reveals the model's prediction after the reviewer enters their numbers. Saving always writes
the reviewer's numbers. All three count GT files in `data/ground_truth/counts/` are tagged
`verified_by: svc-ai-assisted` with explicit notes; they are **not** human-verified Kenza counts.
The pedestrian crowd count (7 IN) carries an uncertainty of ±1 due to occlusion.

---

## Metrics definitions

- **Counting:** per `(clip, class)` on the primary line, signed error = `pred_total − gt_total`,
  `AE = |error|`, `RE = AE / gt_total` (n/a when GT = 0). `MAE` = mean AE over pairs;
  `WAPE` = Σ AE / Σ GT. Exact-match and direction-exact rates are also reported.
- **Annotation:** class-aware Hungarian matching on IoU at threshold 0.50; TP = same class and
  IoU ≥ 0.5; unmatched pre-labels = FP, unmatched reviewed boxes = FN; micro/per-class P/R/F1,
  mean matched IoU, per-frame count MAE; acceptance/correction rates and review seconds.
  `review_seconds` here are for the AI-assisted pass, not human annotation time.
- **Speed:** `pipeline_ms` = decode-independent YOLOv8 + ByteTrack + counting; `total_ms` adds
  decode and overlay rendering/encoding. Warm-up frames excluded; hardware and package versions
  recorded in `counts.json`, `run.json`, and the report. VLM latency is reported separately in
  seconds per sampled frame.

---

## Limitations

- Static camera only; a moving camera invalidates a fixed image-space line.
- Small curated set (3 clips × 20 s) and only one primary line per clip; results do not generalize.
- ByteTrack can switch IDs after long occlusions, causing double counts or missed counts; the
  dense pedestrian clip shows the latter.
- CPU-only fp32 VLM inference is extremely slow (2–22 minutes per frame), so pre-labeling was
  bounded to 3 frames. On a CUDA GPU with 4-bit quantization, throughput would be much higher.
- Qwen2.5-VL-3B proposals in this run had zero IoU ≥ 0.5 matches with reviewed boxes and one
  degenerate parse failure; the review step is mandatory, and these numbers are reported honestly.
- No authentication or concurrency in the Streamlit app: single reviewer, file-backed storage.

---

## Project structure

```text
SmartVideoCounter/
├─ configs/                 # default.yaml, bytetrack.yaml
├─ apps/streamlit_app.py    # streamlit launcher
├─ src/svc/
│  ├─ cli.py, config.py, schemas.py, video.py
│  ├─ detection/            # yolo_bytetrack.py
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
└─ tests/                   # unit/ + integration/
```

---

## Roadmap

- [x] Phase 0–1: contracts, config, manifest, repo skeleton, CI
- [x] Phase 2: YOLOv8 + ByteTrack counting core, overlay, CLI, tests
- [x] Phase 3: 3 licensed clips, manifest with SHA-256, count GT (AI-assisted)
- [x] Phase 4: Qwen-VL pre-labeling, parser, provenance, bounded CPU run
- [x] Phase 5: Streamlit validation app, box editor, accept/correct/skip, count-GT tab
- [x] Phase 6: counting error, annotation quality, speed report, figures
- [x] Phase 7–8: README results, architecture docs, demo video, packaging
- [ ] Optional next: CUDA/4-bit VLM run over all 30 sampled frames; appearance-based track
  reconciliation; multi-line and camera-motion support.

Architecture, metric definitions, and the original blueprint live in
[`docs/architecture.md`](docs/architecture.md) and [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

---

## License & acknowledgements

**AGPL-3.0-only** — see [`LICENSE`](LICENSE). Ultralytics YOLOv8 is distributed under AGPL-3.0;
this project keeps the same license. Model weights (`yolov8n.pt`, `Qwen/Qwen2.5-VL-3B-Instruct`)
and benchmark clips keep their own licenses and are not committed.

Thanks to Ultralytics (YOLOv8), ByteTrack, Qwen (Qwen2.5-VL), Streamlit, and the Pexels creators
whose clips are attributed above.
