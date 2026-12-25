# Smart Video Counter — Project Blueprint

> **Pitch:** An offline computer-vision pipeline that counts objects crossing a line in a video exactly once, uses a small open VLM to pre-label frames for human validation, and reports counting error, annotation quality, and per-frame speed.

---

## 1. Scope and success criteria

### What the finished project must do

| Pillar | Deliverable |
|---|---|
| **Count** | YOLOv8 detects objects, ByteTrack keeps identities, and a per-track state machine counts each object only once per line. Outputs: annotated MP4, `events.jsonl`, `counts.json`. |
| **Annotate** | A small open Qwen-VL model pre-labels sampled frames with boxes + class names. Pre-labels are stored separately from human edits. |
| **Validate** | A Streamlit app lets the reviewer accept, move, resize, add, or delete VLM boxes, and separately confirm ground-truth counts. |
| **Measure** | A reproducible report covering counting error, VLM annotation quality, and latency/FPS per frame, with hardware details. |
| **Publish** | A clean GitHub repo with README, architecture, metrics, tests, license, and a 60–75 second demo video. |

### MVP assumptions (change these only if needed)

- Offline video files, **fixed camera**, single primary counting line, 2–3 target classes (default: `person`, `car`).
- One reviewer, small curated dataset: **3–5 clips of 10–30 seconds** (720p/1080p).
- Counting mode default: **`unique`** — at most one count per `(track_id, line_id)`; the first confirmed crossing determines direction. Optional `events` mode counts every confirmed crossing (needed for entry/exit occupancy).
- Human-reviewed frame labels are the ground truth for **annotation quality**.
- Human-verified clip counts are the ground truth for **counting error**.
- Not in MVP: live RTSP, multi-camera re-identification, training/fine-tuning models, user accounts.

### Definition of done

1. `svc count` runs end to end on every benchmark clip and produces overlay, events, and counts.
2. `svc prelabel` produces VLM pre-labels for all sampled frames with provenance and timings.
3. The Streamlit app saves reviewed labels and verified count ground truth; raw pre-labels remain untouched.
4. `svc evaluate` / `svc report` produce `reports/metrics.json`, `reports/report.md`, and figures.
5. Synthetic unit tests prove no double counting for jitter, partial approaches, reverse crossings, and out-of-segment crossings.
6. A fresh clone can reproduce the report from the README instructions; CI is green.
7. README, demo video, licenses, and limitations are published on GitHub.

### Illustrative baseline targets (validate, then adjust)

- Counting: exact total on most low-occlusion clips; report every miss; WAPE ≤ 10% overall once a baseline exists.
- Annotation: report VLM F1@0.5 and edit/acceptance rate rather than forcing a target; aim for a pre-label acceptance rate high enough to save review time.
- Speed: YOLOv8n at 640 px, target ≥ 25–30 FPS on a mid-range GPU, measured and reported honestly; VLM throughput reported separately in seconds/frame.

---

## 2. Architecture

### 2.1 Two pipelines sharing artifacts

```mermaid
flowchart TB
  subgraph ANN[Annotation pipeline - offline]
    M[data/manifests/videos.yaml] --> S[Frame sampler]
    S --> V[Qwen-VL pre-labeler]
    V --> P[("prelabels/*.json")]
    P --> U[Streamlit validation UI]
    U --> R[("reviewed/*.json = box GT")]
    U --> G[("ground_truth/counts = count GT")]
  end

  subgraph CNT[Counting pipeline]
    M --> D[YOLOv8 detector]
    D --> T[ByteTrack tracker]
    T --> L[Line-crossing counter]
    L --> O[("overlay.mp4, events.jsonl, counts.json")]
  end

  R --> AM[Annotation metrics]
  O --> CM[Counting metrics]
  G --> CM
  CNT --> SM[Speed benchmark]
  V --> SM
  AM --> RP[reports/metrics.json + report.md + figures]
  CM --> RP
  SM --> RP
```

**Key separation:** VLM pre-labeling and YOLO inference are offline batch jobs. Streamlit only reads/writes JSON artifacts and displays precomputed overlays, so the UI stays responsive and the heavy models never compete for GPU memory.

### 2.2 Components and responsibilities

| Module | Responsibility |
|---|---|
| `config.py`, `schemas.py` | Load/validate YAML config; one shared set of Pydantic models (boxes, labels, events, counts, metrics). |
| `video.py` | Probe fps/size/frame count, deterministic frame iteration, MP4 writing (H.264 via ffmpeg). |
| `detection/yolo_bytetrack.py` | Adapter around Ultralytics YOLOv8 + `model.track(..., tracker="bytetrack.yaml")`. Returns `TrackedObject`s. Tracker session is reset per video. Swappable behind a protocol. |
| `counting/geometry.py` | Line representation, signed distance, side test, segment projection, anchor point extraction. |
| `counting/line_counter.py` | **Pure, ML-free state machine** that consumes tracked objects and emits crossing events. Fully unit-testable. |
| `counting/pipeline.py` | Orchestrates frame loop: detect/track → count → timers → overlay video → event/count JSON. |
| `annotate/sampler.py` | Select frames deterministically (e.g., every 1 s), save JPG + sample index. |
| `annotate/vlm_labeler.py` | Load Qwen-VL, run inference, write pre-label JSON with model/prompt provenance and latency. |
| `annotate/prompts.py`, `parser.py` | Versioned prompt templates; robust JSON extraction, schema validation, coordinate normalization, clamped boxes. |
| `validation/store.py`, `service.py` | Per-sample JSON persistence, atomic writes, review statistics, GT count persistence. |
| `validation/streamlit_app.py` + `box_editor/` | Review UI and bidirectional HTML/JS canvas editor component. |
| `evaluation/matching.py` | IoU + Hungarian matching per class at IoU thresholds. |
| `evaluation/annotation_metrics.py` | Precision/recall/F1, count MAE, localization, accept/correct rates, review speed. |
| `evaluation/counting_metrics.py` | Per-clip/class absolute and relative error, MAE, WAPE, exact-match rate. |
| `evaluation/speed.py` | Per-stage timing, warm-up, CUDA synchronization, percentiles, environment capture. |
| `evaluation/report.py` | Write `metrics.json`, `report.md`, charts (matplotlib). |
| `cli.py` | Typer CLI: `fetch-assets`, `sample`, `prelabel`, `count`, `benchmark`, `evaluate`, `report`, `demo`. |
| `viz/overlay.py` | Draw boxes, track IDs, anchors, lines, in/out sides, live counters, crossing flash. |

### 2.3 Stack

| Layer | Choice | Why |
|---|---|---|
| Runtime | Python 3.11 + `uv` | Best compatibility across PyTorch / Ultralytics / Qwen-VL; reproducible lockfile. |
| Detection + tracking | `ultralytics` YOLOv8n (default), `yolov8s` for comparison; built-in ByteTrack with `configs/bytetrack.yaml` | Small dependency footprint; canonical YOLOv8 + ByteTrack implementation. |
| VLM pre-labeling | `Qwen/Qwen2.5-VL-3B-Instruct` (default), optional 7B or newer small Qwen3-VL; `transformers` + `qwen-vl-utils`; optional `bitsandbytes` 4-bit | Small enough for a single consumer/prosumer GPU; supports grounded boxes. |
| Video/image | OpenCV, NumPy, Pillow, ffmpeg | Decode, draw, encode browser-friendly H.264. |
| Validation | Streamlit + a small custom HTML/JS canvas component | Meets the Streamlit requirement with real box editing instead of fragile widgets. |
| Evaluation | SciPy (`linear_sum_assignment`), pandas, matplotlib | Lightweight and sufficient for the small benchmark. |
| Quality | pytest, ruff, pre-commit (optional), GitHub Actions | CI runs unit tests without downloading model weights. |

> **License warning:** Ultralytics YOLOv8 and its weights are AGPL-3.0 (or require a commercial Ultralytics license). An open-source repo using them should therefore be **AGPL-3.0** unless you replace the detector or buy a license. Verify current Ultralytics terms and all clip/model licenses before publishing.

---

## 3. Repository structure

```text
SmartVideoCounter/
├─ README.md
├─ LICENSE
├─ pyproject.toml
├─ uv.lock
├─ .gitignore
├─ .github/workflows/ci.yml
├─ configs/
│  ├─ default.yaml              # detector, tracker, counting, sampling, VLM settings
│  └─ bytetrack.yaml            # tuned ByteTrack config
├─ src/svc/
│  ├─ __init__.py
│  ├─ cli.py
│  ├─ config.py
│  ├─ schemas.py
│  ├─ video.py
│  ├─ detection/
│  │  ├─ __init__.py
│  │  └─ yolo_bytetrack.py
│  ├─ counting/
│  │  ├─ __init__.py
│  │  ├─ geometry.py
│  │  ├─ line_counter.py
│  │  └─ pipeline.py
│  ├─ annotate/
│  │  ├─ __init__.py
│  │  ├─ sampler.py
│  │  ├─ vlm_labeler.py
│  │  ├─ prompts.py
│  │  └─ parser.py
│  ├─ validation/
│  │  ├─ __init__.py
│  │  ├─ store.py
│  │  ├─ service.py
│  │  ├─ streamlit_app.py
│  │  └─ box_editor/
│  │     └─ index.html          # canvas: drag/resize/draw/delete boxes
│  ├─ evaluation/
│  │  ├─ __init__.py
│  │  ├─ matching.py
│  │  ├─ annotation_metrics.py
│  │  ├─ counting_metrics.py
│  │  ├─ speed.py
│  │  └─ report.py
│  └─ viz/
│     ├─ __init__.py
│     └─ overlay.py
├─ apps/
│  └─ streamlit_app.py          # streamlit run apps/streamlit_app.py
├─ data/
│  ├─ manifests/
│  │  ├─ videos.example.yaml
│  │  └─ videos.yaml            # clips, lines, classes, license, sha256
│  ├─ raw/                      # ignored: downloaded clips
│  ├─ frames/                   # ignored: sampled frames
│  ├─ prelabels/                # generated: raw VLM labels (not human-edited)
│  ├─ reviewed/                 # committed: human-validated labels (= box GT)
│  ├─ ground_truth/             # committed: verified count GT JSON
│  └─ outputs/                  # ignored: overlays, events, counts
├─ tests/
│  ├─ conftest.py
│  ├─ fixtures/
│  │  └─ synthetic_tracks.json
│  ├─ unit/
│  │  ├─ test_geometry.py
│  │  ├─ test_line_counter.py
│  │  ├─ test_parser.py
│  │  ├─ test_matching.py
│  │  ├─ test_metrics.py
│  │  └─ test_store.py
│  └─ integration/
│     ├─ test_counter_pipeline.py
│     └─ test_evaluation_end_to_end.py
├─ reports/
│  ├─ figures/
│  ├─ metrics.json
│  └─ report.md
├─ docs/
│  ├─ PROJECT_PLAN.md
│  ├─ architecture.md
│  ├─ evaluation.md
│  └─ assets/                   # screenshots, poster, compressed demo
└─ demo/
   ├─ demo.mp4                  # ~60–75 s, H.264, ideally < 20 MB (or linked asset)
   └─ storyboard.md
```

**Commit:** source, tests, configs, manifests, reviewed labels, GT counts, reports, compressed demo, docs.
**Ignore:** `data/raw/`, `data/frames/`, `data/outputs/`, model weights, `.venv/`, caches, large logs. Small pre-label samples can be committed under `data/examples/` for documentation.

> **Git note:** this `SmartVideoCounter` folder currently sits inside the larger `Kenza` git repository (which has no commits). For a standalone GitHub repo, run `git init` inside `SmartVideoCounter` (and keep it out of the parent repo), or move it to its own directory before publishing.

---

## 4. Data contracts

**Conventions**

- All boxes `[x1, y1, x2, y2]` and line points are **normalized to `[0, 1]`**, origin top-left. This is resolution-independent and matches overlay scaling. VLM coordinates are converted in the parser.
- `total = in + out` in both counting modes.
- Raw pre-labels are immutable; reviewed labels live in a separate folder.

### 4.1 Video manifest (`data/manifests/videos.yaml`)

```yaml
videos:
  - id: street_01
    path: data/raw/street_01.mp4
    source_url: "https://..."
    license: "CC0-1.0"          # record the exact license; keep proof
    sha256: "<download checksum>"
    fps: 30
    width: 1920
    height: 1080
    classes: [person, car]
    lines:
      - id: main
        a: [0.48, 0.05]
        b: [0.52, 0.95]
        in_side: positive       # side of left normal of A->B that means "in"
```

For the benchmark, each clip has one `primary_line`; the counter supports multiple lines by keying state on `(line_id, track_id)`.

### 4.2 Pre-label JSON (`data/prelabels/<video_id>/<frame_index>.json`)

```json
{
  "schema_version": 1,
  "sample_id": "street_01__f000120",
  "video_id": "street_01",
  "frame_index": 120,
  "timestamp_s": 4.0,
  "image": "data/frames/street_01/000120.jpg",
  "frame_size": [1920, 1080],
  "source": {
    "kind": "vlm",
    "model": "Qwen/Qwen2.5-VL-3B-Instruct",
    "revision": "<hugging-face-commit>",
    "prompt_version": "v1",
    "seed": 42,
    "quantization": "none",
    "latency_s": 4.82
  },
  "parse_ok": true,
  "objects": [
    {"label": "person", "bbox": [0.120, 0.340, 0.210, 0.780]}
  ],
  "raw_response": "<exact model output>"
}
```

### 4.3 Reviewed JSON (`data/reviewed/<video_id>/<frame_index>.json`)

```json
{
  "schema_version": 1,
  "sample_id": "street_01__f000120",
  "video_id": "street_01",
  "frame_index": 120,
  "reviewer": "kenza",
  "reviewed_at": "2026-12-25T10:15:00Z",
  "status": "corrected",
  "review_seconds": 18.4,
  "objects": [
    {"label": "person", "bbox": [0.123, 0.338, 0.214, 0.777]}
  ]
}
```

- `status`: `accepted` (boxes unchanged and complete), `corrected` (modified; empty list is valid and means a truly empty frame), `skipped` (unusable frame, excluded from GT).
- Review rubric: every visible target-class object must be boxed with a tight box; no duplicates; labels from the fixed class list. Acceptance requires checking the whole frame for missed objects, not just approving the proposals.

### 4.4 Count outputs

`data/outputs/<video_id>/events.jsonl` — one event per confirmed crossing:

```json
{"video_id":"street_01","track_id":17,"label":"person","line_id":"main","direction":"in","frame_index":142,"timestamp_s":4.733,"anchor":[0.54,0.82],"crossing_point":[0.50,0.61]}
```

`data/outputs/<video_id>/counts.json`:

```json
{
  "video_id": "street_01",
  "mode": "unique",
  "counts": {
    "main": {
      "person": {"in": 6, "out": 1, "total": 7},
      "car": {"in": 2, "out": 0, "total": 2}
    }
  },
  "run": {
    "model": "yolov8n.pt",
    "imgsz": 640,
    "conf": 0.25,
    "tracker": "bytetrack",
    "tracker_config": "configs/bytetrack.yaml",
    "video_sha256": "<sha256>"
  }
}
```

### 4.5 Count ground truth (`data/ground_truth/counts/<video_id>.json`)

Same `counts` shape plus verification metadata:

```json
{
  "video_id": "street_01",
  "mode": "unique",
  "counts": {
    "main": {
      "person": {"in": 6, "out": 1, "total": 7},
      "car": {"in": 2, "out": 0, "total": 2}
    }
  },
  "verified_by": "kenza",
  "verified_at": "2026-12-25T11:00:00Z",
  "notes": "Person briefly occluded by the white van at 0:11; one continuous person."
}
```

Count GT is obtained by watching the clip (raw video with the line drawn, **before** revealing the prediction), not by summing sampled frame boxes. Counting and annotation ground truths are separate on purpose.

---

## 5. Core algorithms

### 5.1 Counting once — YOLOv8 + ByteTrack + line state machine

**Frame loop**

1. Decode frame; run YOLOv8 with target classes, `conf`, `iou`, `imgsz=640`.
2. Track with ByteTrack (`configs/bytetrack.yaml`). Reset the tracker for each video. Set `track_buffer` according to fps (roughly 0.5–1.0 s of frames) to survive short occlusions.
3. Produce `TrackedObject(track_id, label, bbox, conf)`. Drop detections without a confirmed `track_id` and tracks younger than `min_track_age` frames.

**Geometry**

- Anchor point: bottom-center of the box by default (configurable per class, e.g., centroid). The anchor represents where the object touches the ground plane and is much less noisy than the box center.
- Line from `A` to `B`:  
  `s(P) = cross(B - A, P - A)` (sign tells the side),  
  `t(P) = dot(P - A, B - A) / |B - A|²` (0 ≤ t ≤ 1 means the perpendicular projection lies on the segment).
- The stable side only changes when `|s| > δ` (hysteresis band, configurable, e.g., 1% of frame height or 6–12 px) for at least `min_confirm_frames` consecutive frames. This suppresses box jitter around the line.

**State machine** — state per `(track_id, line_id)`:

```text
UNKNOWN --(s > +δ for N frames)--> POS
UNKNOWN --(s < -δ for N frames)--> NEG
POS --(s < -δ for N frames)--> NEG   [emit crossing, positive -> negative]
NEG --(s > +δ for N frames)--> POS   [emit crossing, negative -> positive]
```

- When a stable side flips, linearly interpolate the anchor between the previous and current frame to find the point where `s = 0`. Emit an event only if that crossing point satisfies `0 ≤ t ≤ 1` (on the drawn segment, not its infinite extension).
- Direction is `in` if the object lands on the `in_side` of the line, else `out`.
- `mode: unique` (default): each `(track_id, line_id)` emits **at most one event**; the first confirmed crossing sets its direction.
- `mode: events`: every confirmed crossing emits an event (entry + exit monitoring). `total = in + out`.
- `track_id` reassignment or class is fixed per track; ignore classes not in the manifest.

**Guardrails against false counts**

- Hysteresis + confirmation frames stop jitter/lingering on the line from counting repeatedly.
- Approaching the line and returning without crossing the hysteresis band never emits an event.
- `min_track_age` suppresses ghost tracks from unstable detections.
- One event per track in `unique` mode makes repeated counting impossible within a track's lifetime.

**Honest limitation:** ByteTrack cannot keep an ID through a very long occlusion. A new ID after track expiry can produce a second count. Mitigations: tune `track_buffer`, use `unique` mode, choose clips with short occlusions, document misses; optional Phase-2 extension: reconcile new tracks with recently lost counted tracks using an appearance embedding and a similarity threshold.

**Overlay video:** boxes + class + track ID, anchor dot, the counting line with `IN`/`OUT` labels, per-class counters, and a short highlight at each crossing. Encode H.264 (`yuv420p`) for browser playback.

**Required unit tests (synthetic trajectories, no video/model):**

| Scenario | Expected |
|---|---|
| Straight crossing from negative to positive, inside segment | 1 event, direction correct |
| Jitter around line within ±δ | 0 events |
| Approach to line and return | 0 events |
| Forward crossing, linger, then leave forward | 1 event |
| Two steady objects | 2 events, one each |
| Crossing outside segment bounds | 0 events |
| Fast object crossing in a single frame | 1 event, interpolated crossing inside segment |
| Reverse crossing | direction flips correctly |
| Same track crosses again in `unique` vs `events` mode | 0 new vs 1 new event |
| Non-target class / missing track ID / young track | ignored |

### 5.2 VLM pre-labeling — Qwen-VL as a proposal generator

- **Sampling:** every `sample_every_s` seconds (e.g., 1 s → 10–15 frames per clip), deterministic; save frame index, timestamp, and JPG. Annotation quality is measured on this sample, not claimed for every frame.
- **Model:** default `Qwen/Qwen2.5-VL-3B-Instruct`; record exact revision from the Hugging Face cache. bf16 if GPU memory allows, otherwise 4-bit (`bitsandbytes`), otherwise CPU with a warning about speed. A 7B or newer small Qwen3-VL variant can be added as a comparison run if hardware allows.
- **Prompt (versioned in `prompts.py`):** target class list, task description, strict JSON schema, one box per visible object, no duplicates, empty list for empty scenes, no prose or markdown. Example requested shape:

  ```json
  {"objects":[{"label":"person","bbox":[x1,y1,x2,y2]}]}
  ```

- **Coordinates:** prompt for coordinates in the original frame's pixel space where supported. The parser accepts pixel, `0–1000`, or `0–1` conventions via a configurable `coordinate_mode` with auto-detection, converts to normalized `[0,1]`, clamps to the frame, and drops zero-area/inverted boxes. Ambiguous or invalid output is logged (`parse_ok=false`); one bounded repair retry is allowed; nothing is invented silently.
- **Decoding:** greedy/deterministic (`do_sample=False`, fixed seed recorded) for reproducibility; `max_new_tokens` sized for the number of objects.
- **Provenance:** store model ID, revision, prompt version, quantization, seed, latency, and raw response with every pre-label.
- **Positioning:** VLM boxes are approximate and can miss small/occluded objects. They are **proposals for a human**, never ground truth.

### 5.3 Streamlit validation app

Launch: `streamlit run apps/streamlit_app.py`. Two working tabs plus a sidebar.

**Tab 1 — Frame labels (annotation quality)**

- Select clip and sample, or jump to the next unreviewed frame; progress indicator.
- Canvas shows the frame with colored boxes, class labels, and the VLM proposals.
- Custom component `box_editor`: drag/resize boxes with handles, draw a new box, select + change class, delete a box. Emits `{boxes, selected_id}` through the Streamlit component protocol.
- Actions:
  - **Accept unchanged** → `status=accepted`, save current boxes.
  - **Save corrections** → `status=corrected`, save edited boxes (including empty).
  - **Skip frame** → `status=skipped`, excluded from GT.
- Measure `review_seconds` from frame load to save; persist reviewed JSON atomically (`.tmp` → replace). Raw pre-labels are never overwritten.
- Keyboard shortcuts (optional): `A` accept, `S` save, `Delete` remove, `N` next unreviewed.
- If the custom component becomes a time sink, use a maintained Streamlit canvas widget for the MVP and keep the store/service boundary unchanged.

**Tab 2 — Count ground truth (counting error)**

- Select clip. Show the raw clip with the counting line and IN/OUT sides drawn (no counters, no prediction).
- Reviewer enters counts per class and direction (total required; in/out when clear).
- **Reveal prediction** button shows predicted counts side by side; reviewer can still correct their count before saving.
- Save to `data/ground_truth/counts/<video_id>.json` with reviewer/timestamp/notes.
- This "count first, reveal later" flow avoids anchoring the GT on the model's output.

**Non-goals for the UI:** no model inference inside Streamlit, no authentication, no concurrent editors. Single reviewer + file storage is enough for the MVP.

### 5.4 Measurement

#### A. Counting error

Unit of evaluation: `(clip, class)` for the primary line; headline numbers across all pairs.

- Signed error: `e = pred_total - gt_total`
- Absolute error: `AE = |e|`
- Relative error: `RE = AE / gt_total` for `gt_total > 0`; for zero GT, report exact/absolute error only (do not divide by zero).
- **MAE** = mean(AE) across `(clip, class)` pairs.
- **WAPE** = `Σ|e| / Σ gt_total` across pairs (robust overall relative error; state denominator explicitly).
- **Exact-match rate** and **within-±1 rate** per clip/class.
- Direction accuracy (`in`/`out`) where GT directions are provided; per-class breakdown to reveal class-specific failures.

#### B. Annotation quality (VLM pre-labels vs reviewed labels)

For each sampled frame and class, match pre-label boxes to reviewed GT boxes using Hungarian matching on IoU.

- Match is a TP if same class and IoU ≥ 0.5. Unmatched pre-labels = FP; unmatched GT boxes = FN.
- Micro **precision, recall, F1@0.5** over all reviewed frames, plus per-class values.
- Optional **mAP@0.5:0.95** (mean average precision over thresholds) for a detection-style summary; report only if implemented clearly.
- **Per-frame count MAE** = mean(|#pred boxes − #GT boxes|), by class and overall.
- **Localization**: mean IoU of matched boxes.
- **Human effort**: `accepted` rate, box-edit rate (e.g., fraction of GT boxes that differ from the pre-label), and median review seconds per frame. These show whether pre-labeling actually saves time.
- Automation-bias check: spot-check 10–20% of frames with a second pass or review the diffs; acceptance is valid only under the review rubric.

#### C. Speed per frame

- Warm up the model and measure steady-state frames only (e.g., skip the first 30 frames or run a warm-up pass).
- Headline: **ms/frame for YOLOv8 + ByteTrack + counting**, excluding model load, downloads, and overlay encoding. Report mean, p50, p95, and FPS = 1000 / mean_ms.
- Separate **end-to-end throughput** (decode + inference + tracking + counting + overlay + encode, wall time / frames) so the overhead is not hidden.
- On GPU, call `torch.cuda.synchronize()` immediately before and after each timed block; otherwise GPU timings are wrong.
- Capture hardware/software context once: GPU name, CPU, RAM, OS, CUDA/cuDNN, PyTorch, Ultralytics, Transformers versions, input resolution, imgsz, conf, batch size.
- **VLM speed**: separately report seconds per sampled frame (median/mean), output tokens/s, quantization, peak VRAM if available. Label it as offline annotation latency, not video FPS.

#### D. Report outputs

- `reports/metrics.json` — all raw metrics + config + environment metadata.
- `reports/report.md` — tables: counting error per clip/class, aggregate error, annotation quality per class, human effort, speed per stage, hardware/config.
- `reports/figures/` — predicted vs GT counts bar chart, P/R/F1 or per-class error chart, latency distribution/histogram.
- `reports/timings.csv` — per-frame timings for plots and deeper analysis.
- README embeds a compact results snapshot and links to the full report; never publish numbers without hardware and dataset size.

---

## 6. Step-by-step delivery plan

Estimates assume one focused builder; data review and debugging can expand them.

| Phase | Work | Done when | Est. |
|---|---|---|---|
| **0. Lock scope & contracts** | Choose classes, clips plan, line mode, file formats, metric definitions. Write `schemas.py` and example JSON. | Schema tests pass; this blueprint reviewed. | 0.5–1 d |
| **1. Repo & environment** | Standalone git repo, `pyproject.toml` + `uv.lock`, `src/svc` skeleton, `.gitignore`, ruff/pytest, CI workflow, license. | `uv sync`, `ruff check`, `pytest` and `svc --help` work; CI green. | 0.5–1 d |
| **2. Counting core** | `video.py`, YOLOv8+ByteTrack adapter, geometry, state machine, pipeline, overlay, `svc count`. Write synthetic unit tests first. | All line-counter tests pass; overlay MP4 + events/counts produced on one clip; manual sanity check. | 2–3 d |
| **3. Dataset & GT** | Select 3–5 licensed clips; manifest with SHA256 and lines; sampler; verify counts per clip via "count first, then compare"; store GT. | Manifest complete; every clip has verified count GT and frozen frame samples. | 1–2 d |
| **4. VLM pre-labeling** | Qwen-VL wrapper, prompt, parser, provenance, latency logging, `svc prelabel`; unit-test parser edge cases. | Prelabels exist for all samples; invalid outputs handled gracefully; provenance recorded. | 2 d |
| **5. Validation UI** | Store/service, canvas editor component, accept/correct flow, review timing, count-GT tab, progress. | All sampled frames reviewed; reviewed JSON and count GT load cleanly into evaluation; raw prelabels untouched. | 2–3 d |
| **6. Evaluation & report** | Matching, annotation metrics, counting metrics, speed harness, `svc evaluate`, `svc benchmark`, `svc report`, charts. | `metrics.json`, `report.md`, figures generated from artifacts; numbers reproducible across two runs (within timing noise). | 2 d |
| **7. Hardening** | Pinned versions/revisions, seeds, error handling, smoke/demo command, README quickstart dry run, cleanup of untracked large files. | Fresh clone reproduces report in a clean environment; repo has no videos/weights/large junk tracked. | 1–2 d |
| **8. Publish & demo** | README, architecture diagram, results snapshot, 60–75 s demo video, screenshots/GIF, licenses, GitHub release tag. | Public repo with video, working quickstart, CI badge, results, limitations, and correct license. | 1–2 d |

**Total:** roughly 12–16 focused days (about 2–3 weeks part-time). Phases 3 and 4 can overlap with Phase 2.

### Command-line experience (target)

```bash
uv sync
svc fetch-assets                         # clips + models per manifest (optional downloader)
svc sample                               # extract frames to annotate
svc prelabel --config configs/default.yaml
streamlit run apps/streamlit_app.py      # review boxes + confirm count GT
svc count --video street_01              # overlay + events + counts
svc benchmark                            # speed measurements
svc evaluate                             # all metrics
svc report                               # report.md + figures + metrics.json
```

Useful options: `--video`, `--config`, `--mode unique|events`, `--overwrite`, `--device`, `--limit`, `--no-overlay`.

---

## 7. README and demo video

### README outline

1. Title, badges (CI, Python, license), one-line pitch.
2. Demo video or GIF near the top, with a link to the full MP4.
3. **What it does** — Count / Annotate / Validate / Measure in four bullets.
4. **Results at a glance** — counting error table, annotation quality table, speed table with hardware; link to full report.
5. **How it works** — architecture diagram and a short explanation of the line-crossing state machine and VLM review loop.
6. **Quickstart** — install, fetch/point to clips, run count, prelabel, Streamlit, evaluate/report; exact commands and expected outputs.
7. **Dataset & ground truth** — number of clips, durations, sources/licenses, sampled frames reviewed, count verification protocol.
8. **Metrics definitions** — short definitions of MAE/WAPE, P/R/F1@0.5, speed measurement conditions.
9. **Limitations** — static camera, small curated set, occlusion/ID switches, VLM box quality, hardware-specific speed.
10. **Project structure**, **roadmap**, **license & acknowledgements** (Ultralytics, ByteTrack, Qwen-VL, Streamlit).

### Demo video storyboard (60–75 s, 1080p or 720p, H.264, captions)

| Time | Shot |
|---|---|
| 0:00–0:05 | Title + problem: "Counting objects frame by frame counts the same car again and again." |
| 0:05–0:20 | Counting demo: raw clip → overlay with boxes/IDs and the counting line; counters tick once; cut to `events.jsonl` / `counts.json`. |
| 0:20–0:35 | Annotation: Qwen-VL pre-labels a frame → Streamlit screen → reviewer moves/adds a box → saves → reviewed JSON. |
| 0:35–0:52 | Results: counting error, annotation quality, speed per frame with hardware label; one sentence on what improved. |
| 0:52–1:05 | Architecture flash + quickstart command + repo URL + "human-validated, honestly measured." |

Keep the file compressed and browser-friendly; GitHub README can also embed an uploaded video asset URL. Record once, add captions/subtitles, and use a poster frame.

---

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Tracker ID switch after occlusion | Double count or missed count | Tune ByteTrack `track_buffer` for fps; bottom-center anchor; `min_track_age`; pick clips with short occlusions; optional appearance-embedding reconciliation; disclose limitation. |
| VLM boxes inaccurate / hallucinated / invalid JSON | Poor pre-labels, wasted review time | Strict JSON schema + parser validation + normalized coordinates; one repair retry; human review is mandatory; measure quality and show edit rates; no raw VLM label becomes GT. |
| VLM too slow or GPU memory heavy | Annotation becomes bottleneck | Only sample frames; default 3B model; 4-bit fallback; run offline, never inside Streamlit; report VLM latency separately. |
| Automation bias during review | GT inherits VLM misses | Whole-frame checklist; second-pass spot-check on 10–20%; blind count-first flow for count GT; record review time. |
| Streamlit reruns lose edits | Frustrating review UX | Key custom component by `sample_id`; keep edit state in component + explicit save; disable/ignore stale callbacks; atomic file writes. |
| Small, curated benchmark | Results don't generalize | State dataset size and selection criteria; report per-clip results, not just averages; add harder clips only after MVP baseline. |
| Camera motion | Fixed image-space line invalid | Restrict MVP to static-camera clips and say so; motion compensation is future work. |
| Dependency / CUDA drift | "Works on my machine" | Pin Python 3.11; commit `uv.lock`; record model revisions; capture environment in report; CI covers unit tests; test fresh clone. |
| Large files in git | Bloated/unpublishable repo | Ignore raw videos, frames, outputs, weights; manifest + checksums; keep demo compressed or use GitHub asset URL / Git LFS only if needed. |
| License mismatch (Ultralytics AGPL) | Repo cannot be published under MIT | Publish under AGPL-3.0 or obtain a commercial Ultralytics license; document clip/model licenses and citations. |

---

## 9. After the MVP (optional extensions)

- Re-identification / appearance matching to survive long occlusions.
- Multiple lines and polygon zones, editable from the manifest or UI.
- Detector comparison (YOLOv8n/s/m, imgsz, conf thresholds) and VLM comparison (3B vs 7B/newer Qwen3-VL; 4-bit vs bf16).
- YOLO-assisted pre-labeling baseline on frames (to quantify whether the VLM adds value over a detector).
- Active-learning queue: prioritize frames with many edits or low agreement.
- Export reviewed boxes to YOLO/COCO format; ONNX/TensorRT export; Docker image; live RTSP mode with a clearly separate performance target.

---

## 10. First three actions

1. **Freeze the MVP contract:** target classes (`person`, `car`), `unique` mode, one primary line per clip, JSON schemas above.
2. **Create the standalone repo skeleton** (`pyproject.toml`, `src/svc`, configs, CI, license choice) and implement `geometry.py` + `line_counter.py` with the synthetic tests.
3. **Run the counting core on one short clip** to get a baseline before spending time on VLM annotation; then start the dataset manifest and ground-truth counts.
