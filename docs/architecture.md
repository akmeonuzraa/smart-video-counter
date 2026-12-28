# Architecture

Smart Video Counter is two offline pipelines that share a manifest and JSON artifacts.

```text
                       data/manifests/videos.yaml
                        (clips, lines, classes, in_side)
                                   │
            ┌──────────────────────┴──────────────────────┐
            │                                             │
   COUNT PIPELINE                               ANNOTATE PIPELINE
   svc count <video>                            svc sample
      │                                             │  every 2 s -> data/frames/<id>/*.jpg + samples.json
      ▼                                             ▼
   YOLO11m + ByteTrack                        Qwen2.5-VL-3B-Instruct (local, offline)
      │  detections + persistent IDs                │  one strict-JSON call per frame (+1 repair retry)
      ▼                                             ▼
   LineCounter state machine                  parser.py: clamp/normalize/drop invalid
      │  signed distance, hysteresis,              │
      │  segment bounds, unique/events             ▼
      ▼                                       data/prelabels/<id>/<frame>.json  (immutable raw proposals)
   overlay.mp4, events.jsonl,                        │
   counts.json, timings.csv                          ▼
      │                                       Streamlit validation app (svc ui)
      │                                         Tab 1: accept/correct/skip boxes
      │                                         Tab 2: count first, reveal prediction later
      │                                             │
      │                                             ▼
      │                                       data/reviewed/<id>/<frame>.json   (box GT)
      │                                       data/ground_truth/counts/<id>.json (count GT, separate)
      └──────────────────────┬──────────────────────┘
                             ▼
                    svc evaluate / svc report
       metrics.json, report.md, reports/figures/*.png, reports/timings.csv
```

## Counting pipeline

- `src/svc/detection/yolo_bytetrack.py` wraps Ultralytics `YOLO` and `model.track(..., tracker="configs/bytetrack.yaml", persist=True)`
  for the configured classes and records provenance (weights, SHA-256 of the clip, timing per stage).
- `src/svc/counting/geometry.py` defines the signed-distance convention: for a line `A→B`,
  `d = ((bx-ax)(py-ay) - (by-ay)(px-ax)) / |B-A|`. Positive is the left normal of `A→B` in image
  coordinates (y down): screen-left for a top→bottom line, screen-bottom for a left→right line.
- `src/svc/counting/line_counter.py` is pure Python, ML-free and heavily unit-tested. A track's
  anchor (bottom-center by default) must move beyond `hysteresis_px` for `min_confirm_frames`
  consecutive frames to flip sides. The crossing point is interpolated linearly between anchors and
  must project inside the drawn segment. In `unique` mode `(track_id, line_id)` emits at most one
  event; the first confirmed crossing sets direction (`IN` if the track enters the configured
  `in_side`, else `OUT`). `events` mode counts repeated crossings.
- `src/svc/counting/pipeline.py` drives decode → detect/track → count → optional overlay, keeps a
  per-frame timing ledger (`decode_ms`, `track_ms`, `count_ms`, `pipeline_ms`, `overlay_ms`,
  `total_ms`), excludes warm-up frames from headline speed stats, and writes artifacts atomically.
- `src/svc/viz/overlay.py` draws boxes, track IDs, anchors, the line with IN/OUT labels, live
  counters, and flashes on crossing events. HUD is omitted when no counts exist.

## Annotation pipeline

- `src/svc/annotate/sampler.py` samples deterministic frames every `annotate.sample_every_s`
  seconds and writes JPEGs plus a `samples.json` index.
- `src/svc/annotate/vlm_labeler.py` loads `Qwen/Qwen2.5-VL-3B-Instruct` lazily via
  Transformers + `qwen-vl-utils`; greedy decoding with a fixed seed; records model, revision,
  prompt version, quantization, device, coordinate mode, latency, and the raw response. CUDA uses
  bf16/fp16 (4-bit if `bitsandbytes` is installed); CPU uses fp32.
- `src/svc/annotate/prompts.py` requests strict JSON
  `{"objects":[{"label":"...","bbox_2d":[x1,y1,x2,y2]}]}` on a 0–1000 scale.
- `src/svc/annotate/parser.py` tolerates code fences/prose, normalizes from `0–1000`, pixel, or
  `0–1` coordinates, clamps to the frame, drops unknown/inverted/zero-area boxes, flags
  `parse_ok=false` if anything was dropped, and allows one bounded repair retry when JSON cannot be
  parsed. Raw pre-labels are never edited.

## Validation app

- `src/svc/validation/store.py` owns paths and atomic JSON I/O:
  `prelabels/<id>/<frame>.json` (read-only in the UI), `reviewed/<id>/<frame>.json`,
  `ground_truth/counts/<id>.json`, `gt_preview/<id>_line.mp4`.
- `src/svc/validation/service.py` implements the business rules: accept only when a VLM pre-label
  exists and boxes equal it, save corrections otherwise (also for samples without a pre-label),
  skip frames (excluded from GT), timers, progress over all sampled frames, count-GT validation
  against the manifest's classes/lines, and on-demand prediction-free preview rendering.
- `src/svc/validation/box_editor/index.html` is a zero-dependency canvas component (drag, resize,
  draw, relabel, delete). A `nonce` (sample + reset counter) prevents stale callbacks from a
  previous sample overwriting the current one; Python rejects payloads with mismatched nonces.
- `src/svc/validation/streamlit_app.py` has three tabs:
  - **Frame labels**: opens every sample in `samples.json` and automatically runs
    `src/svc/detection/frame.py:detect_frame()` (configured YOLO11m, clip classes) to pre-fill the
    editor with `person`/`car` boxes, cached per frame and re-runnable via *Reload*. No manual box
    selection is needed to preview automatic detections. Immutable VLM provenance and raw response
    are displayed separately; *Show reference boxes* switches the editor back to the pre-label or
    saved review. Accept/correct/skip, review-time capture and next-unreviewed navigation remain
    explicit so GT is never written automatically.
  - **Count ground truth**: line-only preview (no boxes/counters), per-class IN/OUT inputs,
    notes, and a *reveal prediction* button. Saving always writes the numbers the reviewer entered;
    the model's prediction is only displayed for comparison.
  - **Detected video**: runs `count_video()` across the whole clip and shows `detected.json` totals
    plus the `overlay.mp4` with boxes, track IDs, line and live/total counts.

## Evaluation

- `src/svc/evaluation/counting_metrics.py`: joins count GT with `counts.json` on the primary line,
  computes signed/absolute/relative error per `(clip, class)`, MAE, WAPE, exact-match and ±1 rates,
  and direction accuracy.
- `src/svc/evaluation/matching.py`: class-aware Hungarian matching on IoU via SciPy
  `linear_sum_assignment`.
- `src/svc/evaluation/annotation_metrics.py`: micro/per-class P/R/F1@0.5, mean matched IoU,
  per-frame count MAE, acceptance/correction/skip counts, review-time statistics.
- `src/svc/evaluation/speed.py`: quantiles, FPS, environment capture.
- `src/svc/evaluation/report.py`: `metrics.json`, `report.md`, figures (`counting_error.png`,
  `annotation_quality.png`, `latency_histogram.png`) and combined `reports/timings.csv`.

## Provenance and honesty

- Count GT and box GT are separate on purpose: TAB 2's protocol is count first, reveal prediction
  later, so the counting metrics are not anchored on the model's output.
- In this repository both verified sets are **AI-assisted** (reviewer `svc-ai-assisted`) rather
  than human-verified by a named person; each artifact's `verified_by` and `notes` say so, and the
  README discloses it. Raw pre-labels remain untouched under `data/prelabels/`.
- Box-GT rubric: every clearly visible `person`/`car` at least ~20 px tall in the 720p frame,
  tight box, no duplicates; tiny distant blobs under 20 px are excluded. This rubric keeps the
  task reviewable and is stated in the Streamlit UI.
- This environment had no CUDA-enabled PyTorch wheel (the PyTorch CUDA index was unreachable), so
  the recorded VLM run is CPU-only fp32; see `reports/report.md` for the measured latency.
