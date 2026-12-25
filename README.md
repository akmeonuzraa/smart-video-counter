# Smart Video Counter

**Count once. Annotate with a VLM. Validate by hand. Measure honestly.**

Smart Video Counter is an offline computer-vision project that counts objects crossing a line in a
video without counting the same tracked object again and again. A small open vision-language model
(Qwen-VL) pre-labels frames for human validation in Streamlit, and the project reports counting
error, annotation quality, and speed per frame.

> **Status:** work in progress. The counting engine (Phases 0–2 of the
> [project blueprint](docs/PROJECT_PLAN.md)) is implemented. VLM pre-labeling, the Streamlit review
> app, evaluation reports, and the demo video are next.

---

## What is implemented today

- Shared Pydantic data contracts and YAML config/manifest loaders.
- Pure, ML-free line-crossing state machine (`LineCounter`) with:
  - hysteresis band + multi-frame confirmation against jitter,
  - segment-bounds check and interpolated crossing points,
  - `unique` mode (at most one count per `track_id` + line) and `events` mode,
  - bottom-center or center anchors, per-class overrides, track-age filtering, multiple lines.
- Unit tests covering jitter, partial approaches, fast crossings, reverse crossings, outside-segment
  crossings, repeated crossings, occlusion gaps, and ignored detections.
- YOLOv8 + ByteTrack adapter, video I/O with H.264 overlay encoding, annotated overlay renderer, and
  a `svc count` CLI.
- Per-frame timing breakdown (`timings.csv`) with warm-up exclusion, p50/p95/FPS, and hardware
  provenance embedded in `counts.json`.

Not yet implemented: VLM pre-labeling (`svc prelabel`), Streamlit review app, evaluation metrics and
report, dataset clips and ground truth, demo video.

---

## Quickstart (counting only)

Requirements: Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra count

# Either run from a manifest...
cp data/manifests/videos.example.yaml data/manifests/videos.yaml
# ...edit the path and line for your clip, then:
uv run svc count street_01

# ...or point directly at a clip and give the line endpoints (normalized coordinates):
uv run svc count path/to/clip.mp4 --classes person,car --line "0.50,0.00,0.50,1.00"
```

Each run writes to `data/outputs/<video_id>/`:

| File | Contents |
|---|---|
| `overlay.mp4` | Boxes, track IDs, counting line, live counters, crossing highlights. |
| `events.jsonl` | One JSON event per confirmed crossing. |
| `counts.json` | Per-line/class `in` / `out` / `total`, run provenance, and speed statistics. |
| `timings.csv` | Per-frame timing breakdown. |

Useful options: `--mode unique|events`, `--classes`, `--no-overlay`, `--config`, `--manifest`,
`--anchor`, `--in-side`, `--device`, `--warmup`, `--output-dir`, `--verbose`.

Run the tests and linter:

```bash
uv run pytest tests/unit
uv run pytest tests/integration   # synthetic clip + fake tracker, needs the count extra
uv run ruff check .
```

The unit tests for the counting engine need neither a GPU nor model weights. If your machine blocks
the console-script shims (Windows application-control error 4551), invoke them as modules instead:
`.venv/Scripts/python.exe -m pytest tests/unit` and `.venv/Scripts/python.exe -m ruff check .`.

---

## How counting works

```
video frames -> YOLOv8 detections -> ByteTrack IDs -> LineCounter -> events/counts + overlay
```

1. **Detect and track:** YOLOv8 detects target classes; ByteTrack assigns persistent track IDs. The
   tracker is reset for every video and tuned via `configs/bytetrack.yaml`.
2. **Anchor:** each box is reduced to its bottom-center (or center) point.
3. **Hysteresis:** a track's stable side of a line changes only after the anchor moves beyond a
   dead band (`hysteresis_px`) for `min_confirm_frames` consecutive frames.
4. **Segment bounds:** the actual crossing of the infinite line is interpolated between consecutive
   anchors; it counts only if that point projects onto the drawn segment (`0 <= t <= 1`).
5. **Count once:** in `unique` mode a `(track_id, line_id)` pair emits at most one event; its first
   confirmed crossing sets the direction. `events` mode counts every confirmed crossing for
   entry/exit monitoring.

All persisted geometry is normalized to `[0, 1]`; see [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)
for the JSON contracts.

### Known limitation

ByteTrack cannot preserve an ID through a very long occlusion. If a track expires and the same
object is re-acquired with a new ID, it can be counted again. Mitigations are tuning `track_buffer`,
choosing clips with short occlusions, and (later) appearance-based track reconciliation.

---

## Project structure

```text
SmartVideoCounter/
├─ configs/                    # default.yaml, bytetrack.yaml
├─ data/
│  ├─ manifests/               # clips, lines, classes, licenses
│  ├─ raw/, frames/, outputs/  # ignored: clips, sampled frames, run outputs
│  ├─ prelabels/, reviewed/, ground_truth/   # annotation artifacts (later phases)
├─ docs/PROJECT_PLAN.md        # full architecture, steps, metrics, roadmap
├─ src/svc/
│  ├─ schemas.py, config.py
│  ├─ counting/geometry.py, line_counter.py, pipeline.py
│  ├─ detection/yolo_bytetrack.py
│  ├─ video.py, viz/overlay.py
│  └─ cli.py
└─ tests/unit/
```

---

## Roadmap

- [x] Phase 0–1: contracts, config, manifest, repo skeleton, CI
- [x] Phase 2: YOLOv8 + ByteTrack counting core, overlay, CLI, tests
- [ ] Phase 3: dataset clips, manifest, verified count ground truth
- [ ] Phase 4: Qwen-VL pre-labeling
- [ ] Phase 5: Streamlit validation app
- [ ] Phase 6: counting error, annotation quality, speed report
- [ ] Phase 7–8: hardening, README results, demo video, release

Architecture, phase plan, metric definitions, repository layout, and publishing checklist live in
[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

---

## License

AGPL-3.0-only. This project uses Ultralytics YOLOv8, whose open-source licensing is AGPL-3.0; see
[`LICENSE`](LICENSE). Model weights and benchmark clips keep their own licenses and are not committed
to this repository.
