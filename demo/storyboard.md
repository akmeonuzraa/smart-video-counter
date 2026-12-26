# Demo video storyboard

`demo/demo.mp4` — 67 s, 1280×720, 30 fps, H.264 (yuv420p, CRF 22), silent, 3.16 MB.
Poster: `docs/assets/demo_poster.jpg`. All footage and charts come from the committed report and
the three Pexels benchmark clips; no synthetic UI screenshots are presented as real captures.

| Time | Shot | Voice / on-screen message |
|---|---|---|
| 0:00–0:05 | Title card | "Count once. Annotate with a VLM. Validate honestly. Measure." Stack and dataset summary. |
| 0:05–0:16 | `highway_bridge_traffic` counting overlay | YOLOv8n + ByteTrack boxes, track IDs, line and HUD; approaching traffic (top→bottom) = IN. Side panel: 6 IN / 4 OUT, GT 6 IN / 4 OUT, hysteresis 8 px, unique mode. |
| 0:16–0:23 | `crosswalk_red_car` overlay (two crossing windows) | Red SUV and black coupe crossing right→left; 2 IN / 0 OUT, matching AI-assisted GT. |
| 0:23–0:28 | Qwen2.5-VL pre-labels on highway frame 0 | Raw immutable proposals (red), CPU fp32, 260.6 s/frame, 11 boxes clustered on distant traffic; proposals are not GT. |
| 0:28–0:33 | Reviewed box GT on the same frame | Tight green boxes after AI-assisted Streamlit review (10 cars); all 3 sampled frames required corrections. |
| 0:33–0:38 | VLM failure mode | Crosswalk frame 0: repeated degenerate boxes, `parse_ok=false` after one bounded repair retry, 1,316.7 s, 0 boxes kept; nothing invented. Bounded run = 1 frame/clip of 30. |
| 0:38–0:43 | Counting error chart | WAPE 0.211, MAE 0.80, 4/5 exact `(clip, class)` pairs; one dense-crowd clip under-counts by 4. |
| 0:43–0:48 | Annotation quality chart | F1@0.5 0.000 on 3 bounded CPU frames; shows why human/assisted review is mandatory. |
| 0:48–0:53 | Latency histogram | 36.72 ms/frame pipeline (27.2 FPS), p95 40.5 ms, CPU-only; warm-up excluded. |
| 0:53–0:57 | Architecture diagram | Two offline pipelines sharing a manifest; Streamlit never runs inference; separate count GT and box GT. |
| 0:57–1:02 | Quickstart commands | `svc sample`, `svc prelabel`, `svc ui`, `svc count`, `svc preview`, `svc evaluate`. |
| 1:02–1:07 | Outro and provenance | AGPL-3.0-only; AI-assisted GT (`svc-ai-assisted`), not human-verified by Kenza; link to `reports/report.md`. |

The video is generated locally by a PIL + OpenCV + `imageio-ffmpeg` script; re-run the report
commands first so `reports/figures/*.png` reflect the current artifacts.
