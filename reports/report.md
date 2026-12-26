# Smart Video Counter — Evaluation Report

Generated at `2026-12-26T21:26:15.375820+00:00` from persisted artifacts.

## Dataset

| Clip | Classes | Primary line | Video | License | Source |
| --- | --- | --- | --- | --- | --- |
| `pedestrians_summer_street` | person, car | main | 30.0 fps, 1280x720 | Pexels (mirror: aparsoft/yolo-streamlit-detection-tracking@sample-videos) | https://www.pexels.com/video/pedestrians-cross-busy-city-street-on-summer-day-38045690/ |
| `highway_bridge_traffic` | car | main | 30.0 fps, 1280x720 | Pexels (mirror: aparsoft/yolo-streamlit-detection-tracking@sample-videos) | https://www.pexels.com/video/dynamic-city-traffic-on-elevated-highway-bridge-37494789/ |
| `crosswalk_red_car` | person, car | main | 30.0 fps, 1280x720 | Pexels (mirror: aparsoft/yolo-streamlit-detection-tracking@sample-videos) | https://www.pexels.com/video/people-waiting-to-cross-the-street-on-the-pedestrian-lane-2836277/ |

- Clips in manifest: 3; pre-label frames: 3; reviewed frames: 3.
- Verified count ground truth: `crosswalk_red_car`, `highway_bridge_traffic`, `pedestrians_summer_street`.

## Results at a glance

| Metric | Value | Notes |
| --- | --- | --- |
| Counting WAPE | 0.211 | 5 (clip, class) pairs; lower is better |
| Counting MAE | 0.80 | mean absolute count error per (clip, class) |
| Counting exact match | 0.800 | fraction of (clip, class) pairs with zero total error |
| Annotation F1@0.5 | 0.000 | 3 evaluated frames |
| Pre-label acceptance | 0.000 | accepted / non-skipped reviewed frames |
| YOLOv8 + ByteTrack + count | 36.72 ms/frame (27.2 FPS) | steady-state, overlay/model load excluded; hardware in Speed section |

## Counting error

| Clip | Line | Class | GT in | GT out | GT total | Pred in | Pred out | Pred total | Signed error | Abs error | Relative error | In/out exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `crosswalk_red_car` | main | person | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 0 | n/a | yes |
| `crosswalk_red_car` | main | car | 2 | 0 | 2 | 2 | 0 | 2 | +0 | 0 | 0.000 | yes |
| `highway_bridge_traffic` | main | car | 6 | 4 | 10 | 6 | 4 | 10 | +0 | 0 | 0.000 | yes |
| `pedestrians_summer_street` | main | person | 7 | 0 | 7 | 3 | 0 | 3 | -4 | 4 | 0.571 | no |
| `pedestrians_summer_street` | main | car | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 0 | n/a | yes |


Definitions: signed error = pred_total - gt_total; relative error = |error| / gt_total (undefined for zero GT and shown as n/a); MAE = mean |error| over (clip, class) pairs; WAPE = sum |error| / sum gt_total. Direction match means both `in` and `out` counts match.

## Annotation quality

- Pre-label frames: 3 (1 flagged with parse problems).
- Reviewed frames: 3 total — 3 evaluated, 0 skipped, 0 missing a pre-label.
- Matching: class-aware Hungarian matching at IoU ≥ 0.50.

| Class | GT boxes | Pred boxes | TP | FP | FN | Precision | Recall | F1 | Mean IoU (matched) | Count MAE/frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| person | 15 | 1 | 0 | 1 | 15 | 0.000 | 0.000 | 0.000 | n/a | 4.67 |
| car | 18 | 12 | 0 | 12 | 18 | 0.000 | 0.000 | 0.000 | n/a | 2.67 |
| **micro overall** | 33 | 13 | 0 | 13 | 33 | 0.000 | 0.000 | 0.000 | n/a | 7.33 |


### Human effort

| Measure | Value |
| --- | --- |
| Accepted frames | 0 |
| Corrected frames | 3 |
| Skipped frames | 0 |
| Acceptance rate (non-skipped) | 0.000 |
| Correction rate (non-skipped) | 1.000 |
| Median review seconds / frame | 0.00 |
| Mean review seconds / frame | 0.00 |

## Speed

| Stage | Frames | Mean ms | p50 ms | p95 ms | FPS (1000/mean) |
| --- | --- | --- | --- | --- | --- |
| decode_ms | 1770 | 2.418 | 2.316 | 3.539 | 413.6 |
| track_ms | 1770 | 36.636 | 34.994 | 40.433 | 27.3 |
| count_ms | 1770 | 0.083 | 0.079 | 0.123 | 12042.5 |
| pipeline_ms | 1770 | 36.719 | 35.057 | 40.525 | 27.2 |
| overlay_ms | 1770 | 4.958 | 4.885 | 6.449 | 201.7 |
| total_ms | 1770 | 44.095 | 42.469 | 48.754 | 22.7 |


Headline stage is `pipeline_ms` = inference + ByteTrack + line counting, excluding model load/download and overlay encoding. `total_ms` adds video decode and overlay rendering/encoding. Warm-up frames reported in each clip's `counts.json` are excluded.

### Environment

| Item | Value |
| --- | --- |
| Platform | Windows-11-10.0.26300-SP0 |
| Python | 3.12.10 |
| CPU count | 16 |
| GPU | none detected |
| CUDA | n/a |
| Torch device (counting) | cpu |
| Packages | torch 2.16.0, ultralytics 8.4.258, opencv-python 5.1.0.95, numpy 2.5.5, transformers 5.27.1, streamlit 1.69.0 |
| Models | yolov8n.pt |

### VLM pre-labeling latency (offline, not video FPS)

| Clip | Model | Quantization | Device | Frames | Parse failures | Mean s/frame | Median s/frame | p95 s/frame | Peak VRAM MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pedestrians_summer_street` | Qwen/Qwen2.5-VL-3B-Instruct | none | cpu | 1 | 0 | 118.62 | 118.62 | 118.62 | n/a |
| `highway_bridge_traffic` | Qwen/Qwen2.5-VL-3B-Instruct | none | cpu | 1 | 0 | 260.62 | 260.62 | 260.62 | n/a |
| `crosswalk_red_car` | Qwen/Qwen2.5-VL-3B-Instruct | none | cpu | 1 | 1 | 1316.71 | 1316.71 | 1316.71 | n/a |


## Notes and limitations

- The benchmark is small and curated; per-clip results are shown instead of only averages.
- Speeds are hardware- and software-specific; report them together with the environment table.
- VLM boxes are proposals, not ground truth; annotation quality depends on complete whole-frame review against the rubric.
- In this repository count GT and reviewed box GT are **AI-assisted** (`svc-ai-assisted`), not verified by a named human reviewer. Recorded `review_seconds` reflect the assisted review pass, not human annotation time.
- VLM pre-labeling was CPU-only (no CUDA PyTorch wheel available in this environment) and bounded to one sampled frame per clip; see the VLM latency table above.
- Counting evaluation uses the primary line per clip and `unique` mode unless stated otherwise. Long occlusions can cause ByteTrack ID switches and double counts.

## Figures

![counting_error.png](figures/counting_error.png)

![annotation_quality.png](figures/annotation_quality.png)

![latency_histogram.png](figures/latency_histogram.png)
