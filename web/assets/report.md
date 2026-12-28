# Smart Video Counter — Evaluation Report

Generated at `2026-12-27T14:20:01.102424+00:00` from persisted artifacts.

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
| Counting exact match | 0.600 | fraction of (clip, class) pairs with zero total error |
| Annotation F1@0.5 | 0.650 | 3 evaluated frames |
| Pre-label acceptance | 0.667 | accepted / non-skipped reviewed frames |
| YOLO + ByteTrack + count | 558.68 ms/frame (1.8 FPS) | steady-state, overlay/model load excluded; hardware in Speed section |

## Counting error

| Clip | Line | Class | GT in | GT out | GT total | Pred in | Pred out | Pred total | Signed error | Abs error | Relative error | In/out exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `crosswalk_red_car` | main | person | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 0 | n/a | yes |
| `crosswalk_red_car` | main | car | 2 | 0 | 2 | 2 | 0 | 2 | +0 | 0 | 0.000 | yes |
| `highway_bridge_traffic` | main | car | 6 | 4 | 10 | 6 | 5 | 11 | +1 | 1 | 0.100 | no |
| `pedestrians_summer_street` | main | person | 7 | 0 | 7 | 4 | 0 | 4 | -3 | 3 | 0.429 | no |
| `pedestrians_summer_street` | main | car | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 0 | n/a | yes |


Definitions: signed error = pred_total - gt_total; relative error = |error| / gt_total (undefined for zero GT and shown as n/a); MAE = mean |error| over (clip, class) pairs; WAPE = sum |error| / sum gt_total. Direction match means both `in` and `out` counts match.

## Annotation quality

- Pre-label frames: 3 (1 flagged with parse problems).
- Reviewed frames: 3 total — 3 evaluated, 0 skipped, 0 missing a pre-label.
- Matching: class-aware Hungarian matching at IoU ≥ 0.50.

| Class | GT boxes | Pred boxes | TP | FP | FN | Precision | Recall | F1 | Mean IoU (matched) | Count MAE/frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| person | 10 | 1 | 1 | 0 | 9 | 1.000 | 0.100 | 0.182 | 1.000 | 3.00 |
| car | 17 | 12 | 12 | 0 | 5 | 1.000 | 0.706 | 0.828 | 1.000 | 1.67 |
| **micro overall** | 27 | 13 | 13 | 0 | 14 | 1.000 | 0.481 | 0.650 | 1.000 | 4.67 |


### Human effort

| Measure | Value |
| --- | --- |
| Accepted frames | 2 |
| Corrected frames | 1 |
| Skipped frames | 0 |
| Acceptance rate (non-skipped) | 0.667 |
| Correction rate (non-skipped) | 0.333 |
| Median review seconds / frame | 3.87 |
| Mean review seconds / frame | 7.29 |

## Speed

| Stage | Frames | Mean ms | p50 ms | p95 ms | FPS (1000/mean) |
| --- | --- | --- | --- | --- | --- |
| decode_ms | 1770 | 2.360 | 2.222 | 3.344 | 423.6 |
| track_ms | 1770 | 558.575 | 556.597 | 623.177 | 1.8 |
| count_ms | 1770 | 0.105 | 0.098 | 0.167 | 9550.3 |
| pipeline_ms | 1770 | 558.680 | 556.719 | 623.287 | 1.8 |
| overlay_ms | 1770 | 5.357 | 5.217 | 7.091 | 186.7 |
| total_ms | 1770 | 566.397 | 564.243 | 632.567 | 1.8 |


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
| Models | yolo11m.pt |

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
