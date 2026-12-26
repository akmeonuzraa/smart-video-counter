"""Build and write the evaluation report: metrics.json, report.md, figures, timings."""

from __future__ import annotations

import contextlib
import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from svc.config import AppConfig, load_manifest
from svc.evaluation.annotation_metrics import compute_annotation_metrics
from svc.evaluation.counting_metrics import compute_counting_metrics
from svc.evaluation.speed import SPEED_STAGES, summarize_latencies
from svc.schemas import VideoManifest
from svc.validation import store

COMBINED_TIMING_COLUMNS: tuple[str, ...] = (
    "video_id",
    "frame_index",
    "decode_ms",
    "track_ms",
    "count_ms",
    "pipeline_ms",
    "overlay_ms",
    "total_ms",
    "events",
)


@dataclass
class ReportResult:
    metrics: dict[str, Any]
    metrics_path: Path
    report_path: Path
    timings_path: Path | None
    figure_paths: dict[str, Path]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8", newline="\n")
    temp_path.replace(path)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_No data available._\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Metrics assembly
# ---------------------------------------------------------------------------


def _manifest_classes(manifest: VideoManifest | None) -> list[str] | None:
    if manifest is None:
        return None
    classes: list[str] = []
    for entry in manifest.videos:
        for label in entry.classes:
            if label not in classes:
                classes.append(label)
    return classes


def _collect_speed(
    data_dir: Path,
    *,
    video_ids: Sequence[str] | None = None,
    warmup_frames: int = 10,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Collect per-clip speed provenance and pooled measured latencies."""
    outputs_root = data_dir / "outputs"
    if video_ids is not None:
        candidates = [outputs_root / video_id for video_id in video_ids]
    elif outputs_root.is_dir():
        candidates = sorted(child for child in outputs_root.iterdir() if child.is_dir())
    else:
        candidates = []

    per_clip: dict[str, Any] = {}
    pooled: dict[str, list[float]] = {stage: [] for stage in SPEED_STAGES}
    environment: dict[str, Any] | None = None
    latency_samples: list[float] = []

    for clip_dir in candidates:
        if not clip_dir.is_dir() or not (clip_dir / "counts.json").is_file():
            continue
        video_id = clip_dir.name
        counts_path = clip_dir / "counts.json"
        try:
            payload = json.loads(counts_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run = payload.get("run") or {}
        speed = run.get("speed") or {}
        if environment is None and run.get("environment"):
            environment = run["environment"]
        per_clip[video_id] = {
            "frames_processed": run.get("frames_processed"),
            "model": run.get("model"),
            "imgsz": run.get("imgsz"),
            "conf": run.get("conf"),
            "iou": run.get("iou"),
            "speed": speed,
            "environment": run.get("environment"),
        }
        timings_path = clip_dir / "timings.csv"
        if not timings_path.is_file():
            continue
        excluded = speed.get("warmup_frames_excluded")
        if excluded is None:
            excluded = warmup_frames if speed else 0
        excluded = max(0, int(excluded))
        with timings_path.open(encoding="utf-8", newline="") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                if row_index < excluded:
                    continue
                for stage in SPEED_STAGES:
                    try:
                        value = float(row.get(stage, ""))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        pooled[stage].append(value)
                with contextlib.suppress(KeyError, TypeError, ValueError):
                    latency_samples.append(float(row["pipeline_ms"]))

    aggregate: dict[str, Any] | None = None
    if any(pooled.values()):
        stages = {stage: summarize_latencies(values) for stage, values in pooled.items() if values}
        measured_frames = max((stats["frames"] for stats in stages.values()), default=0)
        aggregate = {
            "frames_measured": measured_frames,
            "clips": list(per_clip),
            "stages": stages,
        }
    return (
        {
            "per_clip": per_clip,
            "aggregate": aggregate,
            "environment": environment,
            "models": sorted(
                {str(clip["model"]) for clip in per_clip.values() if clip.get("model") is not None}
            ),
        },
        {"pipeline_ms": latency_samples},
    )


def _collect_vlm(data_dir: Path, *, video_ids: Sequence[str] | None = None) -> dict[str, Any]:
    if video_ids is not None:
        ids = list(video_ids)
    else:
        ids = store.discovered_prelabel_video_ids(data_dir)
    runs: list[dict[str, Any]] = []
    for video_id in ids:
        run = store.load_prelabel_run(data_dir, video_id)
        if not isinstance(run, dict):
            continue
        timings = run.get("timings_s") or {}
        runs.append(
            {
                "video_id": video_id,
                "model": run.get("model"),
                "revision": run.get("revision"),
                "prompt_version": run.get("prompt_version"),
                "quantization": run.get("quantization"),
                "device": run.get("device"),
                "coordinate_mode": run.get("coordinate_mode"),
                "frames_total": run.get("frames_total"),
                "frames_written": run.get("frames_written"),
                "parse_failures": run.get("parse_failures"),
                "mean_latency_s": timings.get("mean"),
                "median_latency_s": timings.get("median"),
                "p95_latency_s": timings.get("p95"),
                "wall_s": timings.get("wall"),
                "peak_vram_mb": run.get("peak_vram_mb"),
            }
        )
    processed = sum(int(run.get("frames_written") or 0) for run in runs)
    means = [float(run["mean_latency_s"]) for run in runs if run.get("mean_latency_s") is not None]
    medians = [
        float(run["median_latency_s"]) for run in runs if run.get("median_latency_s") is not None
    ]
    return {
        "runs": runs,
        "frames_processed": processed,
        "mean_of_run_means_s": sum(means) / len(means) if means else None,
        "mean_of_run_medians_s": sum(medians) / len(medians) if medians else None,
    }


def build_metrics(
    config: AppConfig,
    *,
    manifest: VideoManifest | None = None,
) -> dict[str, Any]:
    """Compute counting, annotation, and speed metrics from persisted artifacts."""
    data_dir = Path(config.project.data_dir)
    if manifest is None and Path("data/manifests/videos.yaml").is_file():
        try:
            manifest = load_manifest()
        except Exception:
            manifest = None
    video_ids = [entry.id for entry in manifest.videos] if manifest is not None else None

    counting = compute_counting_metrics(data_dir, manifest=manifest, video_ids=video_ids)
    annotation = compute_annotation_metrics(
        data_dir,
        video_ids=video_ids,
        classes=_manifest_classes(manifest),
    )
    speed, latency = _collect_speed(
        data_dir,
        video_ids=video_ids,
        warmup_frames=config.benchmark.warmup_frames,
    )
    vlm = _collect_vlm(data_dir, video_ids=video_ids)

    dataset: list[dict[str, Any]] = []
    if manifest is not None:
        for entry in manifest.videos:
            dataset.append(
                {
                    "id": entry.id,
                    "path": entry.path,
                    "source_url": entry.source_url,
                    "license": entry.license,
                    "sha256": entry.sha256,
                    "fps": entry.fps,
                    "width": entry.width,
                    "height": entry.height,
                    "classes": entry.classes,
                    "primary_line": entry.primary_line,
                    "lines": [line.model_dump(mode="json") for line in entry.lines],
                }
            )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "videos": dataset,
            "clips": len(dataset),
            "classes": _manifest_classes(manifest) or [],
            "count_gt_present": sorted(set(store.list_count_ground_truth_ids(data_dir))),
            "reviewed_frames": annotation["frames"]["reviewed_total"],
            "prelabel_frames": annotation["frames"]["prelabels_total"],
        },
        "config": config.model_dump(mode="json"),
        "counting": counting,
        "annotation": annotation,
        "speed": speed,
        "vlm": vlm,
        # Kept in memory for the latency figure; not written to metrics.json.
        "_latency_samples": latency,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "Report figures require the 'eval' extra. Run: uv sync --extra eval"
        ) from exc
    return plt


def _save_figure(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


def _plot_counting(metrics: dict[str, Any], path: Path) -> Path | None:
    pairs = metrics["counting"]["pairs"]
    if not pairs:
        return None
    plt = _plt()
    import numpy as np

    labels = [f"{row['video_id']}\n{row['label']}" for row in pairs]
    x = np.arange(len(pairs))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6.0, 1.5 * len(pairs)), 4.2))
    pred = [row["pred_total"] for row in pairs]
    gt = [row["gt_total"] for row in pairs]
    bars_pred = ax.bar(x - width / 2, pred, width, label="Prediction", color="#3b82f6")
    bars_gt = ax.bar(x + width / 2, gt, width, label="Ground truth", color="#10b981")
    ax.bar_label(bars_pred, padding=2, fontsize=8)
    ax.bar_label(bars_gt, padding=2, fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Objects counted")
    ax.set_title("Predicted vs verified counts (primary line)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.15)
    result = _save_figure(fig, path)
    plt.close(fig)
    return result


def _plot_annotation(metrics: dict[str, Any], path: Path) -> Path | None:
    annotation = metrics["annotation"]
    if annotation["frames"]["evaluated"] == 0:
        return None
    per_class = annotation["per_class"]
    labels = list(per_class)
    if not labels:
        return None
    plt = _plt()
    import numpy as np

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(5.5, 1.8 * len(labels)), 4.0))
    for offset, (name, color) in enumerate(
        (("precision", "#2563eb"), ("recall", "#16a34a"), ("f1", "#f59e0b"))
    ):
        values = [per_class[label][name] for label in labels]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=name.title(), color=color)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(f"VLM annotation quality @ IoU {annotation['iou_threshold']:.2f}")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    result = _save_figure(fig, path)
    plt.close(fig)
    return result


def _plot_latency(samples: list[float], path: Path) -> Path | None:
    values = [value for value in samples if math.isfinite(value) and value >= 0.0]
    if not values:
        return None
    plt = _plt()

    ordered = sorted(values)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    mean = sum(ordered) / len(ordered)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(values, bins=min(40, max(8, len(values) // 30)), color="#6366f1", alpha=0.85)
    ax.axvline(mean, color="#dc2626", linestyle="--", linewidth=1.4, label=f"mean {mean:.1f} ms")
    ax.axvline(p95, color="#f59e0b", linestyle=":", linewidth=1.6, label=f"p95 {p95:.1f} ms")
    ax.set_xlabel("Pipeline latency per frame (ms, YOLOv8 + ByteTrack + count)")
    ax.set_ylabel("Frames")
    ax.set_title("Per-frame latency distribution (warm-up excluded)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    result = _save_figure(fig, path)
    plt.close(fig)
    return result


def _write_combined_timings(
    data_dir: Path, destination: Path, video_ids: Sequence[str] | None
) -> Path | None:
    outputs_root = data_dir / "outputs"
    if video_ids is not None:
        clips = [outputs_root / video_id for video_id in video_ids]
    elif outputs_root.is_dir():
        clips = sorted(child for child in outputs_root.iterdir() if child.is_dir())
    else:
        clips = []
    rows: list[list[Any]] = []
    for clip_dir in clips:
        timing_path = clip_dir / "timings.csv"
        if not timing_path.is_file():
            continue
        with timing_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    [
                        clip_dir.name,
                        *[row.get(column, "") for column in COMBINED_TIMING_COLUMNS[1:]],
                    ]
                )
    if not rows:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COMBINED_TIMING_COLUMNS)
        writer.writerows(rows)
    temp_path.replace(destination)
    return destination


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def render_report_markdown(metrics: dict[str, Any], figure_names: Sequence[str] = ()) -> str:
    lines: list[str] = []
    lines.append("# Smart Video Counter — Evaluation Report")
    lines.append("")
    lines.append(f"Generated at `{metrics['generated_at']}` from persisted artifacts.")
    lines.append("")

    # Dataset
    dataset = metrics["dataset"]
    lines.append("## Dataset")
    lines.append("")
    videos = dataset["videos"]
    if videos:
        rows = []
        for video in videos:
            resolution = (
                f"{video['width']}x{video['height']}"
                if video.get("width") and video.get("height")
                else "n/a"
            )
            rows.append(
                [
                    f"`{video['id']}`",
                    ", ".join(video["classes"]),
                    video.get("primary_line") or "n/a",
                    f"{_fmt(video.get('fps'), 1)} fps, {resolution}",
                    video.get("license") or "n/a",
                    video.get("source_url") or "n/a",
                ]
            )
        lines.append(
            _markdown_table(["Clip", "Classes", "Primary line", "Video", "License", "Source"], rows)
        )
    else:
        lines.append("_No manifest loaded._")
        lines.append("")
    lines.append(
        f"- Clips in manifest: {dataset['clips']}; pre-label frames: "
        f"{dataset['prelabel_frames']}; reviewed frames: {dataset['reviewed_frames']}."
    )
    lines.append(
        "- Verified count ground truth: "
        + (", ".join(f"`{vid}`" for vid in dataset["count_gt_present"]) or "none yet")
        + "."
    )
    lines.append("")

    # Headline
    counting_overall = metrics["counting"]["overall"]
    annotation_overall = metrics["annotation"]["overall"]
    speed_aggregate = metrics["speed"]["aggregate"]
    lines.append("## Results at a glance")
    lines.append("")
    headline_rows = [
        [
            "Counting WAPE",
            _fmt(counting_overall.get("wape"), 3),
            f"{counting_overall['pairs']} (clip, class) pairs; lower is better",
        ],
        [
            "Counting MAE",
            _fmt(counting_overall.get("mae"), 2),
            "mean absolute count error per (clip, class)",
        ],
        [
            "Counting exact match",
            _fmt(counting_overall.get("exact_match_rate"), 3),
            "fraction of (clip, class) pairs with zero total error",
        ],
        [
            "Annotation F1@0.5",
            _fmt(annotation_overall.get("f1"), 3),
            f"{metrics['annotation']['frames']['evaluated']} evaluated frames",
        ],
        [
            "Pre-label acceptance",
            _fmt(metrics["annotation"]["human_effort"].get("acceptance_rate"), 3),
            "accepted / non-skipped reviewed frames",
        ],
        [
            "YOLOv8 + ByteTrack + count",
            (
                f"{_fmt(speed_aggregate['stages']['pipeline_ms']['mean_ms'], 2)} ms/frame "
                f"({_fmt(speed_aggregate['stages']['pipeline_ms']['fps'], 1)} FPS)"
                if speed_aggregate and "pipeline_ms" in speed_aggregate["stages"]
                else "n/a"
            ),
            "steady-state, overlay/model load excluded; hardware in Speed section",
        ],
    ]
    lines.append(_markdown_table(["Metric", "Value", "Notes"], headline_rows))

    # Counting error
    lines.append("## Counting error")
    lines.append("")
    pairs = metrics["counting"]["pairs"]
    if pairs:
        rows = [
            [
                f"`{row['video_id']}`",
                row["line_id"],
                row["label"],
                row["gt_in"],
                row["gt_out"],
                row["gt_total"],
                row["pred_in"],
                row["pred_out"],
                row["pred_total"],
                f"{row['signed_error']:+d}",
                row["abs_error"],
                _fmt(row["relative_error"], 3),
                _fmt(row["direction_exact_match"]),
            ]
            for row in pairs
        ]
        lines.append(
            _markdown_table(
                [
                    "Clip",
                    "Line",
                    "Class",
                    "GT in",
                    "GT out",
                    "GT total",
                    "Pred in",
                    "Pred out",
                    "Pred total",
                    "Signed error",
                    "Abs error",
                    "Relative error",
                    "In/out exact",
                ],
                rows,
            )
        )
        lines.append("")
        missing = metrics["counting"]["missing"]
        if missing["predictions"]:
            lines.append(
                "Missing predictions for GT clips: "
                + ", ".join(f"`{vid}`" for vid in missing["predictions"])
                + "."
            )
            lines.append("")
        if missing["ground_truth"]:
            lines.append(
                "Predictions without verified count GT (excluded from error metrics): "
                + ", ".join(f"`{vid}`" for vid in missing["ground_truth"])
                + "."
            )
            lines.append("")
    else:
        lines.append(
            "_No clip has both verified count ground truth and a prediction yet. "
            "Run `svc count` and verify counts in the Streamlit Count GT tab._"
        )
        lines.append("")
    lines.append(
        "Definitions: signed error = pred_total - gt_total; relative error = |error| / gt_total "
        "(undefined for zero GT and shown as n/a); MAE = mean |error| over (clip, class) pairs; "
        "WAPE = sum |error| / sum gt_total. Direction match means both `in` and `out` counts match."
    )
    lines.append("")

    # Annotation quality
    lines.append("## Annotation quality")
    lines.append("")
    frames = metrics["annotation"]["frames"]
    lines.append(
        f"- Pre-label frames: {frames['prelabels_total']} "
        f"({frames['prelabel_parse_failures']} flagged with parse problems)."
    )
    lines.append(
        f"- Reviewed frames: {frames['reviewed_total']} total — {frames['evaluated']} evaluated, "
        f"{frames['skipped']} skipped, {frames['missing_prelabel']} missing a pre-label."
    )
    lines.append(
        f"- Matching: class-aware Hungarian matching at IoU ≥ {metrics['annotation']['iou_threshold']:.2f}."
    )
    lines.append("")
    per_class = metrics["annotation"]["per_class"]
    if frames["evaluated"] > 0 and per_class:
        rows = []
        for label, stats in per_class.items():
            rows.append(
                [
                    label,
                    stats["gt_boxes"],
                    stats["pred_boxes"],
                    stats["tp"],
                    stats["fp"],
                    stats["fn"],
                    _fmt(stats["precision"], 3),
                    _fmt(stats["recall"], 3),
                    _fmt(stats["f1"], 3),
                    _fmt(stats["mean_matched_iou"], 3),
                    _fmt(stats["count_mae"], 2),
                ]
            )
        overall = annotation_overall
        rows.append(
            [
                "**micro overall**",
                overall["tp"] + overall["fn"],
                overall["tp"] + overall["fp"],
                overall["tp"],
                overall["fp"],
                overall["fn"],
                _fmt(overall["precision"], 3),
                _fmt(overall["recall"], 3),
                _fmt(overall["f1"], 3),
                _fmt(overall["mean_matched_iou"], 3),
                _fmt(overall["count_mae"], 2),
            ]
        )
        lines.append(
            _markdown_table(
                [
                    "Class",
                    "GT boxes",
                    "Pred boxes",
                    "TP",
                    "FP",
                    "FN",
                    "Precision",
                    "Recall",
                    "F1",
                    "Mean IoU (matched)",
                    "Count MAE/frame",
                ],
                rows,
            )
        )
        lines.append("")
    else:
        lines.append("_No reviewed frames yet; annotation quality cannot be computed._")
        lines.append("")

    effort = metrics["annotation"]["human_effort"]
    lines.append("### Human effort")
    lines.append("")
    lines.append(
        _markdown_table(
            ["Measure", "Value"],
            [
                ["Accepted frames", effort["accepted_frames"]],
                ["Corrected frames", effort["corrected_frames"]],
                ["Skipped frames", effort["skipped_frames"]],
                ["Acceptance rate (non-skipped)", _fmt(effort["acceptance_rate"], 3)],
                ["Correction rate (non-skipped)", _fmt(effort["correction_rate"], 3)],
                ["Median review seconds / frame", _fmt(effort["median_review_seconds"], 2)],
                ["Mean review seconds / frame", _fmt(effort["mean_review_seconds"], 2)],
            ],
        )
    )

    # Speed
    lines.append("## Speed")
    lines.append("")
    if speed_aggregate:
        rows = []
        for stage in SPEED_STAGES:
            stats = speed_aggregate["stages"].get(stage)
            if not stats:
                continue
            rows.append(
                [
                    stage,
                    stats["frames"],
                    _fmt(stats["mean_ms"], 3),
                    _fmt(stats["p50_ms"], 3),
                    _fmt(stats["p95_ms"], 3),
                    _fmt(stats["fps"], 1),
                ]
            )
        lines.append(
            _markdown_table(
                ["Stage", "Frames", "Mean ms", "p50 ms", "p95 ms", "FPS (1000/mean)"], rows
            )
        )
        lines.append("")
        lines.append(
            "Headline stage is `pipeline_ms` = inference + ByteTrack + line counting, "
            "excluding model load/download and overlay encoding. `total_ms` adds video decode "
            "and overlay rendering/encoding. Warm-up frames reported in each clip's "
            "`counts.json` are excluded."
        )
        lines.append("")
    else:
        lines.append("_No timing artifacts found yet._")
        lines.append("")

    env = metrics["speed"].get("environment")
    if env:
        lines.append("### Environment")
        lines.append("")
        packages = env.get("packages") or {}
        lines.append(
            _markdown_table(
                ["Item", "Value"],
                [
                    ["Platform", env.get("platform", "n/a")],
                    ["Python", env.get("python", "n/a")],
                    ["CPU count", env.get("cpu_count", "n/a")],
                    ["GPU", env.get("gpu") or "none detected"],
                    ["CUDA", env.get("cuda") or "n/a"],
                    ["Torch device (counting)", env.get("torch_device", "n/a")],
                    [
                        "Packages",
                        ", ".join(
                            f"{name} {version}" for name, version in packages.items() if version
                        )
                        or "n/a",
                    ],
                    ["Models", ", ".join(metrics["speed"].get("models") or []) or "n/a"],
                ],
            )
        )

    vlm = metrics["vlm"]
    if vlm["runs"]:
        lines.append("### VLM pre-labeling latency (offline, not video FPS)")
        lines.append("")
        rows = []
        for run in vlm["runs"]:
            rows.append(
                [
                    f"`{run['video_id']}`",
                    run.get("model") or "n/a",
                    run.get("quantization") or "n/a",
                    run.get("device") or "n/a",
                    run.get("frames_written") or 0,
                    run.get("parse_failures") or 0,
                    _fmt(run.get("mean_latency_s"), 2),
                    _fmt(run.get("median_latency_s"), 2),
                    _fmt(run.get("p95_latency_s"), 2),
                    _fmt(run.get("peak_vram_mb"), 0),
                ]
            )
        lines.append(
            _markdown_table(
                [
                    "Clip",
                    "Model",
                    "Quantization",
                    "Device",
                    "Frames",
                    "Parse failures",
                    "Mean s/frame",
                    "Median s/frame",
                    "p95 s/frame",
                    "Peak VRAM MB",
                ],
                rows,
            )
        )
        lines.append("")

    # Method notes and limitations
    lines.append("## Notes and limitations")
    lines.append("")
    lines.append(
        "- The benchmark is small and curated; per-clip results are shown instead of only averages."
    )
    lines.append(
        "- Speeds are hardware- and software-specific; report them together with the environment table."
    )
    lines.append(
        "- VLM boxes are proposals, not ground truth; annotation quality depends on complete "
        "whole-frame review against the rubric."
    )
    lines.append(
        "- In this repository count GT and reviewed box GT are **AI-assisted** "
        "(`svc-ai-assisted`), not verified by a named human reviewer. Recorded "
        "`review_seconds` reflect the assisted review pass, not human annotation time."
    )
    lines.append(
        "- VLM pre-labeling was CPU-only (no CUDA PyTorch wheel available in this environment) "
        "and bounded to one sampled frame per clip; see the VLM latency table above."
    )
    lines.append(
        "- Counting evaluation uses the primary line per clip and `unique` mode unless stated otherwise. "
        "Long occlusions can cause ByteTrack ID switches and double counts."
    )
    lines.append("")
    if figure_names:
        lines.append("## Figures")
        lines.append("")
        for name in figure_names:
            lines.append(f"![{name}](figures/{name})")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def write_report(
    metrics: dict[str, Any],
    reports_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
) -> ReportResult:
    """Write metrics.json, figures, and report.md from a metrics dict."""
    reports_path = Path(reports_dir)
    figures_dir = reports_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    figure_paths: dict[str, Path] = {}
    for name, builder, payload in (
        ("counting_error.png", _plot_counting, metrics),
        ("annotation_quality.png", _plot_annotation, metrics),
    ):
        path = builder(payload, figures_dir / name)
        if path is not None:
            figure_paths[name] = path
    latency_samples = (metrics.get("_latency_samples") or {}).get("pipeline_ms", [])
    latency_path = _plot_latency(latency_samples, figures_dir / "latency_histogram.png")
    if latency_path is not None:
        figure_paths["latency_histogram.png"] = latency_path

    serializable = {key: value for key, value in metrics.items() if not key.startswith("_")}
    metrics_path = reports_path / "metrics.json"
    _atomic_write_text(metrics_path, json.dumps(serializable, indent=2) + "\n")
    report_path = reports_path / "report.md"
    _atomic_write_text(
        report_path,
        render_report_markdown(metrics, figure_names=list(figure_paths)),
    )
    timings_path = None
    if data_dir is not None:
        video_ids = [video["id"] for video in metrics["dataset"]["videos"]] or None
        timings_path = _write_combined_timings(
            Path(data_dir), reports_path / "timings.csv", video_ids
        )
    return ReportResult(
        metrics=metrics,
        metrics_path=metrics_path,
        report_path=report_path,
        timings_path=timings_path,
        figure_paths=figure_paths,
    )


def evaluate_and_report(
    config: AppConfig,
    *,
    manifest: VideoManifest | None = None,
) -> ReportResult:
    """Compute all metrics from artifacts and write the full report bundle."""
    metrics = build_metrics(config, manifest=manifest)
    return write_report(metrics, config.project.reports_dir, data_dir=config.project.data_dir)
