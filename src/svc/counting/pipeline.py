"""End-to-end counting pipeline for one video: decode, track, count, render, persist."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from svc.config import AppConfig, resolve_model_path
from svc.counting.geometry import line_to_pixels
from svc.counting.line_counter import LineCounter
from svc.detection.base import TrackerSession
from svc.evaluation.speed import SPEED_STAGES, CudaSync, environment_info, summarize_timings
from svc.schemas import AnchorMode, CountEvent, CountingMode, CountResult, LineConfig, RunInfo
from svc.video import H264Writer, VideoMeta, VideoReader, probe_video
from svc.viz.overlay import OverlayRenderer

TIMING_COLUMNS: tuple[str, ...] = (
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
class CountVideoResult:
    """Artifacts and summary returned by :func:`count_video`."""

    video_id: str
    meta: VideoMeta
    result: CountResult
    events: list[CountEvent]
    output_dir: Path
    overlay_path: Path | None
    events_path: Path
    counts_path: Path
    timings_path: Path
    frames_processed: int
    speed: dict[str, Any]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8", newline="\n")
    temp_path.replace(path)


def _format_timings_csv(timings: Sequence[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(TIMING_COLUMNS)
    float_columns = {"decode_ms", "track_ms", "count_ms", "pipeline_ms", "overlay_ms", "total_ms"}
    for row in timings:
        formatted = []
        for column in TIMING_COLUMNS[1:]:
            value = row[column]
            formatted.append(f"{float(value):.4f}" if column in float_columns else value)
        writer.writerow([row["frame_index"], *formatted])
    return buffer.getvalue()


def count_video(
    video_path: str | Path,
    *,
    lines: Sequence[LineConfig],
    classes: Sequence[str],
    config: AppConfig,
    output_root: str | Path | None = None,
    video_id: str | None = None,
    tracker: TrackerSession | None = None,
    mode: CountingMode | str | None = None,
    anchor: AnchorMode | str | None = None,
    save_overlay: bool | None = None,
    expected_sha256: str | None = None,
    warmup_frames: int | None = None,
    model_load_s: float | None = None,
    verbose: bool = True,
) -> CountVideoResult:
    """Run YOLOv8 + ByteTrack + :class:`LineCounter` over a video and write artifacts.

    Parameters left as ``None`` fall back to ``config``. Injecting ``tracker`` is the
    seam used by tests to run the full I/O path without model weights.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    meta = probe_video(video_path)
    if expected_sha256 is not None and meta.sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {video_path}: manifest has {expected_sha256[:12]}..., "
            f"file is {meta.sha256[:12]}..."
        )

    target_classes = list(classes)
    if not target_classes:
        raise ValueError("at least one target class is required")
    video_id = video_id or video_path.stem
    if not video_id or any(char in video_id for char in '<>:"/\\|?*'):
        raise ValueError(f"invalid video id {video_id!r}")

    if output_root is None:
        output_root = Path(config.project.data_dir) / "outputs"
    output_dir = Path(output_root) / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    mode_value = CountingMode(mode) if mode is not None else config.counting.mode
    anchor_value = AnchorMode(anchor) if anchor is not None else config.counting.anchor

    counter = LineCounter(
        lines=lines,
        frame_size=(meta.width, meta.height),
        classes=target_classes,
        mode=mode_value,
        anchor=anchor_value,
        per_class_anchor=config.counting.per_class_anchor,
        hysteresis_px=config.counting.hysteresis_px,
        min_confirm_frames=config.counting.min_confirm_frames,
        min_track_age=config.counting.min_track_age,
        video_id=video_id,
        fps=meta.fps,
    )

    # Build the tracker only after the video is readable, so config/video errors are cheap.
    if tracker is None:
        from svc.detection.yolo_bytetrack import YoloByteTrack

        tracker_config = Path(config.tracker.config).resolve()
        if not tracker_config.is_file():
            raise FileNotFoundError(f"ByteTrack config not found: {tracker_config}")
        model_path = resolve_model_path(config.detector.model, config.project.models_dir)
        if not model_path.is_absolute() and model_path.parent != Path("."):
            model_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        tracker = YoloByteTrack(
            model_path=model_path,
            tracker_config=tracker_config,
            classes=target_classes,
            imgsz=config.detector.imgsz,
            conf=config.detector.conf,
            iou=config.detector.iou,
            device=config.detector.device,
            verbose=False,
        )
        model_load_s = time.perf_counter() - started

    want_overlay = config.output.save_overlay if save_overlay is None else bool(save_overlay)
    renderer: OverlayRenderer | None = None
    if want_overlay:
        renderer = OverlayRenderer(
            lines=[line_to_pixels(line, (meta.width, meta.height)) for line in lines],
            frame_size=(meta.width, meta.height),
            fps=meta.fps,
            classes=target_classes,
            anchor=anchor_value,
            per_class_anchor=config.counting.per_class_anchor,
            draw_confidence=config.output.draw_confidence,
        )

    sync = CudaSync()
    timings: list[dict[str, Any]] = []
    overlay_path = output_dir / "overlay.mp4" if want_overlay else None
    frame_index = 0
    seen: dict[tuple[str, int], int] = {}
    min_seen = max(1, round(meta.fps / 2))  # ignore tracks visible for under 0.5 s

    with VideoReader(video_path) as reader, contextlib.ExitStack() as stack:
        writer: H264Writer | None = None
        if overlay_path is not None:
            writer = stack.enter_context(
                H264Writer(
                    overlay_path,
                    width=meta.width,
                    height=meta.height,
                    fps=meta.fps,
                    crf=config.output.crf,
                    preset=config.output.preset,
                )
            )

        while True:
            started = time.perf_counter()
            ok, frame = reader.read()
            decode_ms = (time.perf_counter() - started) * 1000.0
            if not ok or frame is None:
                break
            if frame.shape[0] != meta.height or frame.shape[1] != meta.width:
                raise ValueError(
                    f"frame {frame_index} decoded as {frame.shape[1]}x{frame.shape[0]}, "
                    f"expected {meta.width}x{meta.height}"
                )

            sync()
            started = time.perf_counter()
            tracked = tracker.track(frame, frame_index=frame_index)
            sync()
            track_ms = (time.perf_counter() - started) * 1000.0

            started = time.perf_counter()
            new_events = counter.update(frame_index, tracked)
            count_ms = (time.perf_counter() - started) * 1000.0

            for obj in tracked:
                if obj.track_id is not None:
                    key = (obj.label, obj.track_id)
                    seen[key] = seen.get(key, 0) + 1
            totals = {
                label: sum(k[0] == label and n >= min_seen for k, n in seen.items())
                for label in target_classes
            }

            overlay_ms = 0.0
            if writer is not None:
                started = time.perf_counter()
                assert renderer is not None
                renderer.add_events(frame_index, new_events)
                canvas = renderer.render(
                    frame,
                    frame_index=frame_index,
                    tracked=tracked,
                    counts=counter.snapshot_counts(),
                    totals=totals,
                )
                writer.write(canvas)
                overlay_ms = (time.perf_counter() - started) * 1000.0

            pipeline_ms = track_ms + count_ms
            timings.append(
                {
                    "frame_index": frame_index,
                    "decode_ms": decode_ms,
                    "track_ms": track_ms,
                    "count_ms": count_ms,
                    "pipeline_ms": pipeline_ms,
                    "overlay_ms": overlay_ms,
                    "total_ms": decode_ms + pipeline_ms + overlay_ms,
                    "events": len(new_events),
                }
            )
            frame_index += 1

        if frame_index == 0:
            raise ValueError(f"no frames could be decoded from {video_path}")

    events = counter.events
    effective_warmup = config.benchmark.warmup_frames if warmup_frames is None else warmup_frames
    speed = summarize_timings(timings, warmup_frames=effective_warmup, stages=SPEED_STAGES)
    if model_load_s is not None:
        speed["model_load_s"] = round(float(model_load_s), 4)
    speed["frames_processed"] = frame_index

    run = RunInfo(
        model=config.detector.model,
        imgsz=config.detector.imgsz,
        conf=config.detector.conf,
        iou=config.detector.iou,
        tracker="bytetrack",
        tracker_config=config.tracker.config,
        classes=target_classes,
        video_sha256=meta.sha256,
        frames_processed=frame_index,
        model_load_s=model_load_s,
        speed=speed,
        environment=environment_info({"torch_device": sync.device_name or "cpu"}),
        created_at=datetime.now(UTC),
    )
    result = counter.result(run)

    events_path = output_dir / "events.jsonl"
    counts_path = output_dir / "counts.json"
    timings_path = output_dir / "timings.csv"
    events_text = "".join(event.model_dump_json() + "\n" for event in events)
    _atomic_write_text(events_path, events_text)
    _atomic_write_text(output_dir / "detected.json", json.dumps(totals) + "\n")
    _atomic_write_text(counts_path, result.model_dump_json(indent=2, by_alias=True) + "\n")
    _atomic_write_text(timings_path, _format_timings_csv(timings))

    if verbose:
        print(
            f"[{video_id}] {frame_index} frames, {len(events)} events -> {output_dir}",
        )

    return CountVideoResult(
        video_id=video_id,
        meta=meta,
        result=result,
        events=events,
        output_dir=output_dir,
        overlay_path=overlay_path,
        events_path=events_path,
        counts_path=counts_path,
        timings_path=timings_path,
        frames_processed=frame_index,
        speed=speed,
    )
