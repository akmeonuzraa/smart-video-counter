"""Validation workflow helpers shared by the Streamlit UI, CLI, and tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from svc.schemas import (
    AnnotationObject,
    ClassCount,
    CountGroundTruth,
    CountsByLine,
    PrelabelFrame,
    ReviewedFrame,
    ReviewStatus,
    SampledFrame,
    VideoManifestEntry,
)
from svc.validation import store
from svc.video import H264Writer, probe_video

_BOX_TOLERANCE = 1e-4


def _sorted_box_signature(
    objects: Sequence[AnnotationObject],
) -> list[tuple[str, tuple[float, ...]]]:
    return sorted((obj.label, tuple(round(value, 5) for value in obj.bbox)) for obj in objects)


def objects_equal(
    first: Sequence[AnnotationObject],
    second: Sequence[AnnotationObject],
    *,
    tolerance: float = _BOX_TOLERANCE,
) -> bool:
    """Order-insensitive box comparison used to distinguish accept vs correction."""
    if len(first) != len(second):
        return False
    remaining = list(second)
    for obj in first:
        match_index = None
        for index, other in enumerate(remaining):
            if obj.label != other.label:
                continue
            if all(abs(a - b) <= tolerance for a, b in zip(obj.bbox, other.bbox, strict=True)):
                match_index = index
                break
        if match_index is None:
            return False
        remaining.pop(match_index)
    return True


def status_for_objects(
    prelabel_objects: Sequence[AnnotationObject], objects: Sequence[AnnotationObject]
) -> ReviewStatus:
    return (
        ReviewStatus.ACCEPTED
        if objects_equal(prelabel_objects, objects)
        else ReviewStatus.CORRECTED
    )


@dataclass
class ReviewProgress:
    video_id: str
    total: int
    accepted: int
    corrected: int
    skipped: int
    pending: int
    pending_frames: list[int]
    reviewed_frames: list[int]

    @property
    def reviewed(self) -> int:
        return self.accepted + self.corrected

    @property
    def completed(self) -> int:
        return self.accepted + self.corrected + self.skipped

    @property
    def completion_rate(self) -> float:
        return self.completed / self.total if self.total else 0.0

    @property
    def acceptance_rate(self) -> float:
        reviewed = self.reviewed
        return self.accepted / reviewed if reviewed else 0.0


def review_progress(
    data_dir: str | Path,
    video_id: str,
    frames: Sequence[SampledFrame | PrelabelFrame] | None = None,
) -> ReviewProgress:
    sample_frames = list(frames) if frames is not None else store.list_prelabels(data_dir, video_id)
    reviewed = {frame.frame_index: frame for frame in store.list_reviewed(data_dir, video_id)}
    accepted = corrected = skipped = 0
    pending_frames: list[int] = []
    reviewed_frames: list[int] = []
    for sample in sample_frames:
        review = reviewed.get(sample.frame_index)
        if review is None:
            pending_frames.append(sample.frame_index)
            continue
        reviewed_frames.append(sample.frame_index)
        if review.status is ReviewStatus.ACCEPTED:
            accepted += 1
        elif review.status is ReviewStatus.CORRECTED:
            corrected += 1
        else:
            skipped += 1
    return ReviewProgress(
        video_id=video_id,
        total=len(sample_frames),
        accepted=accepted,
        corrected=corrected,
        skipped=skipped,
        pending=len(pending_frames),
        pending_frames=pending_frames,
        reviewed_frames=reviewed_frames,
    )


def save_review(
    data_dir: str | Path,
    sample: SampledFrame | PrelabelFrame,
    *,
    objects: Sequence[AnnotationObject],
    reviewer: str,
    status: ReviewStatus | str,
    review_seconds: float,
) -> ReviewedFrame:
    """Persist a reviewed frame without ever touching the raw pre-label file.

    ``accepted`` requires identical boxes to the reference VLM pre-label when one
    exists (within rounding); ``skipped`` stores an empty object list; ``corrected``
    stores the edited boxes, including an empty list for a truly empty frame.
    Samples without a VLM pre-label (automatic detector only) cannot be "accepted".
    """
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("reviewer name must not be empty")
    if review_seconds < 0:
        raise ValueError("review_seconds must be >= 0")
    status_value = ReviewStatus(status)
    if status_value is ReviewStatus.ACCEPTED and not isinstance(sample, PrelabelFrame):
        raise ValueError("status 'accepted' requires a VLM pre-label to compare against")
    normalized_objects = list(objects)
    reference = getattr(sample, "objects", [])
    if status_value is ReviewStatus.ACCEPTED and not objects_equal(reference, normalized_objects):
        raise ValueError("status 'accepted' requires boxes identical to the pre-label")
    if status_value is ReviewStatus.SKIPPED:
        normalized_objects = []
    frame = ReviewedFrame(
        sample_id=sample.sample_id,
        video_id=sample.video_id,
        frame_index=sample.frame_index,
        reviewer=reviewer,
        reviewed_at=datetime.now(UTC),
        status=status_value,
        review_seconds=round(float(review_seconds), 3),
        objects=normalized_objects,
    )
    store.save_reviewed(data_dir, frame)
    return frame


def save_review_decision(
    data_dir: str | Path,
    sample: SampledFrame | PrelabelFrame,
    *,
    objects: Sequence[AnnotationObject],
    reviewer: str,
    review_seconds: float,
    force_corrected: bool = False,
) -> ReviewedFrame:
    """Save boxes, inferring accepted vs corrected unless ``force_corrected``."""
    status = status_for_objects(getattr(sample, "objects", []), objects)
    if force_corrected:
        status = ReviewStatus.CORRECTED
    return save_review(
        data_dir,
        sample,
        objects=objects,
        reviewer=reviewer,
        status=status,
        review_seconds=review_seconds,
    )


def save_skip(
    data_dir: str | Path,
    sample: SampledFrame | PrelabelFrame,
    *,
    reviewer: str,
    review_seconds: float,
) -> ReviewedFrame:
    return save_review(
        data_dir,
        sample,
        objects=[],
        reviewer=reviewer,
        status=ReviewStatus.SKIPPED,
        review_seconds=review_seconds,
    )


# ---------------------------------------------------------------------------
# Count ground truth
# ---------------------------------------------------------------------------


def empty_counts_for_entry(entry: VideoManifestEntry, *, primary_only: bool = True) -> CountsByLine:
    lines = [entry.primary_line_config] if primary_only else list(entry.lines)
    return {line.id: {label: ClassCount() for label in entry.classes} for line in lines}


def coerce_counts(raw: Mapping[str, Mapping[str, Any]], *, video_id: str = "") -> CountsByLine:
    """Convert ``{line: {label: {"in": n, "out": m} | ClassCount}}`` to ``CountsByLine``."""
    counts: CountsByLine = {}
    for line_id, per_class in raw.items():
        counts[line_id] = {}
        for label, value in per_class.items():
            if isinstance(value, ClassCount):
                counts[line_id][label] = value
            elif isinstance(value, Mapping):
                payload = dict(value)
                if "total" in payload:
                    total = payload.pop("total")
                    if "in" not in payload and "out" not in payload:
                        raise ValueError(
                            f"{video_id}/{line_id}/{label}: total without in/out is ambiguous"
                        )
                    expected = int(payload.get("in", 0)) + int(payload.get("out", 0))
                    if int(total) != expected:
                        raise ValueError(
                            f"{video_id}/{line_id}/{label}: total {total} != in + out {expected}"
                        )
                counts[line_id][label] = ClassCount.model_validate(payload)
            else:
                raise ValueError(f"{video_id}/{line_id}/{label}: expected mapping or ClassCount")
    return counts


def save_count_ground_truth(
    data_dir: str | Path,
    *,
    video_id: str,
    counts: Mapping[str, Mapping[str, Any]],
    reviewer: str,
    notes: str | None = None,
    mode: str = "unique",
    entry: VideoManifestEntry | None = None,
) -> CountGroundTruth:
    """Validate and save human-verified count ground truth for one clip."""
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("reviewer name must not be empty")
    coerced = coerce_counts(counts, video_id=video_id)
    if not coerced:
        raise ValueError("at least one line of counts is required")
    if entry is not None:
        valid_lines = {line.id for line in entry.lines}
        unknown_lines = set(coerced) - valid_lines
        if unknown_lines:
            raise ValueError(f"unknown line ids {sorted(unknown_lines)} for {video_id}")
        for line_id, per_class in coerced.items():
            unknown_labels = set(per_class) - set(entry.classes)
            if unknown_labels:
                raise ValueError(
                    f"unknown classes {sorted(unknown_labels)} for {video_id}/{line_id}"
                )
    gt = CountGroundTruth(
        video_id=video_id,
        mode=mode,  # type: ignore[arg-type]
        counts=coerced,
        verified_by=reviewer,
        verified_at=datetime.now(UTC),
        notes=notes.strip() if notes and notes.strip() else None,
    )
    store.save_count_ground_truth(data_dir, gt)
    return gt


# ---------------------------------------------------------------------------
# Ground-truth count preview video (raw clip + line only, no predictions)
# ---------------------------------------------------------------------------


def gt_preview_path(data_dir: str | Path, video_id: str) -> Path:
    return Path(data_dir) / "outputs" / "gt_preview" / f"{video_id}_line.mp4"


def ensure_gt_preview(
    entry: VideoManifestEntry,
    *,
    data_dir: str | Path = "data",
    overwrite: bool = False,
) -> Path:
    """Render the raw clip with only the counting line and IN/OUT labels.

    This is intentionally prediction-free so the reviewer can count from the video
    without anchoring on the model's numbers. Requires the count extras (OpenCV and
    imageio-ffmpeg); Streamlit imports this lazily and reports a friendly error.
    """
    import cv2

    from svc.counting.geometry import line_to_pixels
    from svc.viz.overlay import OverlayRenderer

    destination = gt_preview_path(data_dir, entry.id)
    if destination.is_file() and not overwrite:
        return destination
    video_path = Path(entry.path)
    meta = probe_video(video_path)
    line = entry.primary_line_config
    renderer = OverlayRenderer(
        lines=[line_to_pixels(line, (meta.width, meta.height))],
        frame_size=(meta.width, meta.height),
        fps=meta.fps,
        classes=entry.classes,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.stem + ".tmp.mp4")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    frame_index = 0
    try:
        with H264Writer(
            temp_path, width=meta.width, height=meta.height, fps=meta.fps, preset="veryfast"
        ) as writer:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                canvas = renderer.render(frame, frame_index=frame_index, tracked=[], counts={})
                writer.write(canvas)
                frame_index += 1
    finally:
        capture.release()
    if frame_index == 0:
        temp_path.unlink(missing_ok=True)
        raise ValueError(f"no frames could be decoded from {video_path}")
    temp_path.replace(destination)
    return destination


def existing_preview_video(data_dir: str | Path, video_id: str) -> Path | None:
    """Best available precomputed video: GT preview first, then overlay, then raw."""
    preview = gt_preview_path(data_dir, video_id)
    if preview.is_file():
        return preview
    overlay = store.outputs_dir(data_dir, video_id) / "overlay.mp4"
    if overlay.is_file():
        return overlay
    return None


def load_any_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def imported_annotation_objects(raw_objects: Sequence[Mapping[str, Any]]) -> list[AnnotationObject]:
    """Validate raw dict boxes from a component payload."""
    return [AnnotationObject.model_validate(dict(obj)) for obj in raw_objects]


def line_label_legend(entry: VideoManifestEntry) -> str:
    line = entry.primary_line_config
    return (
        f"Primary line '{line.id}': A=({line.a[0]:.2f}, {line.a[1]:.2f}) -> "
        f"B=({line.b[0]:.2f}, {line.b[1]:.2f}); IN side = {line.in_side}"
    )
