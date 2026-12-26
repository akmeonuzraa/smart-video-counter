"""Deterministic frame sampling for VLM pre-labeling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from svc.config import AppConfig
from svc.schemas import SampledFrame, SampleIndex, VideoManifest, VideoManifestEntry
from svc.video import probe_video


def frame_indices_for_duration(frame_count: int, fps: float, sample_every_s: float) -> list[int]:
    """Return frame indices at ``0, dt, 2*dt, ...`` within the clip's duration."""
    if frame_count <= 0:
        return []
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    if sample_every_s <= 0.0:
        raise ValueError(f"sample_every_s must be positive, got {sample_every_s}")
    duration_s = frame_count / fps
    count = max(1, math.ceil(duration_s / sample_every_s))
    indices: list[int] = []
    for step in range(count):
        index = round(step * sample_every_s * fps)
        if index >= frame_count:
            break
        indices.append(index)
    return list(dict.fromkeys(indices))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8", newline="\n")
    temp_path.replace(path)


@dataclass
class SampleVideoResult:
    video_id: str
    index: SampleIndex
    output_dir: Path
    samples_path: Path
    images_written: int
    fps: float
    width: int
    height: int
    frame_count: int = 0
    sha256: str = ""


def sample_video(
    video_path: str | Path,
    *,
    video_id: str,
    data_dir: str | Path = "data",
    sample_every_s: float = 2.0,
    overwrite: bool = False,
    jpeg_quality: int = 92,
) -> SampleVideoResult:
    """Extract evenly spaced frames and write ``samples.json``.

    Frame selection depends only on metadata (fps, frame count) and the cadence, so
    repeated runs produce identical indices. The video is decoded sequentially; the
    reported container frame count may overestimate the decodable frames, in which
    case the last sample is simply the last target that was reachable.
    """
    import cv2

    if sample_every_s <= 0.0:
        raise ValueError("sample_every_s must be positive")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be within [0, 100]")

    video_path = Path(video_path)
    meta = probe_video(video_path)
    targets = frame_indices_for_duration(meta.frame_count, meta.fps, sample_every_s)
    target_set = set(targets)

    frames_dir = Path(data_dir) / "frames" / video_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    samples_path = frames_dir / "samples.json"

    saved: list[SampledFrame] = []
    images_written = 0
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_index in target_set:
                height, width = frame.shape[:2]
                image_rel = (
                    Path(data_dir) / "frames" / video_id / f"{frame_index:06d}.jpg"
                ).as_posix()
                image_path = frames_dir / f"{frame_index:06d}.jpg"
                if overwrite or not image_path.exists():
                    if not cv2.imwrite(
                        str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                    ):
                        raise RuntimeError(f"could not write sampled frame {image_path}")
                    images_written += 1
                saved.append(
                    SampledFrame(
                        sample_id=f"{video_id}__f{frame_index:06d}",
                        video_id=video_id,
                        frame_index=frame_index,
                        timestamp_s=round(frame_index / meta.fps, 6),
                        image=image_rel,
                        frame_size=(width, height),
                    )
                )
            frame_index += 1
    finally:
        capture.release()

    if not saved:
        raise ValueError(f"no frames could be sampled from {video_path}")

    index = SampleIndex(
        video_id=video_id,
        sample_every_s=sample_every_s,
        frames=saved,
    )
    _atomic_write_text(samples_path, index.model_dump_json(indent=2) + "\n")
    return SampleVideoResult(
        video_id=video_id,
        index=index,
        output_dir=frames_dir,
        samples_path=samples_path,
        images_written=images_written,
        fps=meta.fps,
        width=meta.width,
        height=meta.height,
        frame_count=meta.frame_count,
        sha256=meta.sha256,
    )


def sample_manifest(
    manifest: VideoManifest,
    config: AppConfig,
    *,
    video_ids: Sequence[str] | None = None,
    overwrite: bool = False,
) -> list[SampleVideoResult]:
    """Sample every selected manifest clip (or all clips when ``video_ids`` is None)."""
    if video_ids:
        entries: list[VideoManifestEntry] = [manifest.get(video_id) for video_id in video_ids]
    else:
        entries = list(manifest.videos)
    results: list[SampleVideoResult] = []
    for entry in entries:
        result = sample_video(
            entry.path,
            video_id=entry.id,
            data_dir=config.project.data_dir,
            sample_every_s=config.annotate.sample_every_s,
            overwrite=overwrite,
        )
        results.append(result)
    return results


def load_sample_index(path: str | Path) -> SampleIndex:
    """Load and validate ``samples.json``."""
    samples_path = Path(path)
    if not samples_path.is_file():
        raise FileNotFoundError(f"sample index not found: {samples_path}")
    return SampleIndex.model_validate_json(samples_path.read_text(encoding="utf-8"))


def resolve_sample_image_paths(
    index: SampleIndex, data_dir: str | Path = "data", base_dir: str | Path | None = None
) -> list[tuple[SampledFrame, Path]]:
    """Resolve each sample's stored image path against cwd or the data directory.

    ``samples.json`` stores repo-relative paths such as ``data/frames/<id>/<frame>.jpg``.
    If the caller configured a custom absolute or relative data directory, the fallback
    maps the path under that directory using the portion after ``frames/``.
    """
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    root = Path(data_dir)
    resolved: list[tuple[SampledFrame, Path]] = []
    for sample in index.frames:
        stored = Path(sample.image)
        candidate = stored if stored.is_absolute() else base / stored
        if not candidate.is_file():
            parts = stored.parts
            if "frames" in parts:
                start = parts.index("frames")
                fallback = root.joinpath(*parts[start:])
                if not fallback.is_absolute():
                    fallback = base / fallback
                candidate = fallback
        resolved.append((sample, candidate))
    return resolved


def image_relative_path(data_dir: str | Path, video_id: str, frame_index: int) -> str:
    """Canonical repo-relative path for a sampled frame."""
    return (Path(data_dir) / "frames" / video_id / f"{frame_index:06d}.jpg").as_posix()
