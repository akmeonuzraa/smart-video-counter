"""File-backed persistence for pre-labels, reviewed labels, and count ground truth.

Raw VLM pre-labels are immutable from the review side: this module only reads them.
Reviewed labels and count ground truth live in separate folders and are written
atomically (``.tmp`` then replace) so a crash cannot leave a half-written JSON file.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from svc.schemas import (
    CountGroundTruth,
    CountResult,
    PrelabelFrame,
    ReviewedFrame,
    SampleIndex,
)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8", newline="\n")
    temp_path.replace(path)


def prelabels_dir(data_dir: str | Path, video_id: str) -> Path:
    return Path(data_dir) / "prelabels" / video_id


def reviewed_dir(data_dir: str | Path, video_id: str) -> Path:
    return Path(data_dir) / "reviewed" / video_id


def count_gt_dir(data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "ground_truth" / "counts"


def outputs_dir(data_dir: str | Path, video_id: str) -> Path:
    return Path(data_dir) / "outputs" / video_id


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Sample index and pre-labels
# ---------------------------------------------------------------------------


def load_sample_index(data_dir: str | Path, video_id: str) -> SampleIndex | None:
    path = Path(data_dir) / "frames" / video_id / "samples.json"
    if not path.is_file():
        return None
    return SampleIndex.model_validate(_load_json(path))


def load_prelabel(data_dir: str | Path, video_id: str, frame_index: int) -> PrelabelFrame | None:
    path = prelabels_dir(data_dir, video_id) / f"{frame_index:06d}.json"
    if not path.is_file():
        return None
    return PrelabelFrame.model_validate(_load_json(path))


def list_prelabels(data_dir: str | Path, video_id: str) -> list[PrelabelFrame]:
    directory = prelabels_dir(data_dir, video_id)
    if not directory.is_dir():
        return []
    frames: list[PrelabelFrame] = []
    for path in sorted(directory.glob("*.json")):
        if path.name == "run.json":
            continue
        try:
            frames.append(PrelabelFrame.model_validate(_load_json(path)))
        except (ValueError, json.JSONDecodeError):
            # Corrupt or foreign JSON should not crash the whole review session.
            continue
    frames.sort(key=lambda frame: frame.frame_index)
    return frames


def load_prelabel_run(data_dir: str | Path, video_id: str) -> dict[str, Any] | None:
    path = prelabels_dir(data_dir, video_id) / "run.json"
    if not path.is_file():
        return None
    return _load_json(path)


def discovered_prelabel_video_ids(data_dir: str | Path) -> list[str]:
    root = Path(data_dir) / "prelabels"
    if not root.is_dir():
        return []
    return sorted(child.name for child in root.iterdir() if child.is_dir())


def discovered_sample_video_ids(data_dir: str | Path) -> list[str]:
    root = Path(data_dir) / "frames"
    if not root.is_dir():
        return []
    return sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and (child / "samples.json").is_file()
    )


# ---------------------------------------------------------------------------
# Reviewed labels (annotation ground truth)
# ---------------------------------------------------------------------------


def reviewed_path(data_dir: str | Path, video_id: str, frame_index: int) -> Path:
    return reviewed_dir(data_dir, video_id) / f"{frame_index:06d}.json"


def load_reviewed(data_dir: str | Path, video_id: str, frame_index: int) -> ReviewedFrame | None:
    path = reviewed_path(data_dir, video_id, frame_index)
    if not path.is_file():
        return None
    return ReviewedFrame.model_validate(_load_json(path))


def list_reviewed(data_dir: str | Path, video_id: str) -> list[ReviewedFrame]:
    directory = reviewed_dir(data_dir, video_id)
    if not directory.is_dir():
        return []
    frames: list[ReviewedFrame] = []
    for path in sorted(directory.glob("*.json")):
        try:
            frames.append(ReviewedFrame.model_validate(_load_json(path)))
        except (ValueError, json.JSONDecodeError):
            continue
    frames.sort(key=lambda frame: frame.frame_index)
    return frames


def save_reviewed(data_dir: str | Path, frame: ReviewedFrame) -> Path:
    path = reviewed_path(data_dir, frame.video_id, frame.frame_index)
    atomic_write_text(path, frame.model_dump_json(indent=2) + "\n")
    return path


def discovered_reviewed_video_ids(data_dir: str | Path) -> list[str]:
    root = Path(data_dir) / "reviewed"
    if not root.is_dir():
        return []
    return sorted(child.name for child in root.iterdir() if child.is_dir())


# ---------------------------------------------------------------------------
# Count ground truth and predictions
# ---------------------------------------------------------------------------


def count_gt_path(data_dir: str | Path, video_id: str) -> Path:
    return count_gt_dir(data_dir) / f"{video_id}.json"


def load_count_ground_truth(data_dir: str | Path, video_id: str) -> CountGroundTruth | None:
    path = count_gt_path(data_dir, video_id)
    if not path.is_file():
        return None
    return CountGroundTruth.model_validate(_load_json(path))


def save_count_ground_truth(data_dir: str | Path, gt: CountGroundTruth) -> Path:
    path = count_gt_path(data_dir, gt.video_id)
    atomic_write_text(path, gt.model_dump_json(indent=2, by_alias=True) + "\n")
    return path


def list_count_ground_truth_ids(data_dir: str | Path = "data") -> list[str]:
    directory = count_gt_dir(data_dir)
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.json"))


def load_counts(data_dir: str | Path, video_id: str) -> CountResult | None:
    path = outputs_dir(data_dir, video_id) / "counts.json"
    if not path.is_file():
        return None
    return CountResult.model_validate(_load_json(path))


# ---------------------------------------------------------------------------
# Convenience iterators for evaluation
# ---------------------------------------------------------------------------


def iter_prelabels(
    data_dir: str | Path, video_ids: Iterable[str] | None = None
) -> list[tuple[str, PrelabelFrame]]:
    ids = list(video_ids) if video_ids is not None else discovered_prelabel_video_ids(data_dir)
    pairs: list[tuple[str, PrelabelFrame]] = []
    for video_id in ids:
        for frame in list_prelabels(data_dir, video_id):
            pairs.append((video_id, frame))
    return pairs


def iter_reviewed(
    data_dir: str | Path, video_ids: Iterable[str] | None = None
) -> list[tuple[str, ReviewedFrame]]:
    ids = list(video_ids) if video_ids is not None else discovered_reviewed_video_ids(data_dir)
    pairs: list[tuple[str, ReviewedFrame]] = []
    for video_id in ids:
        for frame in list_reviewed(data_dir, video_id):
            pairs.append((video_id, frame))
    return pairs
