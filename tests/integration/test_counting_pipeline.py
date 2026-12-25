"""Integration test: full counting pipeline with a synthetic clip and a fake tracker.

Requires the ``count`` extra (OpenCV + imageio-ffmpeg); skipped when unavailable.
The real YOLOv8 + ByteTrack smoke run is a separate manual/integration step.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from svc.config import load_config  # noqa: E402
from svc.counting.pipeline import count_video  # noqa: E402
from svc.schemas import Direction, LineConfig, TrackedObject  # noqa: E402
from svc.video import sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT, FPS, FRAMES = 200, 200, 10.0, 24
# With min_track_age=3: frames 0-1 are ignored; frame 2 initializes the left side;
# frames 4 (in-band) -> 5 (in-band, actual crossing) -> 6/7 header confirm right side.
CROSSING_XS: list[float] = [60, 60, 80, 90, 96, 104, 112, 112, 112, 120, 120, 120] + [120] * 12


class FakeTracker:
    """Returns one person box per frame at a scripted x position (bottom-center anchor)."""

    def __init__(self, xs: list[float]) -> None:
        self._xs = xs
        self.calls = 0

    def track(self, frame: Any, frame_index: int = 0) -> list[TrackedObject]:
        self.calls += 1
        x = self._xs[min(frame_index, len(self._xs) - 1)]
        return [
            TrackedObject(
                track_id=1,
                label="person",
                bbox=(x - 10.0, 110.0, x + 10.0, 150.0),
                confidence=0.9,
            )
        ]


def _write_synthetic_video(path: Path, frames: int = FRAMES) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), "OpenCV could not open an MJPG VideoWriter"
    try:
        for index in range(frames):
            frame = np.full((HEIGHT, WIDTH, 3), 70, dtype=np.uint8)
            # A moving bright bar makes the clip visibly non-static; detection is faked.
            x = 20 + (index * 5) % 160
            cv2.rectangle(frame, (x, 100), (x + 18, 160), (40, 200, 240), -1)
            writer.write(frame)
    finally:
        writer.release()


def _config(*, warmup: int = 3, save_overlay: bool = True):
    config = load_config(ROOT / "configs" / "default.yaml")
    counting = config.counting.model_copy(
        update={"hysteresis_px": 5.0, "min_confirm_frames": 2, "min_track_age": 3}
    )
    benchmark = config.benchmark.model_copy(update={"warmup_frames": warmup})
    output = config.output.model_copy(
        update={"save_overlay": save_overlay, "crf": 30, "preset": "ultrafast"}
    )
    return config.model_copy(
        update={"counting": counting, "benchmark": benchmark, "output": output}
    )


LINE = LineConfig(id="main", a=(0.5, 0.0), b=(0.5, 1.0), in_side="negative")


@pytest.mark.integration
def test_count_video_end_to_end_with_overlay_and_artifacts(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.avi"
    _write_synthetic_video(video_path)
    digest = sha256_file(video_path)

    tracker = FakeTracker(CROSSING_XS)
    outcome = count_video(
        video_path,
        lines=[LINE],
        classes=["person", "car"],
        config=_config(),
        output_root=tmp_path / "outputs",
        video_id="synthetic",
        tracker=tracker,
        expected_sha256=digest,
        verbose=False,
    )

    assert tracker.calls == FRAMES
    assert outcome.frames_processed == FRAMES
    assert outcome.output_dir == tmp_path / "outputs" / "synthetic"
    assert outcome.overlay_path == outcome.output_dir / "overlay.mp4"
    for path in (
        outcome.overlay_path,
        outcome.events_path,
        outcome.counts_path,
        outcome.timings_path,
    ):
        assert path is not None and path.is_file() and path.stat().st_size > 0

    # Events.
    assert len(outcome.events) == 1
    event = outcome.events[0]
    assert event.direction is Direction.IN
    assert event.frame_index == 7
    assert event.track_id == 1
    assert event.crossing_point == pytest.approx((0.5, 0.75))
    event_lines = outcome.events_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(event_lines) == 1
    persisted_event = json.loads(event_lines[0])
    assert persisted_event["direction"] == "in"
    assert persisted_event["crossing_point"] == pytest.approx([0.5, 0.75])

    # Counts and provenance.
    counts_payload = json.loads(outcome.counts_path.read_text(encoding="utf-8"))
    assert counts_payload["video_id"] == "synthetic"
    assert counts_payload["mode"] == "unique"
    assert counts_payload["counts"]["main"]["person"] == {"in": 1, "out": 0, "total": 1}
    assert counts_payload["counts"]["main"]["car"] == {"in": 0, "out": 0, "total": 0}
    run = counts_payload["run"]
    assert run["video_sha256"] == digest
    assert run["frames_processed"] == FRAMES
    assert run["classes"] == ["person", "car"]
    assert run["speed"]["frames_total"] == FRAMES
    assert run["speed"]["warmup_frames_excluded"] == 3
    assert run["speed"]["frames_measured"] == FRAMES - 3
    assert run["environment"]["platform"]
    pipeline_stats = run["speed"]["stages"]["pipeline_ms"]
    assert pipeline_stats["frames"] == FRAMES - 3
    assert pipeline_stats["mean_ms"] > 0
    assert pipeline_stats["fps"] == pytest.approx(1000.0 / pipeline_stats["mean_ms"])

    # Timing CSV.
    with outcome.timings_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == FRAMES
    assert [int(row["frame_index"]) for row in rows] == list(range(FRAMES))
    assert sum(int(row["events"]) for row in rows) == 1
    assert float(rows[0]["total_ms"]) >= float(rows[0]["pipeline_ms"])

    # Overlay is a readable H.264 MP4 with the expected frame count and size.
    capture = cv2.VideoCapture(str(outcome.overlay_path))
    try:
        assert capture.isOpened()
        assert round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == WIDTH
        assert round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == HEIGHT
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS, abs=0.05)
        decoded = 0
        sample_frame = None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if decoded == 8:  # just after the crossing flash is scheduled
                sample_frame = frame.copy()
            decoded += 1
        assert decoded == FRAMES
        assert sample_frame is not None and sample_frame.shape == (HEIGHT, WIDTH, 3)
        # The overlay must have drawn something on the mid-gray synthetic background.
        assert sample_frame.std() > 10.0
    finally:
        capture.release()


@pytest.mark.integration
def test_count_video_without_overlay(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.avi"
    _write_synthetic_video(video_path, frames=8)
    outcome = count_video(
        video_path,
        lines=[LINE],
        classes=["person"],
        config=_config(save_overlay=False),
        output_root=tmp_path / "outputs",
        video_id="no_overlay",
        tracker=FakeTracker(CROSSING_XS),
        verbose=False,
    )
    assert outcome.frames_processed == 8
    assert outcome.overlay_path is None
    assert not (outcome.output_dir / "overlay.mp4").exists()
    assert outcome.events_path.is_file()
    assert outcome.counts_path.is_file()


@pytest.mark.integration
def test_count_video_rejects_sha256_mismatch(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.avi"
    _write_synthetic_video(video_path, frames=4)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        count_video(
            video_path,
            lines=[LINE],
            classes=["person"],
            config=_config(save_overlay=False),
            output_root=tmp_path / "outputs",
            video_id="mismatch",
            tracker=FakeTracker(CROSSING_XS),
            expected_sha256="0" * 64,
            verbose=False,
        )
