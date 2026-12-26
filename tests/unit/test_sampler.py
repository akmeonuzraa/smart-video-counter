from __future__ import annotations

import json
from pathlib import Path

import pytest

from svc.annotate.parser import parse_objects
from svc.annotate.sampler import (
    frame_indices_for_duration,
    load_sample_index,
    resolve_sample_image_paths,
    sample_video,
)
from svc.annotate.vlm_labeler import LabelDraft, prelabel_video
from svc.config import AnnotateConfig, AppConfig, ProjectConfig
from svc.schemas import VideoManifestEntry

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def test_frame_indices_even_cadence_and_edge_cases() -> None:
    assert frame_indices_for_duration(600, 30.0, 2.0) == [
        0,
        60,
        120,
        180,
        240,
        300,
        360,
        420,
        480,
        540,
    ]
    assert frame_indices_for_duration(90, 30.0, 2.0) == [0, 60]
    assert frame_indices_for_duration(30, 30.0, 2.0) == [0]
    assert frame_indices_for_duration(15, 30.0, 2.0) == [0]
    assert frame_indices_for_duration(0, 30.0, 2.0) == []
    with pytest.raises(ValueError, match="fps"):
        frame_indices_for_duration(10, 0.0, 1.0)
    with pytest.raises(ValueError, match="sample_every_s"):
        frame_indices_for_duration(10, 30.0, 0.0)


def _write_video(path: Path, frames: int = 12, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((120, 160, 3), 40 + index * 10, dtype=np.uint8)
            cv2.rectangle(frame, (10 + index * 5, 20), (60 + index * 5, 100), (30, 200, 240), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_sample_video_writes_frames_and_deterministic_index(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=12, fps=10.0)
    data_dir = tmp_path / "data"

    result = sample_video(
        video,
        video_id="clip",
        data_dir=data_dir,
        sample_every_s=0.3,
        overwrite=False,
    )
    # 12 frames at 10 fps = 1.2 s -> indices 0, 3, 6, 9.
    assert [frame.frame_index for frame in result.index.frames] == [0, 3, 6, 9]
    assert result.images_written == 4
    assert result.samples_path == data_dir / "frames" / "clip" / "samples.json"
    assert result.samples_path.is_file()
    for sample in result.index.frames:
        assert (data_dir / "frames" / "clip" / f"{sample.frame_index:06d}.jpg").is_file()
        assert sample.sample_id == f"clip__f{sample.frame_index:06d}"
        assert sample.frame_size == (160, 120)
        assert sample.timestamp_s == pytest.approx(sample.frame_index / 10.0)
        assert sample.image == f"{data_dir.as_posix()}/frames/clip/{sample.frame_index:06d}.jpg"

    loaded = load_sample_index(result.samples_path)
    assert loaded == result.index

    again = sample_video(
        video, video_id="clip", data_dir=data_dir, sample_every_s=0.3, overwrite=False
    )
    assert again.images_written == 0
    assert [frame.frame_index for frame in again.index.frames] == [0, 3, 6, 9]

    rewritten = sample_video(
        video, video_id="clip", data_dir=data_dir, sample_every_s=0.3, overwrite=True
    )
    assert rewritten.images_written == 4


def test_resolve_sample_image_paths_handles_alternative_data_dir(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=8, fps=10.0)
    custom_dir = tmp_path / "custom_data"
    result = sample_video(video, video_id="clip", data_dir=custom_dir, sample_every_s=0.2)
    # Simulate a moved project directory: stored path is stale, fallback maps under data_dir.
    moved_dir = tmp_path / "moved_data"
    moved_dir.mkdir()
    (moved_dir / "frames").mkdir()
    (moved_dir / "frames" / "clip").mkdir()
    for sample in result.index.frames:
        source = custom_dir / "frames" / "clip" / f"{sample.frame_index:06d}.jpg"
        (moved_dir / "frames" / "clip" / source.name).write_bytes(source.read_bytes())
    moved_index = result.index.model_copy(
        update={
            "frames": [
                sample.model_copy(
                    update={"image": f"data/frames/clip/{sample.frame_index:06d}.jpg"}
                )
                for sample in result.index.frames
            ]
        }
    )
    resolved = resolve_sample_image_paths(
        moved_index, data_dir=moved_dir, base_dir=tmp_path / "nope"
    )
    assert all(path.is_file() for _, path in resolved)
    assert all(str(path).startswith(str(moved_dir)) for _, path in resolved)


class FakeLabeler:
    model_id = "fake/qwen-vl"
    revision = "abc123"
    quantization = "none"
    device_label = "cpu"

    def __init__(self, *, fail_frames: set[int] | None = None) -> None:
        self.fail_frames = fail_frames or set()
        self.calls: list[tuple[str, tuple[str, ...], tuple[int, int]]] = []
        self.closed = False

    def prelabel_image(
        self, image_path: str | Path, *, labels: list[str], frame_size: tuple[int, int]
    ) -> LabelDraft:
        index = int(Path(image_path).stem)
        self.calls.append((str(image_path), tuple(labels), frame_size))
        if index in self.fail_frames:
            return LabelDraft(
                objects=[],
                raw_response="not json",
                parse_ok=False,
                latency_s=1.25,
                retries=1,
                notes=["bad"],
            )
        raw = (
            '{"objects": [{"label": "person", "bbox_2d": [100, 200, 300, 800]},'
            ' {"label": "car", "bbox_2d": [400, 400, 700, 700]}]}'
        )
        parsed = parse_objects(
            raw,
            allowed_labels=labels,
            frame_size=frame_size,
            coordinate_mode="normalized_1000",
        )
        return LabelDraft(
            objects=parsed.objects,
            raw_response=raw,
            parse_ok=parsed.parse_ok,
            latency_s=0.5 + index / 100.0,
            retries=0,
            coordinate_mode="normalized_1000",
        )

    def close(self) -> None:
        self.closed = True


def test_prelabel_video_writes_frames_skips_existing_and_records_run(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=12, fps=10.0)
    data_dir = tmp_path / "data"
    sample_video(video, video_id="clip", data_dir=data_dir, sample_every_s=0.3)
    entry = VideoManifestEntry(
        id="clip",
        path=str(video),
        classes=["person", "car"],
        lines=[{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0]}],
    )
    annotate = AnnotateConfig(sample_every_s=0.3)
    fake = FakeLabeler(fail_frames={6})

    result = prelabel_video(
        entry,
        data_dir=data_dir,
        annotate_config=annotate,
        labeler=fake,
        verbose=False,
    )
    assert result.frames_total == 4
    assert result.frames_written == 4
    assert result.frames_skipped == 0
    assert result.parse_failures == 1
    assert len(fake.calls) == 4
    assert not fake.closed  # injected labelers are owned by the caller
    assert fake.calls[0][2] == (160, 120)

    out_dir = data_dir / "prelabels" / "clip"
    payloads = [
        json.loads((out_dir / f"{index:06d}.json").read_text(encoding="utf-8"))
        for index in (0, 3, 6, 9)
    ]
    assert [payload["frame_index"] for payload in payloads] == [0, 3, 6, 9]
    assert payloads[0]["source"]["model"] == "fake/qwen-vl"
    assert payloads[0]["source"]["revision"] == "abc123"
    assert payloads[0]["source"]["prompt_version"] == annotate.prompt_version
    assert payloads[0]["source"]["quantization"] == "none"
    assert payloads[0]["source"]["device"] == "cpu"
    assert payloads[0]["source"]["coordinate_mode"] == "normalized_1000"
    assert payloads[0]["source"]["retries"] == 0
    assert payloads[0]["objects"][0] == {
        "label": "person",
        "bbox": [0.1, 0.2, 0.3, 0.8],
    }
    assert payloads[2]["parse_ok"] is False
    assert payloads[2]["raw_response"] == "not json"
    assert payloads[2]["source"]["retries"] == 1
    assert payloads[2]["objects"] == []

    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run["video_id"] == "clip"
    assert run["frames_written"] == 4
    assert run["parse_failures"] == 1
    assert run["timings_s"]["processed"] == 4
    assert run["timings_s"]["mean"] == pytest.approx((0.5 + 0.53 + 1.25 + 0.59) / 4, abs=1e-3)
    assert "environment" in run

    # Second run skips already labeled frames; limit restricts work on overwrite.
    second = prelabel_video(
        entry, data_dir=data_dir, annotate_config=annotate, labeler=fake, verbose=False
    )
    assert second.frames_skipped == 4
    assert second.frames_written == 0
    assert second.run_path.is_file()

    limited = prelabel_video(
        entry,
        data_dir=data_dir,
        annotate_config=annotate,
        labeler=fake,
        overwrite=True,
        limit=2,
        verbose=False,
    )
    assert limited.frames_total == 2
    assert limited.frames_written == 2


def test_sample_manifest_uses_config_paths(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=8, fps=10.0)
    config = AppConfig(
        project=ProjectConfig(data_dir=str(tmp_path / "data")),
        annotate=AnnotateConfig(sample_every_s=0.2),
    )
    from svc.annotate.sampler import sample_manifest
    from svc.schemas import VideoManifest

    manifest = VideoManifest(
        videos=[
            {
                "id": "clip",
                "path": str(video),
                "classes": ["person"],
                "lines": [{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0]}],
            }
        ]
    )
    results = sample_manifest(manifest, config)
    assert len(results) == 1
    assert results[0].video_id == "clip"
    assert (tmp_path / "data" / "frames" / "clip" / "samples.json").is_file()


def test_sample_video_validates_arguments(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=4)
    with pytest.raises(ValueError, match="sample_every_s"):
        sample_video(video, video_id="clip", data_dir=tmp_path, sample_every_s=0.0)
    with pytest.raises(ValueError, match="jpeg_quality"):
        sample_video(video, video_id="clip", data_dir=tmp_path, jpeg_quality=101)
    with pytest.raises(FileNotFoundError):
        sample_video(tmp_path / "missing.mp4", video_id="clip", data_dir=tmp_path)
