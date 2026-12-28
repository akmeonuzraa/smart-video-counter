"""Tests for review persistence, review service, count GT, and evaluation report."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from svc.evaluation.annotation_metrics import compute_annotation_metrics
from svc.evaluation.counting_metrics import compute_counting_metrics
from svc.schemas import (
    AnnotationObject,
    ClassCount,
    CountingMode,
    CountResult,
    PrelabelFrame,
    PrelabelSource,
    ReviewStatus,
    RunInfo,
    VideoManifest,
)
from svc.validation import service, store


def _prelabel(
    video_id: str,
    frame_index: int,
    objects: list[AnnotationObject],
    *,
    parse_ok: bool = True,
) -> PrelabelFrame:
    t = frame_index / 30.0
    return PrelabelFrame(
        sample_id=f"{video_id}__f{frame_index:06d}",
        video_id=video_id,
        frame_index=frame_index,
        timestamp_s=t,
        image=f"data/frames/{video_id}/{frame_index:06d}.jpg",
        frame_size=(1280, 720),
        source=PrelabelSource(model="fake/vlm", revision="abc", latency_s=0.5),
        parse_ok=parse_ok,
        objects=objects,
        raw_response='{"objects": []}',
    )


def _write_prelabel(data_dir: Path, frame: PrelabelFrame) -> None:
    path = store.prelabels_dir(data_dir, frame.video_id) / f"{frame.frame_index:06d}.json"
    store.atomic_write_text(path, frame.model_dump_json(indent=2) + "\n")


def _obj(label: str, bbox: tuple[float, float, float, float]) -> AnnotationObject:
    return AnnotationObject(label=label, bbox=bbox)


ENTRY_A = {
    "id": "clip_a",
    "path": "data/raw/clip_a.mp4",
    "classes": ["person", "car"],
    "primary_line": "main",
    "lines": [{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0], "in_side": "negative"}],
}
ENTRY_B = {
    "id": "clip_b",
    "path": "data/raw/clip_b.mp4",
    "classes": ["person"],
    "lines": [{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0]}],
}
ENTRY_C = {
    "id": "clip_c",
    "path": "data/raw/clip_c.mp4",
    "classes": ["person"],
    "lines": [{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0]}],
}


def test_review_service_accept_correct_skip_and_raw_immutability(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    pre = _prelabel("clip_a", 0, [_obj("person", (0.1, 0.1, 0.3, 0.5))])
    _write_prelabel(data_dir, pre)
    raw_path = store.prelabels_dir(data_dir, "clip_a") / "000000.json"
    raw_before = raw_path.read_bytes()

    # accepted requires identical boxes.
    with pytest.raises(ValueError, match="identical"):
        service.save_review(
            data_dir,
            pre,
            objects=[_obj("person", (0.2, 0.1, 0.4, 0.5))],
            reviewer="tester",
            status=ReviewStatus.ACCEPTED,
            review_seconds=1.0,
        )
    saved = service.save_review(
        data_dir,
        pre,
        objects=[_obj("person", (0.1, 0.1, 0.3, 0.5))],
        reviewer="tester",
        status="accepted",
        review_seconds=12.5,
    )
    assert saved.status is ReviewStatus.ACCEPTED
    assert saved.reviewer == "tester"
    assert store.load_reviewed(data_dir, "clip_a", 0) == saved

    # Inferred decision: moved box -> corrected.
    corrected = service.save_review_decision(
        data_dir,
        pre,
        objects=[_obj("person", (0.12, 0.1, 0.32, 0.5))],
        reviewer="tester",
        review_seconds=8.0,
    )
    assert corrected.status is ReviewStatus.CORRECTED
    # corrected may be empty (truly empty frame).
    empty = service.save_review_decision(
        data_dir, pre, objects=[], reviewer="tester", review_seconds=2.0
    )
    assert empty.status is ReviewStatus.CORRECTED and empty.objects == []

    skipped = service.save_skip(data_dir, pre, reviewer="tester", review_seconds=1.5)
    assert skipped.status is ReviewStatus.SKIPPED and skipped.objects == []

    assert raw_path.read_bytes() == raw_before  # pre-labels are never modified
    assert store.list_reviewed(data_dir, "clip_a") == [skipped]

    with pytest.raises(ValueError, match="reviewer"):
        service.save_skip(data_dir, pre, reviewer="  ", review_seconds=0.0)
    with pytest.raises(ValueError, match="review_seconds"):
        service.save_skip(data_dir, pre, reviewer="tester", review_seconds=-1.0)


def test_review_from_sample_without_prelabel_cannot_be_accepted(tmp_path: Path) -> None:
    from svc.schemas import SampledFrame

    data_dir = tmp_path / "data"
    sample = SampledFrame(
        sample_id="clip_a__f000060",
        video_id="clip_a",
        frame_index=60,
        timestamp_s=2.0,
        image="data/frames/clip_a/000060.jpg",
        frame_size=(1280, 720),
    )
    boxes = [_obj("person", (0.1, 0.1, 0.3, 0.5))]
    with pytest.raises(ValueError, match="pre-label"):
        service.save_review(
            data_dir,
            sample,
            objects=boxes,
            reviewer="tester",
            status=ReviewStatus.ACCEPTED,
            review_seconds=1.0,
        )
    saved = service.save_review_decision(
        data_dir, sample, objects=boxes, reviewer="tester", review_seconds=4.0
    )
    assert saved.status is ReviewStatus.CORRECTED
    progress = service.review_progress(data_dir, "clip_a", frames=[sample])
    assert (progress.total, progress.corrected, progress.pending) == (1, 1, 0)


def test_review_progress_counts_statuses(tmp_path: Path) -> None:
    from svc.schemas import ReviewedFrame

    data_dir = tmp_path / "data"
    for index in (0, 60, 120, 180):
        _write_prelabel(
            data_dir, _prelabel("clip_a", index, [_obj("person", (0.1, 0.1, 0.2, 0.2))])
        )
    for index, status, seconds in (
        (0, ReviewStatus.ACCEPTED, 5.0),
        (60, ReviewStatus.CORRECTED, 6.0),
        (120, ReviewStatus.SKIPPED, 1.0),
    ):
        store.save_reviewed(
            data_dir,
            ReviewedFrame(
                sample_id=f"clip_a__f{index:06d}",
                video_id="clip_a",
                frame_index=index,
                reviewer="t",
                reviewed_at=datetime.now(UTC),
                status=status,
                review_seconds=seconds,
                objects=[],
            ),
        )
    progress = service.review_progress(data_dir, "clip_a")
    assert (progress.total, progress.accepted, progress.corrected, progress.skipped) == (4, 1, 1, 1)
    assert progress.pending == 1 and progress.pending_frames == [180]
    assert progress.completed == 3 and progress.reviewed == 2
    assert progress.completion_rate == pytest.approx(0.75)
    assert progress.acceptance_rate == pytest.approx(0.5)


def test_objects_equal_ignores_order(tmp_path: Path) -> None:
    first = [_obj("person", (0.1, 0.1, 0.2, 0.2)), _obj("car", (0.5, 0.5, 0.7, 0.7))]
    second = list(reversed(first))
    assert service.objects_equal(first, second)
    assert not service.objects_equal(first, second[:1])
    assert service.status_for_objects(first, second) is ReviewStatus.ACCEPTED


def test_count_ground_truth_validation_and_persistence(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest = VideoManifest(videos=[ENTRY_A])
    entry = manifest.get("clip_a")

    gt = service.save_count_ground_truth(
        data_dir,
        video_id="clip_a",
        counts={
            "main": {
                "person": {"in": 2, "out": 1},
                "car": {"in": 1, "out": 0, "total": 1},
            }
        },
        reviewer="tester",
        notes=" Looks good. ",
        entry=entry,
    )
    assert gt.verified_by == "tester" and gt.notes == "Looks good."
    assert gt.counts["main"]["person"].total == 3
    loaded = store.load_count_ground_truth(data_dir, "clip_a")
    assert loaded == gt
    payload = store.count_gt_path(data_dir, "clip_a").read_text(encoding="utf-8")
    assert '"in": 2' in payload and '"total": 3' in payload

    with pytest.raises(ValueError, match="total 3"):
        service.save_count_ground_truth(
            data_dir,
            video_id="clip_a",
            counts={"main": {"person": {"in": 1, "out": 1, "total": 3}}},
            reviewer="tester",
        )
    with pytest.raises(ValueError, match="unknown line"):
        service.save_count_ground_truth(
            data_dir,
            video_id="clip_a",
            counts={"other": {"person": {"in": 1, "out": 0}}},
            reviewer="tester",
            entry=entry,
        )
    with pytest.raises(ValueError, match="unknown classes"):
        service.save_count_ground_truth(
            data_dir,
            video_id="clip_a",
            counts={"main": {"bicycle": {"in": 1, "out": 0}}},
            reviewer="tester",
            entry=entry,
        )
    with pytest.raises(ValueError, match="reviewer"):
        service.save_count_ground_truth(
            data_dir, video_id="clip_a", counts={"main": {}}, reviewer=""
        )
    with pytest.raises(ValueError, match="at least one line"):
        service.save_count_ground_truth(data_dir, video_id="clip_a", counts={}, reviewer="t")


def _write_count_result(data_dir: Path, video_id: str, counts: dict, mode: str = "unique") -> None:
    result = CountResult(
        video_id=video_id,
        mode=CountingMode(mode),
        counts=counts,
        run=RunInfo(model="yolov8n.pt"),
    )
    path = store.outputs_dir(data_dir, video_id) / "counts.json"
    store.atomic_write_text(path, result.model_dump_json(indent=2, by_alias=True) + "\n")


def _counts(**per_label: tuple[int, int]):
    return {
        "main": {
            label: ClassCount(in_count=in_count, out_count=out_count)
            for label, (in_count, out_count) in per_label.items()
        }
    }


def test_counting_metrics_errors_zero_gt_and_missing(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest = VideoManifest(videos=[ENTRY_A, ENTRY_B, ENTRY_C])
    service.save_count_ground_truth(
        data_dir,
        video_id="clip_a",
        counts={"main": {"person": {"in": 2, "out": 1}, "car": {"in": 1, "out": 0}}},
        reviewer="t",
    )
    service.save_count_ground_truth(
        data_dir,
        video_id="clip_b",
        counts={"main": {"person": {"in": 0, "out": 0}}},
        reviewer="t",
        notes="truly empty",
    )
    service.save_count_ground_truth(
        data_dir, video_id="clip_c", counts={"main": {"person": {"in": 5, "out": 0}}}, reviewer="t"
    )
    _write_count_result(data_dir, "clip_a", _counts(person=(2, 1), car=(1, 0)))
    _write_count_result(data_dir, "clip_b", _counts(person=(1, 0)))  # one false positive
    _write_count_result(data_dir, "clip_extra", _counts(person=(0, 0)))  # prediction without GT

    metrics = compute_counting_metrics(data_dir, manifest=manifest)
    rows = {(row["video_id"], row["label"]): row for row in metrics["pairs"]}
    assert set(rows) == {("clip_a", "person"), ("clip_a", "car"), ("clip_b", "person")}
    assert rows[("clip_a", "person")]["pred_total"] == 3
    assert rows[("clip_a", "person")]["gt_total"] == 3
    assert rows[("clip_a", "person")]["abs_error"] == 0
    assert rows[("clip_a", "person")]["direction_exact_match"] is True
    assert rows[("clip_b", "person")]["signed_error"] == 1
    assert rows[("clip_b", "person")]["relative_error"] is None  # zero GT: never divide
    assert rows[("clip_b", "person")]["direction_exact_match"] is False

    overall = metrics["overall"]
    assert overall["pairs"] == 3
    assert overall["mae"] == pytest.approx(1 / 3)
    assert overall["wape"] == pytest.approx(1 / 4, abs=1e-12)  # 1 / (3 + 1 + 0)
    assert overall["exact_match_rate"] == pytest.approx(2 / 3)
    assert overall["within_1_rate"] == 1.0
    assert overall["direction_exact_match_rate"] == pytest.approx(2 / 3)
    assert metrics["missing"]["predictions"] == ["clip_c"]
    assert "clip_extra" in metrics["missing"]["ground_truth"]


def test_annotation_metrics_matching_effort_and_skip(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    p1 = (0.1, 0.1, 0.3, 0.5)
    c1 = (0.5, 0.5, 0.8, 0.9)
    p2 = (0.6, 0.6, 0.8, 0.9)

    frame0 = _prelabel("clip_a", 0, [_obj("person", p1), _obj("car", c1)])
    frame60 = _prelabel("clip_a", 60, [_obj("person", p1), _obj("car", c1)])
    frame120 = _prelabel("clip_a", 120, [_obj("person", p1)], parse_ok=False)
    for frame in (frame0, frame60, frame120):
        _write_prelabel(data_dir, frame)

    service.save_review_decision(
        data_dir, frame0, objects=frame0.objects, reviewer="t", review_seconds=10.0
    )
    # frame60: person matches, car is an FP, second person is an FN.
    service.save_review_decision(
        data_dir,
        frame60,
        objects=[_obj("person", p1), _obj("person", p2)],
        reviewer="t",
        review_seconds=20.0,
    )
    service.save_skip(data_dir, frame120, reviewer="t", review_seconds=5.0)

    metrics = compute_annotation_metrics(
        data_dir, video_ids=["clip_a"], classes=["person", "car"], iou_threshold=0.5
    )
    assert metrics["frames"] == {
        "prelabels_total": 3,
        "prelabel_parse_failures": 1,
        "reviewed_total": 3,
        "evaluated": 2,
        "skipped": 1,
        "missing_prelabel": 0,
    }
    person = metrics["per_class"]["person"]
    car = metrics["per_class"]["car"]
    assert (person["tp"], person["fp"], person["fn"]) == (2, 0, 1)
    assert person["precision"] == 1.0
    assert person["recall"] == pytest.approx(2 / 3)
    assert person["f1"] == pytest.approx(0.8)
    assert person["count_mae"] == pytest.approx(0.5)
    assert (car["tp"], car["fp"], car["fn"]) == (1, 1, 0)
    assert car["precision"] == pytest.approx(0.5) and car["recall"] == 1.0
    assert car["count_mae"] == pytest.approx(0.5)

    overall = metrics["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (3, 1, 1)
    assert overall["precision"] == pytest.approx(0.75)
    assert overall["recall"] == pytest.approx(0.75)
    assert overall["f1"] == pytest.approx(0.75)
    assert overall["count_mae"] == 0.0  # |2-2| and |2-2| overall box counts
    assert overall["mean_matched_iou"] == pytest.approx(1.0)

    effort = metrics["human_effort"]
    assert effort["accepted_frames"] == 1 and effort["corrected_frames"] == 1
    assert effort["skipped_frames"] == 1
    assert effort["acceptance_rate"] == pytest.approx(0.5)
    assert effort["correction_rate"] == pytest.approx(0.5)
    assert effort["median_review_seconds"] == pytest.approx(10.0)
    assert effort["mean_review_seconds"] == pytest.approx(35.0 / 3.0)
    assert metrics["per_video"]["clip_a"]["skipped"] == 1


def test_report_bundle_writes_metrics_markdown_and_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from svc.config import AppConfig, ProjectConfig
    from svc.evaluation.report import evaluate_and_report

    data_dir = tmp_path / "data"
    manifest = VideoManifest(videos=[ENTRY_A])
    service.save_count_ground_truth(
        data_dir,
        video_id="clip_a",
        counts={"main": {"person": {"in": 2, "out": 1}, "car": {"in": 1, "out": 0}}},
        reviewer="t",
    )
    _write_count_result(data_dir, "clip_a", _counts(person=(2, 1), car=(1, 0)))
    frame = _prelabel("clip_a", 0, [_obj("person", (0.1, 0.1, 0.3, 0.5))])
    _write_prelabel(data_dir, frame)
    service.save_review_decision(
        data_dir, frame, objects=frame.objects, reviewer="t", review_seconds=9.0
    )
    # Minimal timings for the latency figure and CSV.
    timing_path = store.outputs_dir(data_dir, "clip_a") / "timings.csv"
    store.atomic_write_text(
        timing_path,
        "frame_index,decode_ms,track_ms,count_ms,pipeline_ms,overlay_ms,total_ms,events\n"
        "0,1.0,50.0,0.5,50.5,4.0,55.5,0\n"
        "1,1.0,40.0,0.5,40.5,4.0,45.5,1\n",
    )
    counts_path = store.outputs_dir(data_dir, "clip_a") / "counts.json"
    payload = counts_path.read_text(encoding="utf-8")
    # Add warmup metadata and environment so the report exercises those branches.
    import json

    counts = json.loads(payload)
    counts["run"]["speed"] = {
        "frames_total": 2,
        "frames_measured": 1,
        "warmup_frames_excluded": 1,
        "stages": {
            "pipeline_ms": {
                "frames": 1,
                "mean_ms": 50.5,
                "p50_ms": 50.5,
                "p95_ms": 50.5,
                "fps": 19.8,
            }
        },
    }
    counts["run"]["environment"] = {
        "platform": "TestOS",
        "python": "3.12",
        "cpu_count": 4,
        "packages": {"torch": "2.0"},
        "gpu": None,
        "cuda": None,
        "torch_device": "cpu",
    }
    counts["run"]["frames_processed"] = 2
    counts_path.write_text(json.dumps(counts), encoding="utf-8")

    config = AppConfig(
        project=ProjectConfig(data_dir=str(data_dir), reports_dir=str(tmp_path / "reports"))
    )
    result = evaluate_and_report(config, manifest=manifest)
    assert result.metrics_path == tmp_path / "reports" / "metrics.json"
    assert result.report_path.is_file()
    assert result.metrics_path.is_file()
    assert result.timings_path is not None and result.timings_path.is_file()
    assert set(result.figure_paths) == {
        "counting_error.png",
        "annotation_quality.png",
        "latency_histogram.png",
    }
    for path in result.figure_paths.values():
        assert path.is_file() and path.stat().st_size > 0

    metrics_json = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert "_latency_samples" not in metrics_json
    assert metrics_json["counting"]["overall"]["wape"] == 0.0
    assert metrics_json["annotation"]["overall"]["f1"] == 1.0
    assert metrics_json["speed"]["aggregate"]["frames_measured"] == 1
    assert metrics_json["speed"]["aggregate"]["stages"]["pipeline_ms"]["mean_ms"] == pytest.approx(
        40.5
    )

    report = result.report_path.read_text(encoding="utf-8")
    assert "# Smart Video Counter" in report
    assert "## Counting error" in report
    assert "## Annotation quality" in report
    assert "## Speed" in report
    assert "TestOS" in report
    assert "figures/counting_error.png" in report
    assert "clip_a" in report
    assert "n/a" in report  # missing VLM run section value
    # Combined timings include per-clip rows.
    combined = result.timings_path.read_text(encoding="utf-8").splitlines()
    assert combined[0].startswith("video_id,frame_index")
    assert len(combined) == 3 and combined[1].startswith("clip_a,0,")


def test_report_bundle_handles_empty_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from svc.config import AppConfig, ProjectConfig
    from svc.evaluation.report import evaluate_and_report

    config = AppConfig(
        project=ProjectConfig(
            data_dir=str(tmp_path / "data"), reports_dir=str(tmp_path / "reports")
        )
    )
    result = evaluate_and_report(config, manifest=VideoManifest(videos=[ENTRY_A]))
    report = result.report_path.read_text(encoding="utf-8")
    assert "No clip has both verified count ground truth" in report
    assert "No reviewed frames yet" in report
    assert "No timing artifacts found" in report
    assert result.figure_paths == {}
    assert result.timings_path is None
    metrics_json = result.metrics_path.read_text(encoding="utf-8")
    assert '"wape": null' in metrics_json


def test_gt_preview_requires_video_and_creates_browser_playable_file(tmp_path: Path) -> None:
    """Integration-style check of the prediction-free count GT preview."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("imageio_ffmpeg")

    video = tmp_path / "raw.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    assert writer.isOpened()
    try:
        for _ in range(6):
            writer.write(np.full((120, 160, 3), 60, dtype=np.uint8))
    finally:
        writer.release()
    entry = VideoManifest(videos=[ENTRY_A]).get("clip_a").model_copy(update={"path": str(video)})
    data_dir = tmp_path / "data"
    preview = service.ensure_gt_preview(entry, data_dir=data_dir)
    assert preview == data_dir / "outputs" / "gt_preview" / "clip_a_line.mp4"
    assert preview.is_file() and preview.stat().st_size > 0
    capture = cv2.VideoCapture(str(preview))
    try:
        assert capture.isOpened()
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            assert frame.shape == (120, 160, 3)
            frames += 1
        assert frames == 6
    finally:
        capture.release()
    # Second call reuses the cached file.
    same = service.ensure_gt_preview(entry, data_dir=data_dir)
    assert same == preview
