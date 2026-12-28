"""Unit tests for Streamlit validation app helpers and a headless app smoke test."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from svc.schemas import (
    AnnotationObject,
    PrelabelFrame,
    PrelabelSource,
    ReviewedFrame,
    ReviewStatus,
    SampledFrame,
    SampleIndex,
)
from svc.validation.streamlit_app import (
    auto_seed_objects,
    detection_summary,
    frame_seed_objects,
    image_data_uri,
    next_pending_frame,
    parse_editor_value,
    sampled_frame_entries,
)

ROOT = Path(__file__).resolve().parents[2]


def _obj(label: str, bbox: tuple[float, float, float, float]) -> AnnotationObject:
    return AnnotationObject(label=label, bbox=bbox)


def _prelabel(objects: list[AnnotationObject]) -> PrelabelFrame:
    return PrelabelFrame(
        sample_id="clip__f000000",
        video_id="clip",
        frame_index=0,
        timestamp_s=0.0,
        image="data/frames/clip/000000.jpg",
        frame_size=(1280, 720),
        source=PrelabelSource(model="fake/vlm"),
        objects=objects,
        raw_response="{}",
    )


def _reviewed(status: ReviewStatus, objects: list[AnnotationObject]) -> ReviewedFrame:
    return ReviewedFrame(
        sample_id="clip__f000000",
        video_id="clip",
        frame_index=0,
        reviewer="t",
        reviewed_at=datetime.now(UTC),
        status=status,
        review_seconds=1.0,
        objects=objects,
    )


def test_frame_seed_objects_prefers_reviewed_except_when_reset_or_skipped() -> None:
    pre = [_obj("person", (0.1, 0.1, 0.2, 0.3))]
    edited = [_obj("person", (0.15, 0.1, 0.25, 0.3))]
    prelabel = _prelabel(pre)
    assert frame_seed_objects(prelabel, None) == pre
    assert frame_seed_objects(prelabel, _reviewed(ReviewStatus.CORRECTED, edited)) == edited
    assert frame_seed_objects(prelabel, _reviewed(ReviewStatus.ACCEPTED, pre)) == pre
    assert frame_seed_objects(prelabel, _reviewed(ReviewStatus.SKIPPED, [])) == pre
    assert (
        frame_seed_objects(
            prelabel, _reviewed(ReviewStatus.CORRECTED, edited), reset_to_prelabel=True
        )
        == pre
    )


def test_frame_seed_objects_without_prelabel_returns_saved_or_empty() -> None:
    detected = [_obj("car", (0.2, 0.2, 0.4, 0.4))]
    assert frame_seed_objects(None, None) == []
    assert frame_seed_objects(None, _reviewed(ReviewStatus.CORRECTED, detected)) == detected
    assert frame_seed_objects(None, _reviewed(ReviewStatus.SKIPPED, detected)) == []


def test_auto_seed_objects_and_detection_summary() -> None:
    reference = [_obj("person", (0.1, 0.1, 0.2, 0.3))]
    detected = [_obj("person", (0.1, 0.1, 0.2, 0.3)), _obj("car", (0.4, 0.4, 0.6, 0.7))]
    assert auto_seed_objects(detected, reference) == detected
    assert auto_seed_objects(detected, reference, use_prelabel=True) == reference
    assert auto_seed_objects(None, reference) == reference
    assert detection_summary(detected, ["person", "car"]) == "1 person · 1 car"


def test_sampled_frame_entries_pairs_all_samples_with_optional_prelabels(tmp_path: Path) -> None:
    from svc.validation import store

    data_dir = tmp_path / "data"
    index = SampleIndex(
        schema_version=1,
        video_id="clip",
        sample_every_s=2.0,
        frames=[
            SampledFrame(
                sample_id="clip__f000000",
                video_id="clip",
                frame_index=0,
                timestamp_s=0.0,
                image="data/frames/clip/000000.jpg",
                frame_size=(1280, 720),
            ),
            SampledFrame(
                sample_id="clip__f000060",
                video_id="clip",
                frame_index=60,
                timestamp_s=2.0,
                image="data/frames/clip/000060.jpg",
                frame_size=(1280, 720),
            ),
        ],
    )
    (data_dir / "frames" / "clip").mkdir(parents=True)
    (data_dir / "frames" / "clip" / "samples.json").write_text(
        index.model_dump_json(indent=2), encoding="utf-8"
    )
    pre = _prelabel([_obj("person", (0.1, 0.1, 0.2, 0.3))])
    (store.prelabels_dir(data_dir, "clip")).mkdir(parents=True)
    (store.prelabels_dir(data_dir, "clip") / "000000.json").write_text(
        pre.model_dump_json(indent=2), encoding="utf-8"
    )
    assert store.discovered_sample_video_ids(data_dir) == ["clip"]

    entries = sampled_frame_entries(data_dir, "clip", [pre])
    assert [sample.frame_index for sample, _ in entries] == [0, 60]
    assert entries[0][1] == pre
    assert entries[1][1] is None


def test_parse_editor_value_accepts_matching_nonce_and_rejects_stale_or_invalid() -> None:
    fallback = [_obj("car", (0.2, 0.2, 0.4, 0.4))]
    state = {
        "nonce": "clip__f000000::0",
        "boxes": [
            {"id": 1, "label": "person", "bbox": [0.1, 0.1, 0.3, 0.5]},
            {"id": 2, "label": "car", "bbox": [0.5, 0.5, 0.8, 0.9]},
        ],
        "selected_id": 1,
        "version": 3,
    }
    result = parse_editor_value(state, nonce="clip__f000000::0", fallback=fallback)
    assert result.from_editor and result.error is None
    assert [obj.label for obj in result.objects] == ["person", "car"]
    assert result.objects[0].bbox == pytest.approx((0.1, 0.1, 0.3, 0.5))

    # Default (None) before the component has rendered.
    untouched = parse_editor_value(None, nonce="clip__f000000::0", fallback=fallback)
    assert not untouched.from_editor and untouched.objects == fallback

    # Stale callback from the previously displayed sample.
    stale = parse_editor_value(state, nonce="clip__f000000::1", fallback=fallback)
    assert not stale.from_editor and stale.objects == fallback

    # Inverted / out-of-range boxes are rejected, not silently clamped.
    bad = {
        "nonce": "n",
        "boxes": [{"id": 1, "label": "person", "bbox": [0.4, 0.1, 0.2, 0.5]}],
    }
    rejected = parse_editor_value(bad, nonce="n", fallback=fallback)
    assert not rejected.from_editor and rejected.error is not None
    assert rejected.objects == fallback

    malformed = parse_editor_value({"nonce": "n", "boxes": ["oops"]}, nonce="n", fallback=fallback)
    assert not malformed.from_editor and malformed.objects == fallback


def test_next_pending_frame_orders_and_wraps() -> None:
    assert next_pending_frame(0, [60, 120, 180]) == 60
    assert next_pending_frame(60, [0, 120, 180]) == 120
    assert next_pending_frame(180, [0, 120]) == 0
    assert next_pending_frame(0, []) is None
    assert next_pending_frame(0, [0]) == 0


def test_image_data_uri_handles_missing_and_existing(tmp_path: Path) -> None:
    assert image_data_uri(tmp_path / "missing.jpg") is None
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    uri = image_data_uri(frame)
    assert uri is not None and uri.startswith("data:image/jpeg;base64,")


def test_streamlit_app_runs_headless_without_exceptions(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    # Point the app at an empty data dir so the test only exercises the UI shell.
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("SVC_CONFIG", str(ROOT / "configs" / "default.yaml"))
    monkeypatch.setenv("SVC_MANIFEST", str(ROOT / "data" / "manifests" / "videos.yaml"))
    app = AppTest.from_file(str(ROOT / "apps" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert any("Smart Video Counter" in title.value for title in app.title)
    # The count tab should render manifest clips with number inputs.
    labels = [widget.label for widget in app.number_input]
    assert labels.count("IN") >= 1 and labels.count("OUT") >= 1


def test_frame_tab_automatically_detects_people_and_cars_on_open(
    tmp_path: Path, monkeypatch
) -> None:
    import yaml
    from streamlit.testing.v1 import AppTest

    import svc.validation.streamlit_app as ui

    monkeypatch.chdir(ROOT)
    data_dir = tmp_path / "data"
    video_id = "pedestrians_summer_street"
    frames_dir = data_dir / "frames" / video_id
    frames_dir.mkdir(parents=True)
    (frames_dir / "000000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    index = SampleIndex(
        schema_version=1,
        video_id=video_id,
        sample_every_s=2.0,
        frames=[
            SampledFrame(
                sample_id=f"{video_id}__f000000",
                video_id=video_id,
                frame_index=0,
                timestamp_s=0.0,
                image=f"data/frames/{video_id}/000000.jpg",
                frame_size=(1280, 720),
            )
        ],
    )
    (frames_dir / "samples.json").write_text(index.model_dump_json(indent=2), encoding="utf-8")
    config_data = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    config_data["project"]["data_dir"] = str(data_dir)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_data), encoding="utf-8")

    calls: list[str] = []

    def fake_detect(image_path, classes, config):
        calls.append(str(image_path))
        return [_obj("person", (0.1, 0.1, 0.2, 0.4)), _obj("car", (0.5, 0.5, 0.8, 0.9))]

    monkeypatch.setattr(ui, "detect_frame", fake_detect)
    monkeypatch.setenv("SVC_CONFIG", str(config_path))
    monkeypatch.setenv("SVC_MANIFEST", str(ROOT / "data" / "manifests" / "videos.yaml"))

    app = AppTest.from_file(str(ROOT / "apps" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert len(calls) == 1
    assert any(
        "Automatically detected on this frame: 1 person · 1 car" in item.value
        for item in app.success
    )
    # Opening another frame or rerunning is cached; no second automatic call.
    app.run()
    assert len(calls) == 1
