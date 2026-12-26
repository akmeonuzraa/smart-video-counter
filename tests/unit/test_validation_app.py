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
)
from svc.validation.streamlit_app import (
    frame_seed_objects,
    image_data_uri,
    next_pending_frame,
    parse_editor_value,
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
