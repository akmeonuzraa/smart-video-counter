from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from svc.config import load_config, load_manifest, resolve_model_path
from svc.schemas import (
    AnchorMode,
    AnnotationObject,
    ClassCount,
    CountingMode,
    LineConfig,
    PrelabelFrame,
    PrelabelSource,
    ReviewedFrame,
    ReviewStatus,
    VideoManifest,
)

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_default_config_file_loads_with_expected_values() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")

    assert config.detector.model == "yolov8n.pt"
    assert config.detector.classes == ["person", "car"]
    assert config.counting.mode is CountingMode.UNIQUE
    assert config.counting.anchor is AnchorMode.BOTTOM_CENTER
    assert config.counting.hysteresis_px > 0
    assert config.tracker.config == "configs/bytetrack.yaml"
    assert config.benchmark.warmup_frames >= 0
    assert config.annotate.vlm_model.startswith("Qwen/")
    assert config.annotate.sample_every_s == 2.0
    assert config.annotate.coordinate_mode == "normalized_1000"
    assert config.annotate.device == "auto"
    assert config.annotate.quantization == "auto"
    assert config.annotate.max_pixels == 501760
    assert config.annotate.min_pixels == 200704
    assert config.annotate.min_pixels <= config.annotate.max_pixels


def test_annotate_config_rejects_inverted_pixel_bounds_and_bad_values() -> None:
    from svc.config import AnnotateConfig

    valid = AnnotateConfig(min_pixels=100, max_pixels=200)
    assert valid.min_pixels == 100
    with pytest.raises(ValidationError, match="min_pixels"):
        AnnotateConfig(min_pixels=300, max_pixels=200)
    with pytest.raises(ValidationError):
        AnnotateConfig(coordinate_mode="percentage")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AnnotateConfig(quantization="8bit")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AnnotateConfig(sample_every_s=0)


def test_config_rejects_unknown_keys_and_invalid_values(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"counting": {"mode": "sometimes"}}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)

    typo = tmp_path / "typo.yaml"
    typo.write_text(yaml.safe_dump({"detector": {"modle": "yolov8n.pt"}}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(typo)

    missing = tmp_path / "does-not-exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)


def test_resolve_model_path_only_rewrites_bare_names() -> None:
    assert resolve_model_path("yolov8n.pt", "models") == Path("models/yolov8n.pt")
    assert resolve_model_path("models/yolov8n.pt", "models") == Path("models/yolov8n.pt")
    assert resolve_model_path("/abs/yolov8n.pt", "models") == Path("/abs/yolov8n.pt")


def test_bytetrack_config_has_required_keys() -> None:
    data = yaml.safe_load((ROOT / "configs" / "bytetrack.yaml").read_text(encoding="utf-8"))
    assert data["tracker_type"] == "bytetrack"
    for key in (
        "track_high_thresh",
        "track_low_thresh",
        "new_track_thresh",
        "track_buffer",
        "match_thresh",
    ):
        assert key in data


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_example_manifest_loads_and_primary_line_defaults_to_first() -> None:
    manifest = load_manifest(ROOT / "data" / "manifests" / "videos.example.yaml")
    assert len(manifest.videos) == 1
    entry = manifest.get("street_01")
    assert entry.primary_line == "main"
    assert entry.primary_line_config.id == "main"
    assert entry.classes == ["person", "car"]
    assert entry.license == "CC0-1.0"
    assert entry.primary_line_config.a == pytest.approx((0.48, 0.05))
    assert entry.primary_line_config.b == pytest.approx((0.52, 0.95))


def _manifest_entry(**overrides) -> dict:
    entry = {
        "id": "clip_01",
        "path": "data/raw/clip_01.mp4",
        "classes": ["person"],
        "lines": [{"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0], "in_side": "negative"}],
    }
    entry.update(overrides)
    return entry


def test_manifest_primary_line_must_exist() -> None:
    with pytest.raises(ValidationError, match="primary_line"):
        VideoManifest.model_validate({"videos": [_manifest_entry(primary_line="other")]})

    manifest = VideoManifest.model_validate({"videos": [_manifest_entry(primary_line="")]})
    assert manifest.videos[0].primary_line == "main"


def test_manifest_rejects_duplicate_video_ids_and_line_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        VideoManifest.model_validate({"videos": [_manifest_entry(), _manifest_entry()]})

    duplicate_lines = [
        {"id": "main", "a": [0.5, 0.0], "b": [0.5, 1.0]},
        {"id": "main", "a": [0.2, 0.0], "b": [0.2, 1.0]},
    ]
    with pytest.raises(ValidationError, match="duplicate line ids"):
        VideoManifest.model_validate({"videos": [_manifest_entry(lines=duplicate_lines)]})


def test_manifest_rejects_bad_shapes_and_polygon_typos() -> None:
    with pytest.raises(ValidationError):
        VideoManifest.model_validate({"videos": []})
    # "primary_lines" is a typo for "primary_line"; extra keys are forbidden.
    with pytest.raises(ValidationError):
        VideoManifest.model_validate({"videos": [_manifest_entry(primary_lines="main")]})
    # Empty classes are not allowed.
    with pytest.raises(ValidationError):
        VideoManifest.model_validate({"videos": [_manifest_entry(classes=[])]})
    # Bad sha256.
    with pytest.raises(ValidationError):
        VideoManifest.model_validate({"videos": [_manifest_entry(sha256="not-a-hash")]})


# ---------------------------------------------------------------------------
# Geometry and annotation contracts
# ---------------------------------------------------------------------------


def test_line_config_validates_endpoints_and_in_side() -> None:
    with pytest.raises(ValidationError, match="identical endpoints"):
        LineConfig(id="x", a=(0.5, 0.5), b=(0.5, 0.5))
    with pytest.raises(ValidationError):
        LineConfig(id="x", a=(0.5, 0.0), b=(0.5, 1.2))
    with pytest.raises(ValidationError):
        LineConfig(id="x", a=(0.5, 0.0), b=(0.5, 1.0), in_side="left")  # type: ignore[arg-type]
    line = LineConfig(id="x", a=(0.5, 0.0), b=(0.5, 1.0))
    assert line.in_side == "positive"


def test_annotation_object_rejects_inverted_or_out_of_range_boxes() -> None:
    obj = AnnotationObject(label="person", bbox=(0.1, 0.2, 0.3, 0.4))
    assert obj.bbox == (0.1, 0.2, 0.3, 0.4)

    with pytest.raises(ValidationError):
        AnnotationObject(label="person", bbox=(0.3, 0.2, 0.1, 0.4))
    with pytest.raises(ValidationError):
        AnnotationObject(label="person", bbox=(0.1, 0.2, 1.1, 0.4))
    with pytest.raises(ValidationError):
        AnnotationObject(label="", bbox=(0.1, 0.2, 0.3, 0.4))


def test_annotation_round_trip_contracts() -> None:
    prelabel = PrelabelFrame(
        sample_id="clip__f000010",
        video_id="clip",
        frame_index=10,
        timestamp_s=1.0,
        image="data/frames/clip/000010.jpg",
        frame_size=(1280, 720),
        source=PrelabelSource(model="Qwen/Qwen2.5-VL-3B-Instruct", latency_s=4.2),
        parse_ok=True,
        objects=[AnnotationObject(label="car", bbox=(0.1, 0.2, 0.5, 0.6))],
        raw_response="{}",
    )
    round_trip = PrelabelFrame.model_validate_json(prelabel.model_dump_json())
    assert round_trip == prelabel

    with pytest.raises(ValidationError):
        PrelabelFrame.model_validate({**prelabel.model_dump(), "frame_size": (0, 720)})

    # New provenance fields are optional and round-trip through JSON.
    rich_source = PrelabelSource(
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        revision="deadbeef",
        device="cuda:0",
        coordinate_mode="normalized_1000",
        retries=1,
    )
    assert rich_source.retries == 1 and rich_source.coordinate_mode == "normalized_1000"
    with pytest.raises(ValidationError):
        PrelabelSource(model="m", retries=-1)
    round_tripped = PrelabelFrame.model_validate(
        {**prelabel.model_dump(), "source": rich_source.model_dump()}
    )
    assert round_tripped.source == rich_source

    reviewed = ReviewedFrame(
        sample_id="clip__f000010",
        video_id="clip",
        frame_index=10,
        reviewer="kenza",
        reviewed_at="2026-12-25T10:15:00Z",
        status=ReviewStatus.CORRECTED,
        review_seconds=12.5,
        objects=prelabel.objects,
    )
    assert ReviewedFrame.model_validate_json(reviewed.model_dump_json()) == reviewed
    assert review_status_values() == {"accepted", "corrected", "skipped"}


def review_status_values() -> set[str]:
    return {status.value for status in ReviewStatus}


def test_class_count_aliases_and_total() -> None:
    count = ClassCount(in_count=2, out_count=1)
    assert count.total == 3
    assert count.model_dump(by_alias=True) == {"in": 2, "out": 1, "total": 3}
    # Parsing back from the wire format recomputes the total.
    parsed = ClassCount.model_validate({"in": 4, "out": 0, "total": 99})
    assert parsed.total == 4
    with pytest.raises(ValidationError):
        ClassCount(in_count=-1)
