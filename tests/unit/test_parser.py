from __future__ import annotations

import pytest

from svc.annotate.parser import (
    detect_coordinate_mode,
    extract_objects_payload,
    parse_objects,
)
from svc.annotate.prompts import build_repair_prompt, build_user_prompt


def test_prompt_mentions_labels_and_schema() -> None:
    prompt = build_user_prompt(["person", "car"])
    assert "person, car" in prompt
    assert "bbox_2d" in prompt
    assert "0-1000" in prompt
    assert '{"objects": []}' in prompt
    assert "person, car" in build_repair_prompt(["person", "car"], reason="bad json")


def test_extract_objects_payload_variants() -> None:
    assert extract_objects_payload('{"objects": []}') == {"objects": []}
    fenced = (
        'Here you go:\n```json\n{"objects": [{"label": "car", "bbox_2d": [0,0,1,1]}]}\n```\nDone.'
    )
    assert extract_objects_payload(fenced)["objects"][0]["label"] == "car"
    prose = 'Result: {"objects": [{"label": "person", "bbox_2d": [1,2,3,4]}]} thanks'
    assert extract_objects_payload(prose)["objects"][0]["label"] == "person"
    top_level = '[{"label": "car", "bbox_2d": [1,2,3,4]}]'
    assert extract_objects_payload(top_level) == {
        "objects": [{"label": "car", "bbox_2d": [1, 2, 3, 4]}]
    }
    assert extract_objects_payload("not json at all") is None
    assert extract_objects_payload("") is None
    assert extract_objects_payload('{"answer": 42}') is None


def test_parse_normalized_1000_and_clamp() -> None:
    raw = (
        '{"objects": ['
        '{"label": "Person", "bbox_2d": [100, 200, 300, 800]},'
        '{"label": "car", "bbox_2d": [-50, 10, 1500, 2000]}'
        "]}"
    )
    result = parse_objects(
        raw,
        allowed_labels=["person", "car"],
        frame_size=(1280, 720),
        coordinate_mode="normalized_1000",
    )
    assert result.parse_ok
    assert result.coordinate_mode == "normalized_1000"
    assert [obj.label for obj in result.objects] == ["person", "car"]
    assert result.objects[0].bbox == pytest.approx((0.1, 0.2, 0.3, 0.8))
    assert result.objects[1].bbox == pytest.approx((0.0, 0.01, 1.0, 1.0))


def test_parse_pixel_and_normalized_float_modes() -> None:
    raw = '{"objects": [{"label": "person", "bbox": [320, 180, 640, 360]}]}'
    pixel = parse_objects(
        raw, allowed_labels=["person"], frame_size=(1280, 720), coordinate_mode="pixel"
    )
    assert pixel.parse_ok and pixel.coordinate_mode == "pixel"
    assert pixel.objects[0].bbox == pytest.approx((0.25, 0.25, 0.5, 0.5))

    raw_float = '{"objects": [{"label": "person", "bbox_2d": [0.1, 0.2, 0.4, 0.5]}]}'
    as_float = parse_objects(
        raw_float, allowed_labels=["person"], frame_size=(1280, 720), coordinate_mode="auto"
    )
    assert as_float.parse_ok and as_float.coordinate_mode == "normalized_float"
    assert as_float.objects[0].bbox == pytest.approx((0.1, 0.2, 0.4, 0.5))


def test_detect_coordinate_mode_heuristics() -> None:
    assert detect_coordinate_mode([[0.1, 0.2, 0.3, 0.4]], (1280, 720)) == "normalized_float"
    assert detect_coordinate_mode([[100, 0, 1500, 900]], (1280, 720)) == "normalized_1000"
    assert detect_coordinate_mode([[100, 0, 1200, 900]], (1280, 720)) == "pixel"
    assert detect_coordinate_mode([[100, 50, 600, 500]], (1280, 720)) == "pixel"
    assert detect_coordinate_mode([[10, 20, 30, 40]], (640, 480)) == "pixel"


def test_parse_auto_uses_pixel_when_boxes_fit_frame() -> None:
    raw = '{"objects": [{"label": "car", "bbox_2d": [100, 50, 600, 500]}]}'
    result = parse_objects(
        raw, allowed_labels=["car"], frame_size=(1280, 720), coordinate_mode="auto"
    )
    assert result.parse_ok and result.coordinate_mode == "pixel"
    assert result.objects[0].bbox == pytest.approx((100 / 1280, 50 / 720, 600 / 1280, 500 / 720))


def test_parse_empty_objects_is_valid() -> None:
    result = parse_objects('{"objects": []}', allowed_labels=["person"], frame_size=(100, 100))
    assert result.parse_ok
    assert result.objects == []
    assert not result.retryable


def test_parse_invalid_entries_are_dropped_and_flagged() -> None:
    raw = (
        '{"objects": ['
        '{"label": "person", "bbox_2d": [100, 100, 200, 300]},'
        '{"label": "bicycle", "bbox_2d": [100, 100, 200, 300]},'
        '{"label": "car", "bbox_2d": [300, 300, 200, 400]},'
        '{"label": "car", "bbox_2d": [50, 50, 50, 80]},'
        '{"label": "car", "bbox_2d": [1, 2, 3]},'
        '{"label": "car", "bbox_2d": ["1", 2, 3, 4]},'
        '"nope"'
        "]}"
    )
    result = parse_objects(
        raw,
        allowed_labels=["person", "car"],
        frame_size=(1280, 720),
        coordinate_mode="normalized_1000",
    )
    assert not result.parse_ok
    assert not result.retryable
    assert len(result.objects) == 1
    assert result.objects[0].label == "person"
    assert len(result.notes) == 6
    assert any("unknown label" in note for note in result.notes)
    assert any("inverted" in note for note in result.notes)


def test_parse_unparseable_is_retryable() -> None:
    result = parse_objects(
        "I see two people and a car.",
        allowed_labels=["person", "car"],
        frame_size=(640, 480),
    )
    assert not result.parse_ok
    assert result.retryable
    assert result.objects == []

    missing_list = parse_objects(
        '{"objects": "none"}', allowed_labels=["person"], frame_size=(640, 480)
    )
    assert not missing_list.parse_ok and missing_list.retryable


def test_parse_rejects_unknown_coordinate_mode() -> None:
    with pytest.raises(ValueError, match="unknown coordinate_mode"):
        parse_objects(
            '{"objects": []}',
            allowed_labels=["person"],
            frame_size=(640, 480),
            coordinate_mode="furlongs",  # type: ignore[arg-type]
        )
