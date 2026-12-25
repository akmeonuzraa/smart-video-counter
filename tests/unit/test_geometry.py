from __future__ import annotations

import pytest

from svc.counting.geometry import (
    PixelLine,
    anchor_point,
    line_to_pixels,
    to_normalized,
    to_pixels,
)
from svc.schemas import AnchorMode, LineConfig


def test_signed_distance_and_side_sign_for_vertical_line() -> None:
    line = PixelLine(line_id="x", a=(100.0, 0.0), b=(100.0, 200.0))
    # Left of the downward A->B vector is positive; right is negative.
    assert line.signed_distance((70.0, 50.0)) == pytest.approx(30.0)
    assert line.signed_distance((104.0, 150.0)) == pytest.approx(-4.0)
    assert line.signed_distance((100.0, 150.0)) == pytest.approx(0.0)
    # Distance is independent of where along the line we project.
    assert line.signed_distance((70.0, 199.0)) == pytest.approx(30.0)


def test_projection_parameter_identifies_segment_bounds() -> None:
    line = PixelLine(line_id="x", a=(100.0, 20.0), b=(100.0, 80.0))
    assert line.projection_t((100.0, 20.0)) == pytest.approx(0.0)
    assert line.projection_t((100.0, 50.0)) == pytest.approx(0.5)
    assert line.projection_t((100.0, 80.0)) == pytest.approx(1.0)
    assert line.projection_t((100.0, 150.0)) > 1.0
    assert line.projection_t((100.0, 0.0)) < 0.0


def test_zero_crossing_interpolates_between_opposite_sides() -> None:
    line = PixelLine(line_id="x", a=(100.0, 0.0), b=(100.0, 200.0))
    crossing = line.zero_crossing((96.0, 150.0), (104.0, 150.0))
    assert crossing is not None
    point, t = crossing
    assert point == pytest.approx((100.0, 150.0))
    assert t == pytest.approx(0.75)


def test_zero_crossing_returns_none_when_same_side_or_on_line() -> None:
    line = PixelLine(line_id="x", a=(100.0, 0.0), b=(100.0, 200.0))
    assert line.zero_crossing((80.0, 150.0), (90.0, 150.0)) is None
    assert line.zero_crossing((110.0, 150.0), (120.0, 150.0)) is None
    both_on_line = line.zero_crossing((100.0, 10.0), (100.0, 20.0))
    assert both_on_line is None


def test_zero_crossing_handles_endpoint_exactly_on_line() -> None:
    line = PixelLine(line_id="x", a=(100.0, 0.0), b=(100.0, 200.0))
    crossing = line.zero_crossing((100.0, 150.0), (120.0, 150.0))
    assert crossing is not None
    point, t = crossing
    assert point == pytest.approx((100.0, 150.0))
    assert t == pytest.approx(0.75)


def test_line_to_pixels_and_in_side_conversion() -> None:
    cfg = LineConfig(id="gate", a=(0.48, 0.05), b=(0.52, 0.95), in_side="negative")
    line = line_to_pixels(cfg, (1920, 1080))
    assert line.line_id == "gate"
    assert line.a == pytest.approx((0.48 * 1920, 0.05 * 1080))
    assert line.b == pytest.approx((0.52 * 1920, 0.95 * 1080))
    assert line.in_side == -1

    positive = line_to_pixels(
        LineConfig(id="gate", a=(0.48, 0.05), b=(0.52, 0.95), in_side="positive"), (1920, 1080)
    )
    assert positive.in_side == 1


@pytest.mark.parametrize(
    ("bbox", "mode", "expected"),
    [
        ((10.0, 20.0, 30.0, 80.0), AnchorMode.BOTTOM_CENTER, (20.0, 80.0)),
        ((10.0, 20.0, 30.0, 80.0), AnchorMode.CENTER, (20.0, 50.0)),
        ((10.0, 20.0, 30.0, 80.0), "bottom_center", (20.0, 80.0)),
        ((10.0, 20.0, 30.0, 80.0), "center", (20.0, 50.0)),
    ],
)
def test_anchor_point_modes(bbox, mode, expected) -> None:
    assert anchor_point(bbox, mode) == pytest.approx(expected)


def test_pixel_normalized_round_trip() -> None:
    frame = (1280, 720)
    point = (0.25, 0.75)
    pixels = to_pixels(point, frame)
    assert pixels == pytest.approx((320.0, 540.0))
    assert to_normalized(pixels, frame) == pytest.approx(point)


def test_pixel_line_rejects_degenerate_inputs() -> None:
    with pytest.raises(ValueError):
        PixelLine(line_id="bad", a=(1.0, 1.0), b=(1.0, 1.0))
    with pytest.raises(ValueError):
        PixelLine(line_id="bad", a=(1.0, 1.0), b=(2.0, 2.0), in_side=0)
