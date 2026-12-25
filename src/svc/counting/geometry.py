"""Pure geometry helpers for line-crossing counts.

All functions here are ML-free and operate on plain floats/tuples so they are cheap
to unit test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from svc.schemas import AnchorMode, LineConfig

Point = tuple[float, float]
BBox = tuple[float, float, float, float]
FrameSize = tuple[int, int]


@dataclass(frozen=True)
class PixelLine:
    """A counting line in pixel coordinates.

    ``in_side`` is ``+1`` when landing on the positive (left) side of the ``A -> B``
    vector means "in", and ``-1`` when the negative side means "in".
    """

    line_id: str
    a: Point
    b: Point
    in_side: int = 1

    def __post_init__(self) -> None:
        if self.in_side not in (-1, 1):
            raise ValueError("in_side must be +1 or -1")
        if self.length <= 0.0:
            raise ValueError(f"line {self.line_id!r} has zero length")

    @property
    def delta(self) -> Point:
        return (self.b[0] - self.a[0], self.b[1] - self.a[1])

    @property
    def length(self) -> float:
        dx, dy = self.delta
        return math.hypot(dx, dy)

    @property
    def left_normal(self) -> Point:
        """Unit normal pointing to the positive (left) side of A -> B."""
        dx, dy = self.delta
        length = self.length
        return (-dy / length, dx / length)

    def signed_distance(self, point: Point) -> float:
        """Signed perpendicular distance (pixels) from the infinite line.

        Positive values are on the left side of the ``A -> B`` vector.
        """
        dx, dy = self.delta
        px, py = point[0] - self.a[0], point[1] - self.a[1]
        return (dx * py - dy * px) / self.length

    def projection_t(self, point: Point) -> float:
        """Projection parameter along A -> B: 0 at A, 1 at B, outside [0, 1] off-segment."""
        dx, dy = self.delta
        px, py = point[0] - self.a[0], point[1] - self.a[1]
        return (px * dx + py * dy) / (dx * dx + dy * dy)

    def zero_crossing(self, p0: Point, p1: Point) -> tuple[Point, float] | None:
        """Interpolate where segment ``p0 -> p1`` crosses the infinite line.

        Returns ``(crossing_point, t)`` where ``t`` is the line projection parameter,
        or ``None`` when the endpoints are on the same side (or both on the line).
        """
        s0 = self.signed_distance(p0)
        s1 = self.signed_distance(p1)
        if (s0 > 0.0 and s1 > 0.0) or (s0 < 0.0 and s1 < 0.0) or (s0 == 0.0 and s1 == 0.0):
            return None
        denominator = s0 - s1
        if denominator == 0.0:
            return None
        alpha = min(1.0, max(0.0, s0 / denominator))
        point = (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))
        return point, self.projection_t(point)


def line_to_pixels(line: LineConfig, frame_size: FrameSize) -> PixelLine:
    """Convert a normalized manifest line to pixel coordinates for a frame size."""
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("frame_size must contain positive width and height")
    a = (line.a[0] * width, line.a[1] * height)
    b = (line.b[0] * width, line.b[1] * height)
    in_side = 1 if line.in_side == "positive" else -1
    return PixelLine(line_id=line.id, a=a, b=b, in_side=in_side)


def to_pixels(point: Point, frame_size: FrameSize) -> Point:
    width, height = frame_size
    return (point[0] * width, point[1] * height)


def to_normalized(point: Point, frame_size: FrameSize) -> Point:
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("frame_size must contain positive width and height")
    return (point[0] / width, point[1] / height)


def anchor_point(bbox: BBox, mode: AnchorMode | str) -> Point:
    """Representative point of a box: bottom-center (default) or center."""
    anchor_mode = AnchorMode(mode)
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    if anchor_mode is AnchorMode.BOTTOM_CENTER:
        return (cx, y2)
    return (cx, (y1 + y2) / 2.0)
