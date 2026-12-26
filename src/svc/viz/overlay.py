"""Annotated video overlay: boxes, track IDs, counting lines, HUD counters, crossing flashes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from svc.counting.geometry import FrameSize, PixelLine, Point, anchor_point, to_pixels
from svc.schemas import (
    AnchorMode,
    ClassCount,
    CountEvent,
    CountsByLine,
    Direction,
    TrackedObject,
)

# BGR colors chosen to stay readable on typical street footage with white text.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (200, 120, 40),  # blue
    (60, 150, 60),  # green
    (180, 80, 180),  # purple
    (30, 140, 240),  # orange
    (160, 160, 30),  # teal
    (60, 60, 200),  # red
    (140, 100, 40),  # dark cyan-blue
    (200, 80, 120),  # violet
)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_LINE_COLOR = (0, 220, 255)  # yellow-orange
_IN_COLOR = (40, 160, 40)
_OUT_COLOR = (40, 40, 190)
_FLASH_COLOR = {"in": _IN_COLOR, "out": _OUT_COLOR}


@dataclass
class _Flash:
    start_frame: int
    expiry_frame: int
    point_px: Point
    text: str
    color: tuple[int, int, int]


class OverlayRenderer:
    """Draws tracked objects, counting lines, counters, and crossing highlights on frames."""

    def __init__(
        self,
        *,
        lines: Sequence[PixelLine],
        frame_size: FrameSize,
        fps: float,
        classes: Sequence[str] | None = None,
        anchor: AnchorMode | str = AnchorMode.BOTTOM_CENTER,
        per_class_anchor: Mapping[str, AnchorMode | str] | None = None,
        draw_confidence: bool = False,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._lines = tuple(lines)
        self._frame_size = frame_size
        self._width, self._height = frame_size
        self._fps = fps
        self._classes = tuple(classes) if classes is not None else ()
        self._anchor = AnchorMode(anchor)
        self._per_class_anchor = {
            label: AnchorMode(value) for label, value in (per_class_anchor or {}).items()
        }
        self._draw_confidence = draw_confidence
        self._colors = {
            label: _PALETTE[index % len(_PALETTE)] for index, label in enumerate(self._classes)
        }
        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._font_scale = max(0.45, min(1.0, self._width / 1600.0))
        self._thickness = max(1, round(self._width / 640.0))
        self._line_thickness = max(2, round(self._width / 480.0))
        self._flash_frames = max(1, round(self._fps * 0.5))
        self._flashes: list[_Flash] = []

    # ------------------------------------------------------------------ public API

    def add_events(self, frame_index: int, events: Sequence[CountEvent]) -> None:
        """Schedule short on-screen highlights for events emitted on this frame."""
        for event in events:
            point_px = to_pixels(event.crossing_point, self._frame_size)
            self._flashes.append(
                _Flash(
                    start_frame=frame_index,
                    expiry_frame=frame_index + self._flash_frames,
                    point_px=point_px,
                    text=f"+1 {event.label} {event.direction.value.upper()}",
                    color=_FLASH_COLOR[event.direction.value],
                )
            )

    def render(
        self,
        frame: Any,
        *,
        frame_index: int,
        tracked: Sequence[TrackedObject],
        counts: CountsByLine,
        totals: Mapping[str, int] | None = None,
    ) -> Any:
        """Return a copy of ``frame`` with overlay graphics."""
        canvas = frame.copy()

        for obj in tracked:
            self._draw_box(canvas, obj)
        for line in self._lines:
            self._draw_line(canvas, line)
        self._draw_flashes(canvas, frame_index)
        extra = [
            f"predicted {label}: {sum(obj.label == label for obj in tracked)} now, {total} total"
            for label, total in (totals or {}).items()
        ]
        self._draw_hud(canvas, counts, extra)
        return canvas

    # ------------------------------------------------------------------ drawing helpers

    def _color(self, label: str) -> tuple[int, int, int]:
        color = self._colors.get(label)
        if color is None:
            index = sum(ord(char) for char in label) % len(_PALETTE)
            color = _PALETTE[index]
            self._colors[label] = color
        return color

    def _anchor_for(self, label: str) -> AnchorMode:
        return self._per_class_anchor.get(label, self._anchor)

    def _tag(
        self,
        canvas: Any,
        text: str,
        x: float,
        y: float,
        *,
        background: tuple[int, int, int],
        foreground: tuple[int, int, int] = _WHITE,
    ) -> tuple[int, int, int, int]:
        """Draw a filled label tag at (x, y) top-left; returns the clipped rect."""
        cv2 = self._cv2
        (text_width, text_height), baseline = cv2.getTextSize(
            text, self._font, self._font_scale, self._thickness
        )
        box_width = text_width + 10
        box_height = text_height + baseline + 8
        x = round(min(max(0.0, x), max(0.0, self._width - box_width - 1)))
        y = round(min(max(0.0, y), max(0.0, self._height - box_height - 1)))
        cv2.rectangle(canvas, (x, y), (x + box_width, y + box_height), background, -1)
        cv2.putText(
            canvas,
            text,
            (x + 5, y + text_height + 4),
            self._font,
            self._font_scale,
            foreground,
            self._thickness,
            cv2.LINE_AA,
        )
        return (x, y, x + box_width, y + box_height)

    def _draw_box(self, canvas: Any, obj: TrackedObject) -> None:
        cv2 = self._cv2
        x1, y1, x2, y2 = (round(value) for value in obj.bbox)
        color = self._color(obj.label)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, self._line_thickness, cv2.LINE_AA)

        anchor = anchor_point(obj.bbox, self._anchor_for(obj.label))
        cv2.circle(canvas, (round(anchor[0]), round(anchor[1])), 4, _WHITE, -1)
        cv2.circle(
            canvas,
            (round(anchor[0]), round(anchor[1])),
            5,
            _BLACK,
            1,
            cv2.LINE_AA,
        )

        label = obj.label if obj.track_id is None else f"{obj.label} #{obj.track_id}"
        if self._draw_confidence:
            label = f"{label} {obj.confidence:.2f}"
        (_text_width, text_height), baseline = cv2.getTextSize(
            label, self._font, self._font_scale, self._thickness
        )
        tag_height = text_height + baseline + 8
        tag_y = y1 - tag_height - 2 if y1 - tag_height - 2 >= 0 else y1 + 2
        self._tag(canvas, label, x1, tag_y, background=color)

    def _draw_line(self, canvas: Any, line: PixelLine) -> None:
        cv2 = self._cv2
        a = (round(line.a[0]), round(line.a[1]))
        b = (round(line.b[0]), round(line.b[1]))
        cv2.line(canvas, a, b, _LINE_COLOR, self._line_thickness + 1, cv2.LINE_AA)
        cv2.circle(canvas, a, self._line_thickness + 2, _LINE_COLOR, -1)
        cv2.circle(canvas, b, self._line_thickness + 2, _LINE_COLOR, -1)

        # Put IN/OUT tags on the physically correct sides of the line.
        normal = line.left_normal  # points to the positive side
        midpoint = ((line.a[0] + line.b[0]) / 2.0, (line.a[1] + line.b[1]) / 2.0)
        offset = max(28.0, self._font_scale * 34.0)
        positive_side = (midpoint[0] + normal[0] * offset, midpoint[1] + normal[1] * offset)
        negative_side = (midpoint[0] - normal[0] * offset, midpoint[1] - normal[1] * offset)
        in_point, out_point = (
            (positive_side, negative_side) if line.in_side > 0 else (negative_side, positive_side)
        )
        # Left-align/center the roughly 35px-wide tags around their side points.
        self._tag(canvas, "IN", in_point[0] - 17, in_point[1] - 13, background=_IN_COLOR)
        self._tag(canvas, "OUT", out_point[0] - 21, out_point[1] - 13, background=_OUT_COLOR)

    def _draw_flashes(self, canvas: Any, frame_index: int) -> None:
        cv2 = self._cv2
        still_active: list[_Flash] = []
        for flash in self._flashes:
            if frame_index >= flash.expiry_frame:
                continue
            still_active.append(flash)
            remaining = (flash.expiry_frame - frame_index) / self._flash_frames
            cx, cy = round(flash.point_px[0]), round(flash.point_px[1])
            radius = round(10 + 16 * (1.0 - remaining))
            cv2.circle(canvas, (cx, cy), radius, flash.color, self._line_thickness + 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 5, flash.color, -1, cv2.LINE_AA)
            tag_width = 150  # approximate; _tag clamps to the frame anyway
            self._tag(
                canvas,
                flash.text,
                cx - tag_width / 2.0,
                cy - radius - 30,
                background=flash.color,
            )
        self._flashes = still_active

    def _draw_hud(self, canvas: Any, counts: CountsByLine, extra: Sequence[str] = ()) -> None:
        cv2 = self._cv2
        # An empty counts mapping means "line only, prediction-free" (e.g. GT preview).
        if not any(counts.values()) and not extra:
            return
        rows: list[str] = list(extra)
        for line in self._lines:
            per_class = counts.get(line.line_id, {})
            for label, count in per_class.items():
                rows.append(self._format_count_row(line.line_id, label, count))
        if not rows:
            return

        padding = 10
        line_gap = 7
        widths: list[int] = []
        line_height = 0
        for row in rows:
            (text_width, text_height), baseline = cv2.getTextSize(
                row, self._font, self._font_scale, self._thickness
            )
            widths.append(text_width)
            line_height = max(line_height, text_height + baseline)
        panel_width = max(widths) + 2 * padding + 4
        panel_height = len(rows) * (line_height + line_gap) + 2 * padding
        overlay = canvas.copy()
        cv2.rectangle(overlay, (12, 12), (12 + panel_width, 12 + panel_height), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.66, canvas, 0.34, 0.0, canvas)
        y = 12 + padding
        for row in rows:
            cv2.putText(
                canvas,
                row,
                (12 + padding, y + line_height),
                self._font,
                self._font_scale,
                _WHITE,
                self._thickness,
                cv2.LINE_AA,
            )
            y += line_height + line_gap

    @staticmethod
    def _format_count_row(line_id: str, label: str, count: ClassCount) -> str:
        return (
            f"{line_id} | {label}: {count.in_count} IN  {count.out_count} OUT  total {count.total}"
        )


def direction_color(direction: Direction) -> tuple[int, int, int]:
    """Expose the flash color for a direction (used by tests / future UI)."""
    return _FLASH_COLOR[direction.value]
