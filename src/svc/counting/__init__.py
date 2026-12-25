"""Counting engine: geometry, line-crossing state machine, and video pipeline."""

from svc.counting.geometry import PixelLine, anchor_point, line_to_pixels
from svc.counting.line_counter import LineCounter

__all__ = ["LineCounter", "PixelLine", "anchor_point", "line_to_pixels"]
