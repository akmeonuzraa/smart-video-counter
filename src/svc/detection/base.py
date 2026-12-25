"""Tracker session protocol so the counting pipeline can be tested with fake trackers."""

from __future__ import annotations

from typing import Any, Protocol

from svc.schemas import TrackedObject


class TrackerSession(Protocol):
    """One video's worth of tracking state. A new session is created per video."""

    def track(self, frame: Any, frame_index: int = 0) -> list[TrackedObject]:
        """Return tracked detections for ``frame`` (pixel coordinates)."""
        ...
