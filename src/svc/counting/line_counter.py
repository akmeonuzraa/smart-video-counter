"""Line-crossing counter: turns per-frame tracked boxes into crossing events.

The counter is deliberately free of ML dependencies. The pipeline feeds it
``TrackedObject`` rows frame by frame, and it emits each crossing at most once per
track and line in ``unique`` mode.

How double counting is avoided
------------------------------
1. Hysteresis band: the stable side of a track only changes once its anchor moves
   further than ``hysteresis_px`` from the line, so boxes jittering on the line do
   not flip sides.
2. Confirmation: the new side must be observed for ``min_confirm_frames`` consecutive
   frames before the state flips.
3. Segment bounds: a crossing is emitted only if the interpolated crossing point lies
   on the drawn segment (projection parameter ``0 <= t <= 1``).
4. Unique mode: each ``(track_id, line_id)`` emits at most one event for its lifetime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from svc.counting.geometry import (
    FrameSize,
    PixelLine,
    Point,
    anchor_point,
    line_to_pixels,
    to_normalized,
)
from svc.schemas import (
    AnchorMode,
    ClassCount,
    CountEvent,
    CountingMode,
    CountResult,
    CountsByLine,
    Direction,
    LineConfig,
    RunInfo,
    TrackedObject,
)


@dataclass
class _LineState:
    """State of one track with respect to one line."""

    side: int = 0  # stable side: -1, 0 (unknown), +1
    pending_side: int = 0
    pending_count: int = 0
    last_anchor_px: Point | None = None
    # Most recent true crossing of the infinite line (anchor sign change between
    # consecutive frames), remembered while the anchor is inside the hysteresis band
    # or confirming on the other side. Its projection parameter decides segment bounds.
    recent_crossing_px: Point | None = None
    recent_crossing_t: float | None = None
    counted: bool = False  # used by UNIQUE mode


@dataclass
class _TrackState:
    label: str
    first_frame: int
    lines: dict[str, _LineState] = field(default_factory=dict)


class LineCounter:
    """Stateful counter for one video.

    Parameters are pixel-based (``hysteresis_px``) because the event geometry is
    easier to reason about in the source frame's pixel space. Events and counts are
    persisted with normalized points.
    """

    def __init__(
        self,
        *,
        lines: Sequence[LineConfig],
        frame_size: FrameSize,
        classes: Sequence[str] | None = None,
        mode: CountingMode | str = CountingMode.UNIQUE,
        anchor: AnchorMode | str = AnchorMode.BOTTOM_CENTER,
        per_class_anchor: Mapping[str, AnchorMode | str] | None = None,
        hysteresis_px: float = 8.0,
        min_confirm_frames: int = 2,
        min_track_age: int = 3,
        video_id: str = "",
        fps: float = 30.0,
    ) -> None:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("frame_size must contain positive width and height")
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        if hysteresis_px <= 0.0:
            raise ValueError("hysteresis_px must be positive")
        if min_confirm_frames < 1:
            raise ValueError("min_confirm_frames must be >= 1")
        if min_track_age < 1:
            raise ValueError("min_track_age must be >= 1")
        if not lines:
            raise ValueError("at least one counting line is required")

        line_ids = [line.id for line in lines]
        if len(set(line_ids)) != len(line_ids):
            raise ValueError("counting lines must have unique ids")

        self._frame_size: FrameSize = (width, height)
        self._fps = float(fps)
        self._pixel_lines: list[PixelLine] = [line_to_pixels(line, frame_size) for line in lines]
        self._pixel_lines_by_id = {line.line_id: line for line in self._pixel_lines}
        self._mode = CountingMode(mode)
        self._anchor = AnchorMode(anchor)
        self._per_class_anchor: dict[str, AnchorMode] = {
            label: AnchorMode(value) for label, value in (per_class_anchor or {}).items()
        }
        self._hysteresis_px = float(hysteresis_px)
        self._min_confirm_frames = int(min_confirm_frames)
        self._min_track_age = int(min_track_age)
        self._video_id = video_id

        if classes is None:
            self._classes: tuple[str, ...] | None = None
        else:
            deduped = tuple(dict.fromkeys(classes))
            if not deduped:
                raise ValueError("classes must not be empty; pass None to count every label")
            self._classes = deduped

        self._tracks: dict[int, _TrackState] = {}
        self._events: list[CountEvent] = []

    # ------------------------------------------------------------------ public API

    @property
    def mode(self) -> CountingMode:
        return self._mode

    @property
    def frame_size(self) -> FrameSize:
        return self._frame_size

    @property
    def pixel_lines(self) -> tuple[PixelLine, ...]:
        return tuple(self._pixel_lines)

    @property
    def events(self) -> list[CountEvent]:
        """All events emitted so far, in emission order."""
        return list(self._events)

    def reset(self) -> None:
        """Clear all track state and events (start a new video)."""
        self._tracks.clear()
        self._events.clear()

    def update(self, frame_index: int, objects: Sequence[TrackedObject]) -> list[CountEvent]:
        """Process one frame of tracked objects and return events emitted this frame."""
        if frame_index < 0:
            raise ValueError("frame_index must be >= 0")

        # Keep at most one detection per track id per frame (highest confidence wins).
        active: dict[int, TrackedObject] = {}
        for obj in objects:
            if obj.track_id is None:
                continue
            if self._classes is not None and obj.label not in self._classes:
                continue
            previous = active.get(obj.track_id)
            if previous is None or obj.confidence > previous.confidence:
                active[obj.track_id] = obj

        new_events: list[CountEvent] = []
        for track_id in sorted(active):
            obj = active[track_id]
            track = self._tracks.get(track_id)
            if track is None:
                track = _TrackState(label=obj.label, first_frame=frame_index)
                self._tracks[track_id] = track
            elif track.label != obj.label:
                # ByteTrack should not change a track's class; ignore inconsistent rows
                # rather than corrupting the state machine.
                continue

            age = frame_index - track.first_frame + 1
            if age < self._min_track_age:
                continue

            anchor = anchor_point(obj.bbox, self._anchor_for(track.label))
            for line in self._pixel_lines:
                line_state = track.lines.setdefault(line.line_id, _LineState())
                event = self._update_line(
                    track_id=track_id,
                    track=track,
                    line=line,
                    line_state=line_state,
                    anchor=anchor,
                    frame_index=frame_index,
                )
                if event is not None:
                    new_events.append(event)
                line_state.last_anchor_px = anchor

        self._events.extend(new_events)
        return new_events

    def snapshot_counts(self) -> CountsByLine:
        """Current counts as ``{line_id: {label: ClassCount}}``.

        Configured classes always appear (with zeros) for every line.
        """
        counts: CountsByLine = {}
        for line in self._pixel_lines:
            if self._classes is None:
                counts[line.line_id] = {}
            else:
                counts[line.line_id] = {label: ClassCount() for label in self._classes}
        for event in self._events:
            per_line = counts.setdefault(event.line_id, {})
            bucket = per_line.setdefault(event.label, ClassCount())
            if event.direction is Direction.IN:
                bucket.in_count += 1
            else:
                bucket.out_count += 1
        return counts

    def result(self, run: RunInfo | None = None) -> CountResult:
        """Build the serializable counting result for this video."""
        return CountResult(
            video_id=self._video_id,
            mode=self._mode,
            counts=self.snapshot_counts(),
            run=run or RunInfo(),
        )

    # ------------------------------------------------------------------ internals

    def _anchor_for(self, label: str) -> AnchorMode:
        return self._per_class_anchor.get(label, self._anchor)

    def _update_line(
        self,
        *,
        track_id: int,
        track: _TrackState,
        line: PixelLine,
        line_state: _LineState,
        anchor: Point,
        frame_index: int,
    ) -> CountEvent | None:
        # Record the true crossing of the infinite line whenever the anchor changes sign
        # between consecutive frames. This can happen while the anchor is still inside
        # the hysteresis band, before the stable side is allowed to flip.
        if line_state.last_anchor_px is not None:
            crossing = line.zero_crossing(line_state.last_anchor_px, anchor)
            if crossing is not None:
                line_state.recent_crossing_px, line_state.recent_crossing_t = crossing

        s = line.signed_distance(anchor)
        if s > self._hysteresis_px:
            raw_side = 1
        elif s < -self._hysteresis_px:
            raw_side = -1
        else:
            raw_side = 0

        if raw_side == 0:
            # Inside the dead band: no progression, but remember the recent crossing.
            line_state.pending_side = 0
            line_state.pending_count = 0
            return None

        if raw_side == line_state.side:
            # Clearly back on the already-stable side: this transition is over.
            line_state.pending_side = 0
            line_state.pending_count = 0
            line_state.recent_crossing_px = None
            line_state.recent_crossing_t = None
            return None

        if line_state.pending_side == raw_side:
            line_state.pending_count += 1
        else:
            line_state.pending_side = raw_side
            line_state.pending_count = 1

        if line_state.pending_count < self._min_confirm_frames:
            return None

        # Confirmed side flip.
        old_side = line_state.side
        line_state.side = raw_side
        line_state.pending_side = 0
        line_state.pending_count = 0

        crossing_px = line_state.recent_crossing_px
        t_cross = line_state.recent_crossing_t
        line_state.recent_crossing_px = None
        line_state.recent_crossing_t = None

        if old_side == 0:
            # First stable side after the track appears: initialization, not a crossing.
            return None

        if crossing_px is None or t_cross is None or not 0.0 <= t_cross <= 1.0:
            return None

        if self._mode is CountingMode.UNIQUE and line_state.counted:
            return None

        direction = Direction.IN if raw_side == line.in_side else Direction.OUT
        event = CountEvent(
            video_id=self._video_id,
            track_id=track_id,
            label=track.label,
            line_id=line.line_id,
            direction=direction,
            frame_index=frame_index,
            timestamp_s=frame_index / self._fps,
            anchor=to_normalized(anchor, self._frame_size),
            crossing_point=to_normalized(crossing_px, self._frame_size),
        )
        line_state.counted = True
        return event
