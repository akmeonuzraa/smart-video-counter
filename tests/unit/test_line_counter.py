from __future__ import annotations

from collections.abc import Sequence

import pytest

from svc.counting.line_counter import LineCounter
from svc.schemas import (
    AnchorMode,
    CountingMode,
    Direction,
    LineConfig,
    TrackedObject,
)

FRAME = (200, 200)


def vertical_line(
    *,
    line_id: str = "main",
    x: float = 100.0,
    y0: float = 0.0,
    y1: float = 200.0,
    in_side: str = "negative",
) -> LineConfig:
    """Vertical line; by default the right side (negative) means 'in'."""
    return LineConfig(
        id=line_id,
        a=(x / FRAME[0], y0 / FRAME[1]),
        b=(x / FRAME[0], y1 / FRAME[1]),
        in_side=in_side,  # type: ignore[arg-type]
    )


def horizontal_line(
    *,
    line_id: str = "h",
    y: float = 100.0,
    x0: float = 0.0,
    x1: float = 200.0,
    in_side: str = "positive",
) -> LineConfig:
    """Horizontal line; with in_side=positive, crossing to below (larger y) is 'in'."""
    return LineConfig(
        id=line_id,
        a=(x0 / FRAME[0], y / FRAME[1]),
        b=(x1 / FRAME[0], y / FRAME[1]),
        in_side=in_side,  # type: ignore[arg-type]
    )


def tracked(
    anchor_x: float,
    anchor_y: float = 150.0,
    *,
    track_id: int | None = 1,
    label: str = "person",
    width: float = 20.0,
    height: float = 40.0,
    confidence: float = 1.0,
) -> TrackedObject:
    """Box whose bottom-center anchor is (anchor_x, anchor_y)."""
    return TrackedObject(
        track_id=track_id,
        label=label,
        bbox=(
            anchor_x - width / 2.0,
            anchor_y - height,
            anchor_x + width / 2.0,
            anchor_y,
        ),
        confidence=confidence,
    )


def make_counter(**overrides) -> LineCounter:
    params = {
        "lines": [vertical_line()],
        "frame_size": FRAME,
        "classes": ["person", "car"],
        "mode": "unique",
        "anchor": "bottom_center",
        "hysteresis_px": 5.0,
        "min_confirm_frames": 2,
        "min_track_age": 1,
        "video_id": "vid",
        "fps": 10.0,
    }
    params.update(overrides)
    return LineCounter(**params)


def feed_x(
    counter: LineCounter,
    xs: Sequence[float],
    *,
    ys: Sequence[float] | None = None,
    start_frame: int = 0,
    track_id: int = 1,
    label: str = "person",
) -> list:
    events = []
    for offset, x in enumerate(xs):
        y = ys[offset] if ys is not None else 150.0
        events.extend(
            counter.update(
                start_frame + offset,
                [tracked(x, y, track_id=track_id, label=label)],
            )
        )
    return events


CROSS_RIGHT = [60, 80, 90, 96, 104, 112, 112, 112]


# ---------------------------------------------------------------------------
# Core crossing behaviour
# ---------------------------------------------------------------------------


def test_straight_crossing_emits_exactly_one_event() -> None:
    counter = make_counter()
    events = feed_x(counter, CROSS_RIGHT)

    assert len(events) == 1
    event = events[0]
    assert event.video_id == "vid"
    assert event.track_id == 1
    assert event.label == "person"
    assert event.line_id == "main"
    assert event.direction is Direction.IN
    # Confirmation finishes on frame 6: x=112, previous anchor 104 (s=-4) -> 112 (s=-12).
    assert event.frame_index == 6
    assert event.timestamp_s == pytest.approx(0.6)
    # The true line crossing was interpolated on the 104 -> 112 step while 104 was in-band.
    assert event.crossing_point == pytest.approx((100.0 / 200.0, 150.0 / 200.0))
    assert event.anchor == pytest.approx((112.0 / 200.0, 150.0 / 200.0))

    counts = counter.snapshot_counts()
    assert counts["main"]["person"].in_count == 1
    assert counts["main"]["person"].out_count == 0
    assert counts["main"]["person"].total == 1
    assert counts["main"]["car"].total == 0
    assert len(counter.events) == 1


def test_crossing_point_is_interpolated_when_anchor_never_stops_in_band() -> None:
    # s = 100 - x. Crosses directly from +30 (x=70) to -30 (x=130).
    counter = make_counter(min_confirm_frames=1)
    events = feed_x(counter, [70, 130, 130])

    assert len(events) == 1
    assert events[0].frame_index == 1
    assert events[0].crossing_point == pytest.approx((0.5, 0.75))


def test_jitter_around_line_never_counts() -> None:
    # Starts clearly on the left, then wiggles within the +/-5 px dead band.
    xs = [60, 60, 98, 104, 96, 104, 97, 96, 104, 103, 96, 60, 60]
    counter = make_counter()
    events = feed_x(counter, xs)
    assert events == []
    assert counter.snapshot_counts()["main"]["person"].total == 0


def test_approach_and_return_without_crossing_band_never_counts() -> None:
    counter = make_counter()
    events = feed_x(counter, [50, 60, 80, 94, 104, 96, 80, 60, 50])
    assert events == []


def test_lingering_after_crossing_does_not_duplicate_event() -> None:
    counter = make_counter()
    xs = [60, 60, 90, 96, 104, 112, 112, 120, 130, 140, 150, 150]
    events = feed_x(counter, xs)
    assert len(events) == 1
    assert counter.snapshot_counts()["main"]["person"].total == 1


def test_reverse_crossing_is_direction_out() -> None:
    counter = make_counter()
    # Stable on the right (x=140), then moves from -4 (x=104) into +4 (x=96), +12 (x=88).
    xs = [140, 140, 120, 104, 96, 88, 80, 80]
    events = feed_x(counter, xs)

    assert len(events) == 1
    event = events[0]
    assert event.direction is Direction.OUT
    assert event.frame_index == 6
    assert event.crossing_point == pytest.approx((0.5, 0.75))
    counts = counter.snapshot_counts()["main"]["person"]
    assert (counts.in_count, counts.out_count, counts.total) == (0, 1, 1)


def test_fast_object_crossing_between_two_frames() -> None:
    counter = make_counter(min_confirm_frames=1, min_track_age=1)
    events = feed_x(counter, [70, 130])
    assert len(events) == 1
    assert events[0].frame_index == 1
    assert events[0].direction is Direction.IN
    assert events[0].crossing_point == pytest.approx((0.5, 0.75))


def test_occlusion_gap_keeps_state_and_interpolates_from_last_seen_anchor() -> None:
    counter = make_counter(min_confirm_frames=1, min_track_age=1)
    events = []
    events += counter.update(0, [tracked(60.0)])
    events += counter.update(1, [tracked(60.0)])
    # Frames 2 and 3: no detection for this track.
    events += counter.update(4, [tracked(104.0)])
    events += counter.update(5, [tracked(112.0)])
    events += counter.update(6, [tracked(112.0)])

    assert len(events) == 1
    assert events[0].frame_index == 5
    # Interpolated between the last seen anchor x=60 and x=104 -> crosses at x=100.
    assert events[0].crossing_point == pytest.approx((0.5, 0.75))


# ---------------------------------------------------------------------------
# Unique vs events mode
# ---------------------------------------------------------------------------


def test_unique_mode_counts_each_track_at_most_once_even_if_it_recrosses() -> None:
    counter = make_counter(min_confirm_frames=1)
    xs = [140, 140, 130, 104, 96, 88, 80, 80, 96, 104, 112, 112, 96, 88, 80]
    events = feed_x(counter, xs)

    assert len(events) == 1
    assert events[0].direction is Direction.OUT
    assert events[0].frame_index == 5
    counts = counter.snapshot_counts()["main"]["person"]
    assert (counts.in_count, counts.out_count, counts.total) == (0, 1, 1)


def test_events_mode_counts_every_confirmed_crossing() -> None:
    counter = make_counter(mode=CountingMode.EVENTS, min_confirm_frames=1)
    xs = [140, 140, 130, 104, 96, 88, 80, 80, 96, 104, 112, 112, 96, 88, 80]
    events = feed_x(counter, xs)

    assert [(event.frame_index, event.direction) for event in events] == [
        (5, Direction.OUT),
        (10, Direction.IN),
        (13, Direction.OUT),
    ]
    counts = counter.snapshot_counts()["main"]["person"]
    assert (counts.in_count, counts.out_count, counts.total) == (1, 2, 3)


def test_events_mode_single_crossing_still_counts_once() -> None:
    counter = make_counter(mode="events")
    events = feed_x(counter, CROSS_RIGHT)
    assert len(events) == 1
    assert counter.snapshot_counts()["main"]["person"].total == 1


# ---------------------------------------------------------------------------
# Segment bounds
# ---------------------------------------------------------------------------


def test_crossing_outside_segment_does_not_count() -> None:
    line = vertical_line(y0=20.0, y1=80.0)
    counter = make_counter(lines=[line])
    # Anchor y=150 projects far beyond B (t > 1), even though the sign flips.
    events = feed_x(counter, CROSS_RIGHT, ys=[150.0] * len(CROSS_RIGHT))
    assert events == []
    assert counter.snapshot_counts()["main"]["person"].total == 0


def test_crossing_inside_segment_counts_with_correct_projection() -> None:
    line = vertical_line(y0=20.0, y1=80.0)
    counter = make_counter(lines=[line])
    events = feed_x(counter, CROSS_RIGHT, ys=[50.0] * len(CROSS_RIGHT))
    assert len(events) == 1
    assert events[0].crossing_point == pytest.approx((0.5, 50.0 / 200.0))


def test_crossing_before_segment_start_does_not_count() -> None:
    line = vertical_line(y0=120.0, y1=180.0)
    counter = make_counter(lines=[line])
    events = feed_x(counter, CROSS_RIGHT, ys=[50.0] * len(CROSS_RIGHT))
    assert events == []


# ---------------------------------------------------------------------------
# Track filtering
# ---------------------------------------------------------------------------


def test_objects_without_track_id_are_ignored() -> None:
    counter = make_counter()
    events = []
    for frame, x in enumerate(CROSS_RIGHT):
        events.extend(counter.update(frame, [tracked(float(x), track_id=None)]))
    assert events == []


def test_non_target_classes_are_ignored() -> None:
    counter = make_counter()
    events = feed_x(counter, CROSS_RIGHT, label="bicycle")
    assert events == []


def test_min_track_age_ignores_young_tracks() -> None:
    xs = [60, 60, 60, 130, 130]
    young = make_counter(min_confirm_frames=1, min_track_age=4)
    assert feed_x(young, xs) == []

    old_enough = make_counter(min_confirm_frames=1, min_track_age=3)
    events = feed_x(old_enough, xs)
    assert len(events) == 1
    assert events[0].frame_index == 3


def test_two_objects_are_counted_independently() -> None:
    counter = make_counter()
    events = feed_x(counter, CROSS_RIGHT, track_id=1, start_frame=0)
    events += feed_x(counter, CROSS_RIGHT, track_id=2, start_frame=100)
    assert [event.track_id for event in events] == [1, 2]
    counts = counter.snapshot_counts()["main"]["person"]
    assert (counts.in_count, counts.out_count, counts.total) == (2, 0, 2)


def test_duplicate_track_id_in_one_frame_uses_highest_confidence() -> None:
    counter = make_counter(min_confirm_frames=1, min_track_age=1)
    # Init on the left side.
    counter.update(0, [tracked(60.0, confidence=0.9)])
    # Two boxes claim track 1: a low-confidence left box and a high-confidence right box.
    # The right box should win, causing a crossing on this frame.
    events = counter.update(
        1,
        [
            tracked(60.0, track_id=1, confidence=0.4),
            tracked(140.0, track_id=1, confidence=0.95),
        ],
    )
    assert len(events) == 1
    assert events[0].crossing_point == pytest.approx((0.5, 0.75))


def test_class_change_for_same_track_id_is_ignored() -> None:
    counter = make_counter(min_confirm_frames=1, min_track_age=1)
    counter.update(0, [tracked(60.0, track_id=7, label="person")])
    events = counter.update(1, [tracked(140.0, track_id=7, label="car")])
    events += counter.update(2, [tracked(140.0, track_id=7, label="car")])
    assert events == []


# ---------------------------------------------------------------------------
# Anchors and multiple lines
# ---------------------------------------------------------------------------


def test_bottom_center_vs_center_anchor_changes_crossing() -> None:
    line = horizontal_line()
    boxes = [(85.0, 35.0, 115.0, 75.0), (85.0, 75.0, 115.0, 115.0)]

    def run(anchor: str) -> list:
        counter = make_counter(
            lines=[line],
            anchor=anchor,
            hysteresis_px=4.0,
            min_confirm_frames=1,
            min_track_age=1,
        )
        events = []
        for frame, bbox in enumerate(boxes):
            events.extend(
                counter.update(
                    frame,
                    [TrackedObject(track_id=1, label="person", bbox=bbox)],
                )
            )
        return events

    # Bottom-center moves from y=75 to y=115: crosses the line y=100 -> IN.
    bottom_events = run("bottom_center")
    assert len(bottom_events) == 1
    assert bottom_events[0].direction is Direction.IN
    assert bottom_events[0].crossing_point == pytest.approx((0.5, 0.5))

    # Center moves from y=55 to y=95: stays above the line -> no crossing.
    assert run("center") == []


def test_per_class_anchor_override() -> None:
    line = horizontal_line()
    boxes = [(85.0, 35.0, 115.0, 75.0), (85.0, 75.0, 115.0, 115.0)]

    def run(label: str) -> list:
        counter = make_counter(
            lines=[line],
            anchor=AnchorMode.BOTTOM_CENTER,
            per_class_anchor={"car": AnchorMode.CENTER},
            classes=["person", "car"],
            hysteresis_px=4.0,
            min_confirm_frames=1,
            min_track_age=1,
        )
        events = []
        for frame, bbox in enumerate(boxes):
            events.extend(
                counter.update(frame, [TrackedObject(track_id=1, label=label, bbox=bbox)])
            )
        return events

    assert len(run("person")) == 1  # bottom-center crosses
    assert run("car") == []  # center does not


def test_multiple_lines_have_independent_state() -> None:
    x_line = vertical_line(line_id="x", x=100.0, in_side="negative")
    y_line = horizontal_line(line_id="y", y=100.0, in_side="positive")
    counter = make_counter(
        lines=[x_line, y_line], hysteresis_px=4.0, min_confirm_frames=1, min_track_age=1
    )
    positions = [(70.0, 70.0), (70.0, 130.0), (130.0, 130.0), (130.0, 130.0)]
    events = []
    for frame, (x, y) in enumerate(positions):
        events.extend(counter.update(frame, [tracked(x, y)]))

    assert [(event.line_id, event.frame_index, event.direction) for event in events] == [
        ("y", 1, Direction.IN),
        ("x", 2, Direction.IN),
    ]
    counts = counter.snapshot_counts()
    assert counts["x"]["person"].total == 1
    assert counts["y"]["person"].total == 1


# ---------------------------------------------------------------------------
# Result contracts and configuration guards
# ---------------------------------------------------------------------------


def test_result_json_uses_in_out_aliases_and_computed_total() -> None:
    counter = make_counter()
    feed_x(counter, CROSS_RIGHT)
    payload = counter.result().model_dump(by_alias=True, mode="json")

    assert payload["video_id"] == "vid"
    assert payload["mode"] == "unique"
    assert payload["counts"]["main"]["person"] == {"in": 1, "out": 0, "total": 1}
    assert payload["counts"]["main"]["car"] == {"in": 0, "out": 0, "total": 0}


def test_snapshot_counts_has_zero_rows_before_any_event() -> None:
    counter = make_counter()
    counts = counter.snapshot_counts()
    assert set(counts) == {"main"}
    assert set(counts["main"]) == {"person", "car"}
    assert all(count.total == 0 for count in counts["main"].values())
    assert counter.result().counts["main"]["person"].total == 0


def test_reset_clears_state_and_events() -> None:
    counter = make_counter()
    feed_x(counter, CROSS_RIGHT)
    assert len(counter.events) == 1
    counter.reset()
    assert counter.events == []
    assert counter.snapshot_counts()["main"]["person"].total == 0
    # A track with the same id can be counted again after reset.
    events = feed_x(counter, CROSS_RIGHT)
    assert len(events) == 1


def test_invalid_constructor_arguments_raise() -> None:
    with pytest.raises(ValueError):
        make_counter(lines=[])
    with pytest.raises(ValueError):
        make_counter(hysteresis_px=0)
    with pytest.raises(ValueError):
        make_counter(min_confirm_frames=0)
    with pytest.raises(ValueError):
        make_counter(min_track_age=0)
    with pytest.raises(ValueError):
        make_counter(fps=0)
    with pytest.raises(ValueError):
        make_counter(classes=[])
    with pytest.raises(ValueError):
        make_counter(lines=[vertical_line(line_id="dup"), vertical_line(line_id="dup")])
    with pytest.raises(ValueError):
        LineCounter(lines=[vertical_line()], frame_size=(0, 200))
