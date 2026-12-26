"""Shared data contracts for Smart Video Counter.

Coordinate conventions
----------------------
- Geometry persisted to disk (boxes, line endpoints, event points) is normalized to
  ``[0, 1]`` with the origin at the top-left corner.
- Boxes are ``(x1, y1, x2, y2)`` with ``x2 > x1`` and ``y2 > y1``.
- Live detections inside the counting pipeline (``TrackedObject``) use pixel coordinates
  of the source frame, because distances and hysteresis are physical pixel quantities.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CountingMode(StrEnum):
    """How repeated crossings by the same track are handled."""

    UNIQUE = "unique"  # at most one count per (track_id, line_id); first crossing wins
    EVENTS = "events"  # every confirmed crossing is an event


class Direction(StrEnum):
    IN = "in"
    OUT = "out"


class AnchorMode(StrEnum):
    BOTTOM_CENTER = "bottom_center"
    CENTER = "center"


class ReviewStatus(StrEnum):
    ACCEPTED = "accepted"
    CORRECTED = "corrected"
    SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# Normalized geometry
# ---------------------------------------------------------------------------


def _check_unit(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("normalized coordinates must be within [0, 1]")
    return value


UnitFloat = Annotated[float, AfterValidator(_check_unit)]
NormalizedPoint = tuple[UnitFloat, UnitFloat]


def _check_bbox(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
    return box


NormalizedBBox = Annotated[
    tuple[UnitFloat, UnitFloat, UnitFloat, UnitFloat],
    AfterValidator(_check_bbox),
]


# ---------------------------------------------------------------------------
# Manifest / configuration contracts
# ---------------------------------------------------------------------------


_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
_SHA256_PATTERN = r"^[0-9a-fA-F]{64}$"


class LineConfig(BaseModel):
    """A counting line in normalized coordinates.

    The side of the line is determined by the sign of the cross product of the
    ``A -> B`` vector with the vector from ``A`` to the point. The left side is
    positive. ``in_side`` selects which side means the object is "in".
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=_ID_PATTERN)
    a: NormalizedPoint
    b: NormalizedPoint
    in_side: Literal["positive", "negative"] = "positive"

    @model_validator(mode="after")
    def _endpoints_differ(self) -> LineConfig:
        if abs(self.a[0] - self.b[0]) < 1e-9 and abs(self.a[1] - self.b[1]) < 1e-9:
            raise ValueError(f"line {self.id!r} has identical endpoints")
        return self


class VideoManifestEntry(BaseModel):
    """One benchmark / demo clip."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=_ID_PATTERN)
    path: str = Field(min_length=1)
    source_url: str | None = None
    license: str | None = None
    sha256: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    fps: float | None = Field(default=None, gt=0.0)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    classes: list[str] = Field(min_length=1)
    lines: list[LineConfig] = Field(min_length=1)
    primary_line: str | None = None

    @field_validator("classes")
    @classmethod
    def _validate_classes(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value]
        if any(not name for name in cleaned):
            raise ValueError("class names must be non-empty")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("class names must be unique")
        return cleaned

    @field_validator("primary_line", mode="before")
    @classmethod
    def _empty_primary_is_none(cls, value: Any) -> Any:
        if value == "":
            return None
        return value

    @model_validator(mode="after")
    def _validate_lines(self) -> VideoManifestEntry:
        ids = [line.id for line in self.lines]
        if len(set(ids)) != len(ids):
            raise ValueError(f"video {self.id!r} has duplicate line ids")
        if self.primary_line is None:
            self.primary_line = ids[0]
        if self.primary_line not in ids:
            raise ValueError(
                f"video {self.id!r}: primary_line {self.primary_line!r} is not one of {ids}"
            )
        return self

    @property
    def primary_line_config(self) -> LineConfig:
        assert self.primary_line is not None  # guaranteed by validation
        for line in self.lines:
            if line.id == self.primary_line:
                return line
        raise AssertionError("unreachable: primary_line validated against lines")


class VideoManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    videos: list[VideoManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> VideoManifest:
        ids = [video.id for video in self.videos]
        if len(set(ids)) != len(ids):
            raise ValueError("video ids in the manifest must be unique")
        return self

    def get(self, video_id: str) -> VideoManifestEntry:
        for video in self.videos:
            if video.id == video_id:
                return video
        known = ", ".join(video.id for video in self.videos)
        raise KeyError(f"unknown video id {video_id!r}; manifest has: {known}")


# ---------------------------------------------------------------------------
# Counting contracts
# ---------------------------------------------------------------------------


class TrackedObject(BaseModel):
    """One tracked detection for a single frame, in pixel coordinates."""

    model_config = ConfigDict(extra="forbid")

    track_id: int | None = None
    label: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bbox(self) -> TrackedObject:
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
        return self


class CountEvent(BaseModel):
    """A confirmed line crossing. Persisted in events.jsonl."""

    model_config = ConfigDict(extra="forbid")

    video_id: str = ""
    track_id: int
    label: str
    line_id: str
    direction: Direction
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0.0)
    anchor: NormalizedPoint
    crossing_point: NormalizedPoint


class ClassCount(BaseModel):
    """Per-class in/out/total counts. Serializes "in"/"out" aliases and a computed total."""

    model_config = ConfigDict(populate_by_name=True)

    in_count: int = Field(default=0, ge=0, alias="in")
    out_count: int = Field(default=0, ge=0, alias="out")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        return self.in_count + self.out_count


CountsByLine = dict[str, dict[str, ClassCount]]


class RunInfo(BaseModel):
    """Provenance for a counting run. Extra keys are allowed for future metrics."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    imgsz: int | None = None
    conf: float | None = None
    iou: float | None = None
    tracker: str | None = None
    tracker_config: str | None = None
    classes: list[str] = Field(default_factory=list)
    video_sha256: str | None = None
    frames_processed: int | None = None
    model_load_s: float | None = None
    speed: dict[str, Any] | None = None
    environment: dict[str, Any] | None = None
    created_at: datetime | None = None


class CountResult(BaseModel):
    """Persisted in counts.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    video_id: str
    mode: CountingMode
    counts: CountsByLine
    run: RunInfo = Field(default_factory=RunInfo)


class CountGroundTruth(BaseModel):
    """Human-verified counts used for counting-error evaluation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    video_id: str
    mode: CountingMode = CountingMode.UNIQUE
    counts: CountsByLine
    verified_by: str = Field(min_length=1)
    verified_at: datetime | None = None
    notes: str | None = None


# ---------------------------------------------------------------------------
# Annotation contracts (used from the annotation phase onward)
# ---------------------------------------------------------------------------


class AnnotationObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    bbox: NormalizedBBox


class PrelabelSource(BaseModel):
    """Provenance of a VLM pre-label."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["vlm"] = "vlm"
    model: str
    revision: str | None = None
    prompt_version: str = "v1"
    seed: int | None = None
    quantization: str | None = None
    latency_s: float | None = Field(default=None, ge=0.0)
    device: str | None = None
    coordinate_mode: str | None = None
    retries: int = Field(default=0, ge=0)


class SampledFrame(BaseModel):
    """One deterministic annotation sample (entry in ``samples.json``)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    video_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0.0)
    image: str = Field(min_length=1)
    frame_size: tuple[int, int]

    @field_validator("frame_size")
    @classmethod
    def _positive_frame_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        width, height = value
        if width <= 0 or height <= 0:
            raise ValueError("frame_size must contain positive width and height")
        return value


class SampleIndex(BaseModel):
    """Deterministic list of frames sampled from one video for annotation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    video_id: str = Field(min_length=1)
    sample_every_s: float = Field(gt=0.0)
    frames: list[SampledFrame]


class PrelabelFrame(BaseModel):
    """Raw VLM proposal for one sampled frame. Never overwritten by human review."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    sample_id: str = Field(min_length=1)
    video_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0.0)
    image: str = Field(min_length=1)
    frame_size: tuple[int, int]
    source: PrelabelSource
    parse_ok: bool = True
    objects: list[AnnotationObject] = Field(default_factory=list)
    raw_response: str = ""

    @field_validator("frame_size")
    @classmethod
    def _positive_frame_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        width, height = value
        if width <= 0 or height <= 0:
            raise ValueError("frame_size must contain positive width and height")
        return value


class ReviewedFrame(BaseModel):
    """Human-validated frame labels; together these form the annotation ground truth."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    sample_id: str = Field(min_length=1)
    video_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    reviewer: str = Field(min_length=1)
    reviewed_at: datetime
    status: ReviewStatus
    review_seconds: float = Field(ge=0.0)
    objects: list[AnnotationObject] = Field(default_factory=list)
