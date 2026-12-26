"""Robust JSON extraction and box normalization for VLM pre-labels."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from svc.schemas import AnnotationObject

CoordinateMode = Literal["auto", "pixel", "normalized_1000", "normalized_float"]
ResolvedMode = Literal["pixel", "normalized_1000", "normalized_float"]

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BOX_KEYS = ("bbox_2d", "bbox", "box")


@dataclass
class ParseResult:
    """Outcome of parsing one raw VLM response."""

    objects: list[AnnotationObject] = field(default_factory=list)
    parse_ok: bool = True
    retryable: bool = False
    coordinate_mode: ResolvedMode | None = None
    notes: list[str] = field(default_factory=list)


def _try_decode(text: str) -> Any | None:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _scan_for_json(text: str) -> Any | None:
    """Try ``raw_decode`` from each ``{`` or ``[`` until one parses."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return value
    return None


def _payload_from_value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if isinstance(value.get("objects"), list):
            return value
        return None
    if isinstance(value, list):
        return {"objects": value}
    return None


def extract_objects_payload(text: str) -> dict[str, Any] | None:
    """Extract the ``{"objects": [...]}`` payload from messy model output.

    Handles bare JSON, markdown fences, prose around JSON, and a top-level list of
    objects. Anything else returns ``None`` so the caller can trigger a repair.
    """
    if not text or not text.strip():
        return None
    candidates: list[str] = [text]
    candidates.extend(match.strip() for match in _FENCE_RE.findall(text))
    for candidate in candidates:
        value = _try_decode(candidate)
        payload = _payload_from_value(value)
        if payload is not None:
            return payload
    for candidate in candidates:
        scanned = _scan_for_json(candidate)
        payload = _payload_from_value(scanned)
        if payload is not None:
            return payload
    return None


def _extract_bbox(entry: dict[str, Any]) -> Any:
    for key in _BOX_KEYS:
        if key in entry:
            return entry[key]
    return None


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def detect_coordinate_mode(
    coords: Sequence[Sequence[float]], frame_size: tuple[int, int]
) -> ResolvedMode:
    """Infer the coordinate convention of a batch of boxes (used for ``auto``).

    Rules: values within [0, 1] are normalized floats; values exceeding the largest
    frame dimension are treated as a 0-1000 scale; otherwise pixel coordinates are
    assumed. Because pixel coordinates that happen to fit inside 0-1000 are
    ambiguous, prefer setting ``coordinate_mode`` explicitly in production configs.
    """
    values = [float(value) for box in coords for value in box]
    if not values:
        return "normalized_1000"
    maximum = max(values)
    minimum = min(values)
    if minimum >= 0.0 and maximum <= 1.0:
        return "normalized_float"
    width, height = frame_size
    if maximum > max(width, height):
        return "normalized_1000"
    return "pixel"


def _normalize_boxes(
    entries: Sequence[Any],
    *,
    allowed_labels: Sequence[str],
    frame_size: tuple[int, int],
    coordinate_mode: CoordinateMode,
) -> ParseResult:
    allowed = {label.casefold(): label for label in allowed_labels}
    raw_records: list[tuple[str, list[float]]] = []
    notes: list[str] = []
    ok = True

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            ok = False
            notes.append(f"entry {index}: not an object")
            continue
        raw_label = entry.get("label")
        if not isinstance(raw_label, str) or not raw_label.strip():
            ok = False
            notes.append(f"entry {index}: missing label")
            continue
        label = allowed.get(raw_label.strip().casefold())
        if label is None:
            ok = False
            notes.append(f"entry {index}: unknown label {raw_label!r}")
            continue
        raw_bbox = _extract_bbox(entry)
        if not isinstance(raw_bbox, list | tuple) or len(raw_bbox) != 4:
            ok = False
            notes.append(f"entry {index}: bbox must have 4 numbers")
            continue
        if not all(_is_number(value) for value in raw_bbox):
            ok = False
            notes.append(f"entry {index}: bbox contains non-numeric values")
            continue
        raw_records.append((label, [float(value) for value in raw_bbox]))

    if not raw_records:
        return ParseResult(
            objects=[],
            parse_ok=False,
            retryable=bool(entries) and not notes,
            notes=notes or ["no valid object entries"],
            coordinate_mode=None,
        )

    resolved: ResolvedMode
    if coordinate_mode == "auto":
        resolved = detect_coordinate_mode([box for _, box in raw_records], frame_size)
    else:
        resolved = coordinate_mode

    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("frame_size must contain positive width and height")

    objects: list[AnnotationObject] = []
    for record_index, (label, (x1, y1, x2, y2)) in enumerate(raw_records):
        if resolved == "pixel":
            nx1, ny1, nx2, ny2 = x1 / width, y1 / height, x2 / width, y2 / height
        elif resolved == "normalized_1000":
            nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        else:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        if nx1 >= nx2 or ny1 >= ny2:
            ok = False
            notes.append(f"valid record {record_index}: inverted or zero-area box")
            continue
        nx1, nx2 = min(1.0, max(0.0, nx1)), min(1.0, max(0.0, nx2))
        ny1, ny2 = min(1.0, max(0.0, ny1)), min(1.0, max(0.0, ny2))
        if nx2 <= nx1 or ny2 <= ny1:
            ok = False
            notes.append(f"valid record {record_index}: zero-area box after clipping")
            continue
        try:
            objects.append(AnnotationObject(label=label, bbox=(nx1, ny1, nx2, ny2)))
        except ValidationError as exc:
            ok = False
            notes.append(f"valid record {record_index}: {exc.errors()[0]['msg']}")

    return ParseResult(
        objects=objects,
        parse_ok=ok,
        retryable=False,
        coordinate_mode=resolved,
        notes=notes,
    )


def parse_objects(
    raw_response: str,
    *,
    allowed_labels: Sequence[str],
    frame_size: tuple[int, int],
    coordinate_mode: CoordinateMode = "auto",
) -> ParseResult:
    """Parse raw VLM text into normalized annotation objects.

    ``parse_ok`` is ``False`` when JSON cannot be extracted, the payload has no
    ``objects`` list, or any entry had to be dropped (unknown label, malformed box,
    inverted or zero-area box). Valid entries are still returned for review; nothing
    is silently invented. ``retryable`` marks failures where a bounded re-prompt may
    reasonably help (unparseable JSON or missing ``objects`` list).
    """
    if coordinate_mode not in ("auto", "pixel", "normalized_1000", "normalized_float"):
        raise ValueError(f"unknown coordinate_mode {coordinate_mode!r}")
    payload = extract_objects_payload(raw_response)
    if payload is None:
        return ParseResult(
            objects=[],
            parse_ok=False,
            retryable=True,
            notes=["could not extract a JSON object with an 'objects' list"],
        )
    entries = payload.get("objects")
    if not isinstance(entries, list):
        return ParseResult(
            objects=[],
            parse_ok=False,
            retryable=True,
            notes=["'objects' is not a list"],
        )
    if not entries:
        return ParseResult(objects=[], parse_ok=True, retryable=False)
    return _normalize_boxes(
        entries,
        allowed_labels=allowed_labels,
        frame_size=frame_size,
        coordinate_mode=coordinate_mode,
    )
