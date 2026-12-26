"""Versioned prompts for Qwen-VL box pre-labeling."""

from __future__ import annotations

from collections.abc import Sequence

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are a precise visual annotation assistant. You only output valid JSON objects "
    "matching the requested schema, with no markdown, comments, or prose."
)


def build_user_prompt(labels: Sequence[str]) -> str:
    """Prompt asking Qwen2.5-VL for normalized-1000 boxes of the target classes."""
    label_list = ", ".join(labels)
    schema = '{"objects": [{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}]}'
    return (
        "Annotate every visible instance of these target classes in this image: "
        f"{label_list}.\n"
        "Return ONLY one JSON object (no markdown fence, no explanation) with this schema:\n"
        f"{schema}\n"
        "Rules:\n"
        "- label must be exactly one of the target class names above.\n"
        "- bbox_2d coordinates are integers on a 0-1000 scale relative to the full image: "
        "x along width, y along height, origin at the top-left.\n"
        "- Each box must satisfy x1 < x2 and y1 < y2 and tightly cover one object, "
        "including partially visible or occluded objects that are clearly identifiable.\n"
        "- Include one entry per object; do not duplicate an object and do not add other classes.\n"
        '- If there are no target objects, return {"objects": []}.\n'
    )


def build_repair_prompt(labels: Sequence[str], *, reason: str = "") -> str:
    """Bounded follow-up prompt used once when the first response cannot be parsed."""
    label_list = ", ".join(labels)
    schema = '{"objects": [{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}]}'
    prefix = (
        f"The previous answer was rejected ({reason}). "
        if reason
        else "The previous answer was rejected. "
    )
    return (
        f"{prefix}Return ONLY a valid JSON object in exactly this schema:\n"
        f"{schema}\n"
        f"Allowed labels: {label_list}. Coordinates are integers in [0, 1000]. "
        "No markdown and no prose."
    )
