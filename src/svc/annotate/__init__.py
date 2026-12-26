"""Annotation pipeline: deterministic frame sampling and VLM pre-labeling."""

from svc.annotate.parser import ParseResult, extract_objects_payload, parse_objects
from svc.annotate.prompts import PROMPT_VERSION, build_repair_prompt, build_user_prompt
from svc.annotate.sampler import (
    SampleVideoResult,
    frame_indices_for_duration,
    load_sample_index,
    resolve_sample_image_paths,
    sample_manifest,
    sample_video,
)
from svc.annotate.vlm_labeler import (
    LabelDraft,
    Labeler,
    PrelabelVideoResult,
    QwenVLLabeler,
    prelabel_video,
)

__all__ = [
    "PROMPT_VERSION",
    "LabelDraft",
    "Labeler",
    "ParseResult",
    "PrelabelVideoResult",
    "QwenVLLabeler",
    "SampleVideoResult",
    "build_repair_prompt",
    "build_user_prompt",
    "extract_objects_payload",
    "frame_indices_for_duration",
    "load_sample_index",
    "parse_objects",
    "prelabel_video",
    "resolve_sample_image_paths",
    "sample_manifest",
    "sample_video",
]
