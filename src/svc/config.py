"""YAML configuration and manifest loading."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from svc.schemas import AnchorMode, CountingMode, VideoManifest

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_MANIFEST_PATH = Path("data/manifests/videos.yaml")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Section):
    seed: int = 42
    data_dir: str = "data"
    reports_dir: str = "reports"
    models_dir: str = "models"


class VideoConfig(_Section):
    sample_every_s: float = Field(default=1.0, gt=0.0)


class DetectorConfig(_Section):
    model: str = "yolov8n.pt"
    imgsz: int = Field(default=640, gt=0)
    conf: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    classes: list[str] = Field(default_factory=lambda: ["person", "car"], min_length=1)
    device: str = "auto"


class TrackerConfig(_Section):
    config: str = "configs/bytetrack.yaml"


class CountingConfig(_Section):
    mode: CountingMode = CountingMode.UNIQUE
    anchor: AnchorMode = AnchorMode.BOTTOM_CENTER
    per_class_anchor: dict[str, AnchorMode] = Field(default_factory=dict)
    hysteresis_px: float = Field(default=8.0, gt=0.0)
    min_confirm_frames: int = Field(default=2, ge=1)
    min_track_age: int = Field(default=3, ge=1)


class OutputConfig(_Section):
    save_overlay: bool = True
    draw_confidence: bool = False
    crf: int = Field(default=23, ge=0, le=51)
    preset: str = "veryfast"


class BenchmarkConfig(_Section):
    warmup_frames: int = Field(default=10, ge=0)


class AnnotateConfig(_Section):
    vlm_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    prompt_version: str = "v1"
    max_new_tokens: int = Field(default=1024, gt=0)
    seed: int = 42
    sample_every_s: float = Field(default=2.0, gt=0.0)
    coordinate_mode: Literal["auto", "pixel", "normalized_1000", "normalized_float"] = (
        "normalized_1000"
    )
    device: str = "auto"
    quantization: Literal["auto", "none", "4bit"] = "auto"
    max_pixels: int = Field(default=640 * 28 * 28, gt=0)
    min_pixels: int = Field(default=256 * 28 * 28, gt=0)

    @model_validator(mode="after")
    def _min_pixels_not_above_max(self) -> Self:
        if self.min_pixels > self.max_pixels:
            raise ValueError("annotate.min_pixels must be <= annotate.max_pixels")
        return self


class AppConfig(_Section):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    counting: CountingConfig = Field(default_factory=CountingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    annotate: AnnotateConfig = Field(default_factory=AnnotateConfig)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate an application config YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in config file {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"config file {config_path} must contain a YAML mapping")
    return AppConfig.model_validate(raw)


def resolve_model_path(model: str, models_dir: str | Path = "models") -> Path:
    """Place bare weight names under ``models_dir`` so downloads never litter the repo root.

    Paths that already contain a directory component (or are absolute) are returned
    unchanged.
    """
    path = Path(model)
    if path.is_absolute() or len(path.parts) > 1:
        return path
    return Path(models_dir) / path.name


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> VideoManifest:
    """Load and validate the benchmark video manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest file not found: {manifest_path}")
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in manifest file {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"manifest file {manifest_path} must contain a YAML mapping")
    return VideoManifest.model_validate(raw)
