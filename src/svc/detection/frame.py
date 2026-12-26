"""Single-image detection used by the Reload button of the validation app."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from svc.config import AppConfig, resolve_model_path
from svc.schemas import AnnotationObject


@lru_cache(maxsize=2)
def _load(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError("Run: uv sync --extra count --extra validate") from exc
    return YOLO(model_path)


def detect_frame(
    image_path: Path, classes: Sequence[str], config: AppConfig
) -> list[AnnotationObject]:
    """Detect every requested object on one image, as normalized boxes."""
    model_path = resolve_model_path(config.detector.model, config.project.models_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model = _load(str(model_path))
    ids = [index for index, name in model.names.items() if name in classes]
    device = None if config.detector.device == "auto" else config.detector.device
    result = model.predict(
        str(image_path),
        classes=ids,
        conf=config.detector.conf,
        iou=config.detector.iou,
        imgsz=config.detector.imgsz,
        device=device,
        verbose=False,
    )[0]
    objects = []
    for box, class_id in zip(result.boxes.xyxyn.tolist(), result.boxes.cls.tolist(), strict=True):
        x1, y1, x2, y2 = (min(1.0, max(0.0, value)) for value in box)
        if x2 > x1 and y2 > y1:
            objects.append(
                AnnotationObject(label=model.names[int(class_id)], bbox=(x1, y1, x2, y2))
            )
    return objects
