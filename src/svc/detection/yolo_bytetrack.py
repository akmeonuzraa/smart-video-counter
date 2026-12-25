"""YOLOv8 detection + ByteTrack tracking adapter (Ultralytics)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from svc.schemas import TrackedObject


class YoloByteTrack:
    """Stateful YOLOv8 + ByteTrack session for a single video or stream.

    Heavy imports (``ultralytics``, ``torch``) are delayed until instantiation so the
    counting engine's unit tests and the base CLI stay lightweight. Create a new
    instance for every video: ByteTrack state then starts clean without relying on
    Ultralytics internals to reset it.
    """

    def __init__(
        self,
        *,
        model_path: str | Path = "models/yolov8n.pt",
        tracker_config: str | Path = "configs/bytetrack.yaml",
        classes: Sequence[str] | None = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str | None = "auto",
        verbose: bool = False,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "Counting requires the 'count' extra. Run: uv sync --extra count"
            ) from exc

        model_file = Path(model_path)
        if not model_file.exists() and len(model_file.parts) == 1:
            model_file = Path("models") / model_file.name
        model_file.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(model_file))
        self._tracker_config = str(Path(tracker_config))
        self._imgsz = int(imgsz)
        self._conf = float(conf)
        self._iou = float(iou)
        self._device = self._resolve_device(device)
        self._verbose = verbose

        names = self._model.names
        items = names.items() if hasattr(names, "items") else enumerate(names)
        self._names: dict[int, str] = {int(index): str(name) for index, name in items}
        name_to_id = {name: index for index, name in self._names.items()}

        if classes is None:
            self.classes = sorted(set(self._names.values()))
            self._class_ids: list[int] | None = None
        else:
            requested = list(classes)
            unknown = [name for name in requested if name not in name_to_id]
            if unknown:
                preview = ", ".join(sorted(self._names.values())[:12])
                raise ValueError(
                    f"unknown YOLO classes {unknown}; model classes include: {preview}, ..."
                )
            self._class_ids = sorted({name_to_id[name] for name in requested})
            self.classes = requested

    @staticmethod
    def _resolve_device(device: str | None) -> str | None:
        if device is None:
            return None
        normalized = str(device).strip()
        if normalized == "" or normalized.lower() == "auto":
            return None
        if normalized.lower() == "cuda":
            return "0"
        return normalized

    def track(self, frame: Any, frame_index: int = 0) -> list[TrackedObject]:
        """Run detection + ByteTrack on one BGR frame (tracker state persists across calls)."""
        results = self._model.track(
            source=frame,
            persist=True,
            tracker=self._tracker_config,
            classes=self._class_ids,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            verbose=self._verbose,
        )
        if not results:
            return []
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        id_tensor = getattr(boxes, "id", None)
        if id_tensor is not None:
            track_ids = id_tensor.detach().cpu().numpy().astype(int).tolist()
        else:
            track_ids = [None] * len(class_ids)

        objects: list[TrackedObject] = []
        for row, confidence, class_id, track_id in zip(
            xyxy, confidences, class_ids, track_ids, strict=True
        ):
            label = self._names.get(int(class_id), str(int(class_id)))
            clamped_confidence = float(min(1.0, max(0.0, float(confidence))))
            objects.append(
                TrackedObject(
                    track_id=None if track_id is None else int(track_id),
                    label=label,
                    bbox=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                    confidence=clamped_confidence,
                )
            )
        return objects
