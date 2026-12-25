"""Latency summarization, CUDA timing synchronization, and environment capture."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import platform
import sys
from collections.abc import Sequence
from typing import Any

SPEED_STAGES: tuple[str, ...] = (
    "decode_ms",
    "track_ms",
    "count_ms",
    "pipeline_ms",
    "overlay_ms",
    "total_ms",
)


def summarize_latencies(values_ms: Sequence[float]) -> dict[str, float | int]:
    """Summarize per-frame latencies in milliseconds using nearest-rank percentiles."""
    count = len(values_ms)
    if count == 0:
        return {"frames": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    ordered = sorted(float(value) for value in values_ms)
    mean_ms = sum(ordered) / count

    def percentile(percent: float) -> float:
        rank = max(1, math.ceil(percent / 100.0 * count))
        return ordered[min(count, rank) - 1]

    return {
        "frames": count,
        "mean_ms": mean_ms,
        "p50_ms": percentile(50.0),
        "p95_ms": percentile(95.0),
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def summarize_timings(
    timings: Sequence[dict[str, float | int]],
    *,
    warmup_frames: int = 0,
    stages: Sequence[str] = SPEED_STAGES,
) -> dict[str, Any]:
    """Build a JSON-serializable speed summary for a sequence of per-frame timing rows.

    The warm-up count is capped so at least one frame is always measured. Stage ``fps``
    values are the reciprocal of that stage's mean latency per frame.
    """
    total = len(timings)
    if total == 0:
        return {
            "frames_total": 0,
            "frames_measured": 0,
            "warmup_frames_excluded": 0,
            "stages": {},
        }
    excluded = min(max(int(warmup_frames), 0), total - 1)
    measured = timings[excluded:]
    stage_stats: dict[str, dict[str, float | int]] = {}
    for stage in stages:
        values = [float(row.get(stage, 0.0)) for row in measured]
        stage_stats[stage] = summarize_latencies(values)
    return {
        "frames_total": total,
        "frames_measured": len(measured),
        "warmup_frames_excluded": excluded,
        "stages": stage_stats,
    }


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class CudaSync:
    """No-op unless PyTorch reports a usable CUDA device.

    GPU kernels are asynchronous, so timings around a model call must synchronize;
    otherwise per-frame latency is systematically under-reported.
    """

    def __init__(self) -> None:
        self._sync = None
        self.device_name: str | None = None
        if not _torch_available():
            return
        try:
            import torch

            if torch.cuda.is_available():
                self._sync = torch.cuda.synchronize
                self.device_name = torch.cuda.get_device_name(0)
        # A broken driver or CUDA install should never crash a CPU run.
        except Exception:  # pragma: no cover
            self._sync = None
            self.device_name = None

    @property
    def enabled(self) -> bool:
        return self._sync is not None

    def __call__(self) -> None:
        if self._sync is not None:
            self._sync()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Hardware and library context that must accompany any reported speed numbers."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": None,
        "packages": {
            name: _package_version(name)
            for name in (
                "torch",
                "ultralytics",
                "opencv-python",
                "opencv-python-headless",
                "numpy",
                "transformers",
                "streamlit",
            )
        },
        "gpu": None,
        "cuda": None,
    }
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:  # pragma: no cover
        pass

    if _torch_available():
        try:
            import torch

            info["cuda"] = getattr(torch.version, "cuda", None)
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            pass

    if extra:
        info.update(extra)
    return info
