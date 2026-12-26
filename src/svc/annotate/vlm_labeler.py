"""Qwen2.5-VL pre-labeling wrapper with provenance, timing, and bounded repair."""

from __future__ import annotations

import gc
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from svc.annotate.parser import ParseResult, parse_objects
from svc.annotate.prompts import (
    SYSTEM_PROMPT,
    build_repair_prompt,
    build_user_prompt,
)
from svc.annotate.sampler import load_sample_index, resolve_sample_image_paths
from svc.config import AnnotateConfig
from svc.evaluation.speed import environment_info
from svc.schemas import AnnotationObject, PrelabelFrame, PrelabelSource, VideoManifestEntry


@dataclass
class LabelDraft:
    """Raw output + parsed proposals for one image."""

    objects: list[AnnotationObject]
    raw_response: str
    parse_ok: bool
    latency_s: float
    retries: int = 0
    coordinate_mode: str | None = None
    notes: list[str] | None = None


class Labeler(Protocol):
    """Anything that can turn one image into box proposals (e.g. a test double)."""

    model_id: str
    revision: str | None
    quantization: str
    device_label: str

    def prelabel_image(
        self,
        image_path: str | Path,
        *,
        labels: Sequence[str],
        frame_size: tuple[int, int],
    ) -> LabelDraft: ...

    def close(self) -> None: ...


def resolve_device(requested: str | None) -> str:
    """Resolve ``auto``/``cuda``/``cpu``/``0`` to a torch device string."""
    import torch

    value = (requested or "auto").strip().lower()
    if value in ("", "auto"):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if value == "cpu":
        return "cpu"
    if value.startswith("cuda"):
        if not torch.cuda.is_available():
            if requested and requested.lower() == "auto":  # pragma: no cover
                return "cpu"
            raise RuntimeError(
                "CUDA was requested for VLM pre-labeling but torch.cuda.is_available() is False. "
                "Install a CUDA build of PyTorch or set annotate.device: cpu."
            )
        return value
    if value.isdigit():
        index = int(value)
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {index} was requested but torch.cuda.is_available() is False."
            )
        return f"cuda:{index}"
    return value


def resolve_quantization(requested: str, device: str) -> str:
    """Choose 4-bit vs none; ``auto`` uses 4-bit on CUDA only when bitsandbytes exists."""
    if requested == "none":
        return "none"
    if requested == "4bit":
        if not device.startswith("cuda"):
            raise RuntimeError("4-bit quantization requires a CUDA device (bitsandbytes).")
        return "4bit"
    if device.startswith("cuda"):
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            return "none"
        return "4bit"
    return "none"


class QwenVLLabeler:
    """Lazy wrapper around ``Qwen/Qwen2.5-VL-3B-Instruct`` and qwen-vl-utils."""

    def __init__(self, config: AnnotateConfig, *, max_retries: int = 1) -> None:
        self._config = config
        self._max_retries = max(0, int(max_retries))
        self.model_id = config.vlm_model
        self.revision: str | None = None
        self.quantization: str = "none"
        self.device_label: str = "cpu"
        self._device: str | None = None
        self._model: Any = None
        self._processor: Any = None

    # ------------------------------------------------------------------ loading

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "VLM pre-labeling requires the 'annotate' extra. Run: uv sync --extra annotate"
            ) from exc

        self._device = resolve_device(self._config.device)
        self.device_label = self._device
        self.quantization = resolve_quantization(self._config.quantization, self._device)

        dtype: Any
        if self._device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        model_kwargs: dict[str, Any] = {"local_files_only": False}
        if self.quantization == "4bit":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "bitsandbytes/transformers do not expose BitsAndBytesConfig"
                ) from exc
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = {"": self._device}
            model_kwargs["dtype"] = compute_dtype
        else:
            model_kwargs["dtype"] = dtype

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, **model_kwargs
        )
        if self.quantization != "4bit":
            self._model.to(self._device)
        self._model.eval()
        self.revision = getattr(self._model.config, "_commit_hash", None) or getattr(
            self._processor, "_commit_hash", None
        )

    def close(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ generation

    def _generate(self, messages: list[dict[str, Any]]) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        processor = self._processor
        model = self._model
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        device = getattr(model, "device", None) or self._device
        if device is not None:
            inputs = inputs.to(device)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": int(self._config.max_new_tokens),
            "do_sample": False,
            "use_cache": True,
        }
        pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            generation_kwargs["pad_token_id"] = pad_token_id
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **generation_kwargs)
        input_len = inputs["input_ids"].shape[1]
        generated = output_ids[:, input_len:]
        decoded = processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0] if decoded else ""

    def _messages(self, image_path: str | Path, labels: Sequence[str]) -> list[dict[str, Any]]:
        image_content = {
            "type": "image",
            "image": str(image_path),
            "min_pixels": self._config.min_pixels,
            "max_pixels": self._config.max_pixels,
        }
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    image_content,
                    {"type": "text", "text": build_user_prompt(labels)},
                ],
            },
        ]

    def prelabel_image(
        self,
        image_path: str | Path,
        *,
        labels: Sequence[str],
        frame_size: tuple[int, int],
    ) -> LabelDraft:
        self.load()
        import torch

        torch.manual_seed(int(self._config.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(self._config.seed))
        started = time.perf_counter()
        messages = self._messages(image_path, labels)
        raw = self._generate(messages)
        result: ParseResult = parse_objects(
            raw,
            allowed_labels=labels,
            frame_size=frame_size,
            coordinate_mode=self._config.coordinate_mode,
        )
        retries = 0
        while not result.parse_ok and result.retryable and retries < self._max_retries:
            retries += 1
            reason = "; ".join(result.notes[:3])
            repair_messages = [
                *messages,
                {"role": "assistant", "content": [{"type": "text", "text": raw}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_repair_prompt(labels, reason=reason)}
                    ],
                },
            ]
            raw = self._generate(repair_messages)
            result = parse_objects(
                raw,
                allowed_labels=labels,
                frame_size=frame_size,
                coordinate_mode=self._config.coordinate_mode,
            )
        latency_s = time.perf_counter() - started
        return LabelDraft(
            objects=result.objects,
            raw_response=raw,
            parse_ok=result.parse_ok,
            latency_s=latency_s,
            retries=retries,
            coordinate_mode=result.coordinate_mode,
            notes=list(result.notes),
        )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8", newline="\n")
    temp_path.replace(path)


def _percentile(values: Sequence[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100.0 * len(ordered)))
    return ordered[min(len(ordered), rank) - 1]


def _vram_peak_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:  # pragma: no cover
        return None


@dataclass
class PrelabelVideoResult:
    video_id: str
    frames_total: int
    frames_written: int
    frames_skipped: int
    parse_failures: int
    output_dir: Path
    run_path: Path
    latencies_s: list[float]
    mean_latency_s: float
    median_latency_s: float


def prelabel_video(
    entry: VideoManifestEntry,
    *,
    data_dir: str | Path = "data",
    annotate_config: AnnotateConfig,
    overwrite: bool = False,
    limit: int | None = None,
    labeler: Labeler | None = None,
    verbose: bool = True,
    extra_run_info: dict[str, Any] | None = None,
) -> PrelabelVideoResult:
    """Pre-label every sampled frame of one clip and write immutable prelabels.

    Existing prelabel files are left untouched unless ``overwrite=True``. One labeler
    instance is reused across frames so the VLM loads once per call.
    """
    video_id = entry.id
    frames_dir = Path(data_dir) / "frames" / video_id
    index = load_sample_index(frames_dir / "samples.json")
    resolved = resolve_sample_image_paths(index, data_dir)
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        resolved = resolved[:limit]

    output_dir = Path(data_dir) / "prelabels" / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    owns_labeler = labeler is None
    active_labeler: Labeler = labeler if labeler is not None else QwenVLLabeler(annotate_config)
    latencies: list[float] = []
    frames_written = 0
    frames_skipped = 0
    parse_failures = 0
    started_all = time.perf_counter()
    try:
        for sample, image_path in resolved:
            destination = output_dir / f"{sample.frame_index:06d}.json"
            if destination.exists() and not overwrite:
                frames_skipped += 1
                continue
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"sampled frame missing for {sample.sample_id}: {image_path}. "
                    "Re-run `svc sample`."
                )
            draft = active_labeler.prelabel_image(
                image_path,
                labels=entry.classes,
                frame_size=sample.frame_size,
            )
            latency_s = round(float(draft.latency_s), 4)
            latencies.append(float(draft.latency_s))
            if not draft.parse_ok:
                parse_failures += 1
            frame = PrelabelFrame(
                sample_id=sample.sample_id,
                video_id=video_id,
                frame_index=sample.frame_index,
                timestamp_s=sample.timestamp_s,
                image=sample.image,
                frame_size=sample.frame_size,
                source=PrelabelSource(
                    model=active_labeler.model_id,
                    revision=active_labeler.revision,
                    prompt_version=annotate_config.prompt_version,
                    seed=annotate_config.seed,
                    quantization=active_labeler.quantization,
                    latency_s=latency_s,
                    device=active_labeler.device_label,
                    coordinate_mode=draft.coordinate_mode or annotate_config.coordinate_mode,
                    retries=draft.retries,
                ),
                parse_ok=draft.parse_ok,
                objects=draft.objects,
                raw_response=draft.raw_response,
            )
            _atomic_write_text(destination, frame.model_dump_json(indent=2) + "\n")
            frames_written += 1
            if verbose:
                status = "ok" if draft.parse_ok else "PARSE-FAIL"
                print(
                    f"[{video_id}] frame {sample.frame_index:6d} "
                    f"{len(draft.objects):2d} boxes {latency_s:6.2f}s {status}"
                )
    finally:
        if owns_labeler:
            active_labeler.close()

    mean_latency = statistics.fmean(latencies) if latencies else 0.0
    median_latency = statistics.median(latencies) if latencies else 0.0
    run_info: dict[str, Any] = {
        "schema_version": 1,
        "video_id": video_id,
        "model": active_labeler.model_id,
        "revision": active_labeler.revision,
        "prompt_version": annotate_config.prompt_version,
        "seed": annotate_config.seed,
        "quantization": active_labeler.quantization,
        "device": active_labeler.device_label,
        "coordinate_mode": annotate_config.coordinate_mode,
        "max_pixels": annotate_config.max_pixels,
        "sample_every_s": index.sample_every_s,
        "frames_total": len(resolved),
        "frames_written": frames_written,
        "frames_skipped": frames_skipped,
        "parse_failures": parse_failures,
        "timings_s": {
            "processed": len(latencies),
            "mean": round(mean_latency, 4),
            "median": round(median_latency, 4),
            "p95": round(_percentile(latencies, 95), 4),
            "min": round(min(latencies), 4) if latencies else 0.0,
            "max": round(max(latencies), 4) if latencies else 0.0,
            "wall": round(time.perf_counter() - started_all, 4),
        },
        "peak_vram_mb": _vram_peak_mb(),
        "environment": environment_info(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    if extra_run_info:
        run_info.update(extra_run_info)
    run_path = output_dir / "run.json"
    _atomic_write_text(run_path, _json_dumps(run_info))
    return PrelabelVideoResult(
        video_id=video_id,
        frames_total=len(resolved),
        frames_written=frames_written,
        frames_skipped=frames_skipped,
        parse_failures=parse_failures,
        output_dir=output_dir,
        run_path=run_path,
        latencies_s=latencies,
        mean_latency_s=mean_latency,
        median_latency_s=median_latency,
    )


def _json_dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
