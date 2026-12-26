"""Counting-error metrics: predictions vs human-verified count ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from svc.schemas import CountResult, VideoManifest
from svc.validation import store


def _class_counts(counts: dict[str, Any], line_id: str, label: str) -> tuple[int, int, int]:
    per_line = counts.get(line_id, {})
    class_count = per_line.get(label)
    if class_count is None:
        return 0, 0, 0
    in_count = int(class_count.in_count)
    out_count = int(class_count.out_count)
    return in_count, out_count, in_count + out_count


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def compute_counting_metrics(
    data_dir: str | Path = "data",
    *,
    manifest: VideoManifest | None = None,
    video_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate predicted counts against ``data/ground_truth/counts/<id>.json``.

    Unit of evaluation is ``(clip, class)`` on the primary line. Zero ground truth is
    handled without dividing by zero (``relative_error`` is ``None``). Direction match
    requires both ``in`` and ``out`` counts to match for the class. Clips with ground
    truth but no prediction, or predictions without ground truth, are listed under
    ``missing`` rather than silently dropped.
    """
    gt_ids = set(store.list_count_ground_truth_ids(data_dir))
    if video_ids is not None:
        gt_ids &= set(video_ids)
    entries = {entry.id: entry for entry in manifest.videos} if manifest is not None else {}

    pair_rows: list[dict[str, Any]] = []
    per_clip: dict[str, dict[str, Any]] = {}
    missing_predictions: list[str] = []
    missing_ground_truth: list[str] = []

    for video_id in sorted(gt_ids):
        gt = store.load_count_ground_truth(data_dir, video_id)
        if gt is None:
            continue
        entry = entries.get(video_id)
        if manifest is not None and entry is None:
            missing_ground_truth.append(video_id)
            continue
        prediction: CountResult | None = store.load_counts(data_dir, video_id)
        if prediction is None:
            missing_predictions.append(video_id)
            continue

        line_id = entry.primary_line if entry is not None and entry.primary_line else None
        if line_id is None:
            line_id = next(iter(gt.counts), "main")
        labels: list[str] = []
        if entry is not None:
            labels.extend(entry.classes)
        for source in (gt.counts.get(line_id, {}), prediction.counts.get(line_id, {})):
            for label in source:
                if label not in labels:
                    labels.append(label)

        clip_rows: list[dict[str, Any]] = []
        for label in labels:
            pred_in, pred_out, pred_total = _class_counts(prediction.counts, line_id, label)
            gt_in, gt_out, gt_total = _class_counts(gt.counts, line_id, label)
            signed_error = pred_total - gt_total
            abs_error = abs(signed_error)
            row = {
                "video_id": video_id,
                "line_id": line_id,
                "label": label,
                "pred_in": pred_in,
                "pred_out": pred_out,
                "pred_total": pred_total,
                "gt_in": gt_in,
                "gt_out": gt_out,
                "gt_total": gt_total,
                "signed_error": signed_error,
                "abs_error": abs_error,
                "relative_error": _safe_ratio(abs_error, gt_total),
                "direction_exact_match": pred_in == gt_in and pred_out == gt_out,
                "exact_match": pred_total == gt_total,
                "within_1": abs_error <= 1,
                "mode_match": prediction.mode == gt.mode,
            }
            pair_rows.append(row)
            clip_rows.append(row)

        per_clip[video_id] = {
            "line_id": line_id,
            "mode_pred": prediction.mode.value,
            "mode_gt": gt.mode.value,
            "pairs": clip_rows,
            "total_pred": sum(row["pred_total"] for row in clip_rows),
            "total_gt": sum(row["gt_total"] for row in clip_rows),
            "total_abs_error": sum(row["abs_error"] for row in clip_rows),
        }

    for candidate in store.discovered_prelabel_video_ids(data_dir):
        if candidate not in gt_ids and store.load_counts(data_dir, candidate) is not None:
            missing_ground_truth.append(candidate)
    # Include clips with predictions discovered in outputs that have no GT.
    outputs_root = Path(data_dir) / "outputs"
    if outputs_root.is_dir():
        for child in sorted(outputs_root.iterdir()):
            if not child.is_dir() or child.name == "gt_preview":
                continue
            if (
                child.name not in gt_ids
                and (child / "counts.json").is_file()
                and child.name not in missing_ground_truth
            ):
                missing_ground_truth.append(child.name)

    total_abs = sum(row["abs_error"] for row in pair_rows)
    total_gt = sum(row["gt_total"] for row in pair_rows)
    n_pairs = len(pair_rows)
    overall = {
        "pairs": n_pairs,
        "clips": len(per_clip),
        "mae": _mean([float(row["abs_error"]) for row in pair_rows]),
        "wape": _safe_ratio(total_abs, total_gt),
        "exact_match_rate": _safe_ratio(
            float(sum(1 for row in pair_rows if row["exact_match"])), n_pairs
        ),
        "within_1_rate": _safe_ratio(
            float(sum(1 for row in pair_rows if row["within_1"])), n_pairs
        ),
        "direction_exact_match_rate": _safe_ratio(
            float(sum(1 for row in pair_rows if row["direction_exact_match"])), n_pairs
        ),
        "total_abs_error": total_abs,
        "total_gt": total_gt,
        "total_pred": sum(row["pred_total"] for row in pair_rows),
        "total_signed_error": sum(row["signed_error"] for row in pair_rows),
    }
    return {
        "overall": overall,
        "per_clip": per_clip,
        "pairs": pair_rows,
        "missing": {
            "predictions": sorted(set(missing_predictions)),
            "ground_truth": sorted(set(missing_ground_truth)),
        },
    }
