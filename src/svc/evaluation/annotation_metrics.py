"""Annotation quality and human-effort metrics (VLM pre-labels vs reviewed GT)."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from svc.evaluation.matching import match_objects
from svc.schemas import AnnotationObject, PrelabelFrame, ReviewStatus
from svc.validation import store


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def compute_annotation_metrics(
    data_dir: str | Path = "data",
    *,
    video_ids: Sequence[str] | None = None,
    classes: Sequence[str] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute detection-quality and effort metrics over reviewed frames.

    Frames with status ``skipped`` are excluded from matching/quality metrics but
    still counted in progress and review-time statistics. Per-frame matching is
    class-aware Hungarian matching at ``iou_threshold``. A reviewed frame without a
    matching pre-label is treated as if the VLM predicted nothing, and flagged in
    ``frames_missing_prelabel``.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be within (0, 1]")

    if video_ids is not None:
        ids = list(video_ids)
    else:
        discovered = sorted(
            set(store.discovered_prelabel_video_ids(data_dir))
            | set(store.discovered_reviewed_video_ids(data_dir))
        )
        ids = discovered

    class_order: list[str] = list(classes) if classes is not None else []
    for video_id in ids:
        for prelabel in store.list_prelabels(data_dir, video_id):
            for obj in prelabel.objects:
                if obj.label not in class_order:
                    class_order.append(obj.label)

    totals: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0} for label in class_order
    }
    matched_ious: dict[str, list[float]] = {label: [] for label in class_order}
    count_errors: dict[str, list[float]] = {label: [] for label in class_order}
    overall_count_errors: list[float] = []

    frames_reviewed = 0
    frames_evaluated = 0
    frames_skipped = 0
    frames_missing_prelabel = 0
    accepted = 0
    corrected = 0
    review_seconds_all: list[float] = []
    review_seconds_evaluated: list[float] = []
    prelabel_total = 0
    prelabel_parse_failures = 0
    per_video: dict[str, dict[str, Any]] = {}

    for video_id in ids:
        prelabels_list = store.list_prelabels(data_dir, video_id)
        prelabels: dict[int, PrelabelFrame] = {frame.frame_index: frame for frame in prelabels_list}
        prelabel_total += len(prelabels_list)
        prelabel_parse_failures += sum(1 for frame in prelabels_list if not frame.parse_ok)
        reviewed_list = store.list_reviewed(data_dir, video_id)
        video_counts = {"accepted": 0, "corrected": 0, "skipped": 0}

        for review in reviewed_list:
            frames_reviewed += 1
            review_seconds_all.append(float(review.review_seconds))
            if review.status is ReviewStatus.SKIPPED:
                frames_skipped += 1
                video_counts["skipped"] += 1
                continue
            frames_evaluated += 1
            review_seconds_evaluated.append(float(review.review_seconds))
            if review.status is ReviewStatus.ACCEPTED:
                accepted += 1
                video_counts["accepted"] += 1
            else:
                corrected += 1
                video_counts["corrected"] += 1

            prelabel = prelabels.get(review.frame_index)
            if prelabel is None:
                frames_missing_prelabel += 1
                predicted: list[AnnotationObject] = []
            else:
                predicted = list(prelabel.objects)
            for obj in [*predicted, *review.objects]:
                if obj.label not in class_order:
                    class_order.append(obj.label)
                    totals.setdefault(obj.label, {"tp": 0, "fp": 0, "fn": 0})
                    matched_ious.setdefault(obj.label, [])
                    count_errors.setdefault(obj.label, [])
            result = match_objects(predicted, review.objects, iou_threshold=iou_threshold)

            for match in result.matches:
                totals.setdefault(match.label, {"tp": 0, "fp": 0, "fn": 0})
                totals[match.label]["tp"] += 1
                matched_ious.setdefault(match.label, []).append(match.iou)
            for index in result.unmatched_pred:
                label = predicted[index].label
                totals.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
                totals[label]["fp"] += 1
            for index in result.unmatched_gt:
                label = review.objects[index].label
                totals.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
                totals[label]["fn"] += 1

            pred_by_label: dict[str, int] = {}
            for obj in predicted:
                pred_by_label[obj.label] = pred_by_label.get(obj.label, 0) + 1
            gt_by_label: dict[str, int] = {}
            for obj in review.objects:
                gt_by_label[obj.label] = gt_by_label.get(obj.label, 0) + 1
            overall_count_errors.append(float(abs(len(predicted) - len(review.objects))))
            for label in class_order:
                error = float(abs(pred_by_label.get(label, 0) - gt_by_label.get(label, 0)))
                count_errors.setdefault(label, []).append(error)

        per_video[video_id] = {
            "frames_reviewed": len(reviewed_list),
            "accepted": video_counts["accepted"],
            "corrected": video_counts["corrected"],
            "skipped": video_counts["skipped"],
            "prelabels": len(prelabels_list),
        }

    overall_totals = {"tp": 0, "fp": 0, "fn": 0}
    per_class: dict[str, dict[str, Any]] = {}
    for label in class_order:
        counts = totals.get(label, {"tp": 0, "fp": 0, "fn": 0})
        overall_totals["tp"] += counts["tp"]
        overall_totals["fp"] += counts["fp"]
        overall_totals["fn"] += counts["fn"]
        class_metric = _prf(counts["tp"], counts["fp"], counts["fn"])
        class_metric["mean_matched_iou"] = _mean(matched_ious.get(label, []))
        class_metric["count_mae"] = _mean(count_errors.get(label, []))
        class_metric["gt_boxes"] = counts["tp"] + counts["fn"]
        class_metric["pred_boxes"] = counts["tp"] + counts["fp"]
        per_class[label] = class_metric

    non_skipped = accepted + corrected
    review_seconds_mean = _mean(review_seconds_all)
    return {
        "iou_threshold": iou_threshold,
        "frames": {
            "prelabels_total": prelabel_total,
            "prelabel_parse_failures": prelabel_parse_failures,
            "reviewed_total": frames_reviewed,
            "evaluated": frames_evaluated,
            "skipped": frames_skipped,
            "missing_prelabel": frames_missing_prelabel,
        },
        "overall": {
            **_prf(overall_totals["tp"], overall_totals["fp"], overall_totals["fn"]),
            "mean_matched_iou": _mean([iou for values in matched_ious.values() for iou in values]),
            "count_mae": _mean(overall_count_errors),
        },
        "per_class": per_class,
        "human_effort": {
            "accepted_frames": accepted,
            "corrected_frames": corrected,
            "skipped_frames": frames_skipped,
            "acceptance_rate": _safe_ratio(accepted, non_skipped),
            "correction_rate": _safe_ratio(corrected, non_skipped),
            "median_review_seconds": _median(review_seconds_all),
            "mean_review_seconds": review_seconds_mean,
            "median_review_seconds_evaluated": _median(review_seconds_evaluated),
            "total_review_seconds": sum(review_seconds_all),
        },
        "per_video": per_video,
        "videos": ids,
    }
