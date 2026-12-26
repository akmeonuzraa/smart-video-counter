"""Class-aware IoU and Hungarian matching for box evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from svc.schemas import AnnotationObject


def box_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


@dataclass
class BoxMatch:
    pred_index: int
    gt_index: int
    iou: float
    label: str


@dataclass
class MatchResult:
    matches: list[BoxMatch]
    unmatched_pred: list[int]
    unmatched_gt: list[int]


def match_objects(
    predicted: Sequence[AnnotationObject],
    ground_truth: Sequence[AnnotationObject],
    *,
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Maximum-cardinality same-class matching maximizing IoU.

    Matching is done independently per class with the Hungarian algorithm on the
    ``1 - IoU`` cost matrix; pairs below ``iou_threshold`` are discarded and their
    boxes became unmatched predictions / ground truths. Prediction and GT indices
    refer to positions in the input sequences.
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "Evaluation requires the 'eval' extra. Run: uv sync --extra eval"
        ) from exc

    import numpy as np

    labels = sorted({obj.label for obj in predicted} | {obj.label for obj in ground_truth})
    matches: list[BoxMatch] = []
    unmatched_pred: list[int] = []
    unmatched_gt: list[int] = []

    for label in labels:
        pred_indices = [i for i, obj in enumerate(predicted) if obj.label == label]
        gt_indices = [i for i, obj in enumerate(ground_truth) if obj.label == label]
        if not pred_indices or not gt_indices:
            unmatched_pred.extend(pred_indices)
            unmatched_gt.extend(gt_indices)
            continue
        iou_matrix = np.zeros((len(pred_indices), len(gt_indices)), dtype=float)
        for row, pred_index in enumerate(pred_indices):
            for col, gt_index in enumerate(gt_indices):
                iou_matrix[row, col] = box_iou(
                    predicted[pred_index].bbox, ground_truth[gt_index].bbox
                )
        rows, cols = linear_sum_assignment(1.0 - iou_matrix)
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()
        for row, col in zip(rows, cols, strict=True):
            iou = float(iou_matrix[row, col])
            if iou >= iou_threshold:
                matches.append(
                    BoxMatch(
                        pred_index=pred_indices[int(row)],
                        gt_index=gt_indices[int(col)],
                        iou=iou,
                        label=label,
                    )
                )
                matched_rows.add(int(row))
                matched_cols.add(int(col))
        unmatched_pred.extend(
            pred_indices[row] for row in range(len(pred_indices)) if row not in matched_rows
        )
        unmatched_gt.extend(
            gt_indices[col] for col in range(len(gt_indices)) if col not in matched_cols
        )

    matches.sort(key=lambda match: (match.pred_index, match.gt_index))
    unmatched_pred.sort()
    unmatched_gt.sort()
    return MatchResult(matches=matches, unmatched_pred=unmatched_pred, unmatched_gt=unmatched_gt)
