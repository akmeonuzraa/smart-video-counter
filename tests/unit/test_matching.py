from __future__ import annotations

import pytest

from svc.evaluation.matching import box_iou, match_objects
from svc.schemas import AnnotationObject

pytest.importorskip("scipy")


def _obj(label: str, bbox: tuple[float, float, float, float]) -> AnnotationObject:
    return AnnotationObject(label=label, bbox=bbox)


def test_box_iou_basic_cases() -> None:
    assert box_iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1.0)
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert box_iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(2.0 / 6.0)
    assert box_iou((0, 0, 0, 1), (0, 0, 1, 1)) == 0.0


def test_match_objects_same_class_hungarian_prefers_best_iou() -> None:
    pred = [
        _obj("person", (0.0, 0.0, 0.4, 0.4)),
        _obj("person", (0.5, 0.5, 0.9, 0.9)),
    ]
    gt = [
        _obj("person", (0.52, 0.5, 0.92, 0.9)),
        _obj("person", (0.01, 0.0, 0.41, 0.4)),
    ]
    result = match_objects(pred, gt, iou_threshold=0.5)
    assert len(result.matches) == 2
    pairs = {(match.pred_index, match.gt_index) for match in result.matches}
    assert pairs == {(0, 1), (1, 0)}
    assert all(match.iou > 0.9 for match in result.matches)
    assert result.unmatched_pred == [] and result.unmatched_gt == []


def test_match_objects_class_mismatch_and_threshold() -> None:
    pred = [
        _obj("person", (0.0, 0.0, 0.4, 0.4)),
        _obj("car", (0.5, 0.5, 0.8, 0.8)),
        _obj("person", (0.8, 0.8, 0.95, 0.95)),
    ]
    gt = [
        _obj("car", (0.0, 0.0, 0.4, 0.4)),  # same box, wrong class: no match
        _obj("car", (0.505, 0.5, 0.805, 0.8)),  # TP for car
        _obj("person", (0.8, 0.8, 0.9, 0.9)),  # IoU too low for pred 2
    ]
    result = match_objects(pred, gt, iou_threshold=0.5)
    assert [(m.pred_index, m.gt_index, m.label) for m in result.matches] == [(1, 1, "car")]
    assert result.unmatched_pred == [0, 2]
    assert result.unmatched_gt == [0, 2]


def test_match_objects_threshold_is_inclusive() -> None:
    pred = [_obj("car", (0.0, 0.0, 1.0, 1.0))]
    gt = [_obj("car", (0.0, 0.0, 0.5, 1.0))]  # IoU exactly 0.5
    at = match_objects(pred, gt, iou_threshold=0.5)
    assert len(at.matches) == 1 and at.matches[0].iou == pytest.approx(0.5)
    above = match_objects(pred, gt, iou_threshold=0.51)
    assert above.matches == []
    assert above.unmatched_pred == [0] and above.unmatched_gt == [0]
