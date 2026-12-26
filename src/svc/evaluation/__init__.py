"""Evaluation utilities: matching, annotation/counting metrics, speed, and reports."""

from svc.evaluation.annotation_metrics import compute_annotation_metrics
from svc.evaluation.counting_metrics import compute_counting_metrics
from svc.evaluation.matching import BoxMatch, MatchResult, box_iou, match_objects
from svc.evaluation.report import ReportResult, build_metrics, evaluate_and_report, write_report
from svc.evaluation.speed import CudaSync, environment_info, summarize_latencies, summarize_timings

__all__ = [
    "BoxMatch",
    "CudaSync",
    "MatchResult",
    "ReportResult",
    "box_iou",
    "build_metrics",
    "compute_annotation_metrics",
    "compute_counting_metrics",
    "environment_info",
    "evaluate_and_report",
    "match_objects",
    "summarize_latencies",
    "summarize_timings",
    "write_report",
]
