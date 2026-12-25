from __future__ import annotations

import pytest

from svc.evaluation.speed import summarize_latencies, summarize_timings


def test_summarize_latencies_nearest_rank_percentiles() -> None:
    summary = summarize_latencies([10.0, 20.0, 30.0, 40.0, 50.0])
    assert summary["frames"] == 5
    assert summary["mean_ms"] == pytest.approx(30.0)
    assert summary["p50_ms"] == 30.0
    assert summary["p95_ms"] == 50.0
    assert summary["fps"] == pytest.approx(1000.0 / 30.0)


def test_summarize_latencies_empty() -> None:
    assert summarize_latencies([]) == {
        "frames": 0,
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "fps": 0.0,
    }


def test_summarize_timings_excludes_warmup_and_caps_below_total() -> None:
    rows = [
        {
            "decode_ms": 1.0,
            "track_ms": 100.0,
            "count_ms": 1.0,
            "pipeline_ms": 101.0,
            "total_ms": 102.0,
        },
        {
            "decode_ms": 2.0,
            "track_ms": 10.0,
            "count_ms": 2.0,
            "pipeline_ms": 12.0,
            "total_ms": 14.0,
        },
        {
            "decode_ms": 4.0,
            "track_ms": 20.0,
            "count_ms": 3.0,
            "pipeline_ms": 23.0,
            "total_ms": 27.0,
        },
    ]
    summary = summarize_timings(rows, warmup_frames=1)
    assert summary["frames_total"] == 3
    assert summary["frames_measured"] == 2
    assert summary["warmup_frames_excluded"] == 1
    pipeline = summary["stages"]["pipeline_ms"]
    assert pipeline["frames"] == 2
    assert pipeline["mean_ms"] == pytest.approx(17.5)
    assert pipeline["p50_ms"] == 12.0
    assert pipeline["p95_ms"] == 23.0
    assert pipeline["fps"] == pytest.approx(1000.0 / 17.5)

    # A warmup larger than the clip must still leave one measured frame.
    capped = summarize_timings(rows, warmup_frames=99)
    assert capped["frames_measured"] == 1
    assert capped["warmup_frames_excluded"] == 2
    assert capped["stages"]["track_ms"]["mean_ms"] == 20.0


def test_summarize_timings_empty() -> None:
    summary = summarize_timings([], warmup_frames=5)
    assert summary["frames_total"] == 0
    assert summary["frames_measured"] == 0
    assert summary["stages"] == {}
