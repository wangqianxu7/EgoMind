#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.egotom_parse import transition_window_ok
from egomind.source_clips import (
    clip_stats,
    iter_full_video_streams,
    narration_density_bounds,
    passes_full_video_stream_filter,
)


def test_full_video_duration_gate() -> None:
    good = [{"narration_text": "#C C wipes the table"} for _ in range(120)]
    stats = clip_stats(good)
    ok, _ = passes_full_video_stream_filter(600.0, stats)
    assert ok
    ok2, reason2 = passes_full_video_stream_filter(240.0, stats)
    assert not ok2 and reason2 == "short_video"
    ok3, reason3 = passes_full_video_stream_filter(1500.0, stats)
    assert not ok3 and reason3 == "long_video"


def test_narration_bounds_scale() -> None:
    lo, hi = narration_density_bounds(600.0)
    assert lo == 120 and hi == 360


def test_transition_window_scales() -> None:
    assert transition_window_ok(180.0, 300.0)
    assert not transition_window_ok(120.0, 300.0)
    assert transition_window_ok(400.0, 600.0)
    assert not transition_window_ok(200.0, 600.0)


def test_iter_full_video_stream_shape() -> None:
    rec = {
        "narration_pass_2": {
            "narrations": [
                {"timestamp_sec": 10.0, "narration_text": "#C C opens a drawer"},
                {"timestamp_sec": 400.0, "narration_text": "#C C picks a tool"},
            ]
            + [{"timestamp_sec": 20.0 + i * 5, "narration_text": f"#C C acts {i}"} for i in range(118)],
            "summaries": [{"summary_text": "#Summary C works in the shop."}],
        }
    }
    streams = list(iter_full_video_streams("demo-vuid", rec, 600.0))
    assert len(streams) == 1
    s = streams[0]
    assert s["cuid"] == "demo-vuid~narration_pass_2~full"
    assert s["clip_start_time"] == 0.0
    assert s["clip_duration"] == 600.0
    assert s["stream_mode"] == "full_video"


if __name__ == "__main__":
    test_full_video_duration_gate()
    test_narration_bounds_scale()
    test_transition_window_scales()
    test_iter_full_video_stream_shape()
    print("test_full_video_streams OK")
