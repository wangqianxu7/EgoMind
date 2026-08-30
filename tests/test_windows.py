#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.scene_mining import mine_window_events, parse_vlm_events
from egomind.windows import (
    frame_sample_times,
    get_seq_frames,
    labeling_windows,
    mean_narration_gap,
    narration_windows,
)


def test_get_seq_frames_mid_bin() -> None:
    assert get_seq_frames(8, 8) == list(range(8))
    assert get_seq_frames(4, 8) == list(range(4))
    idxs = get_seq_frames(40, 8)
    assert len(idxs) == 8
    assert idxs[0] < idxs[-1]
    assert idxs[0] >= 0 and idxs[-1] < 40


def test_frame_sample_times_two_fps() -> None:
    times = frame_sample_times(10.0, 14.0, sample_fps=2.0, max_frames=8)
    assert len(times) == 8
    assert times[0] == 10.25
    assert times[-1] == 13.75
    long = frame_sample_times(0.0, 20.0, sample_fps=2.0, max_frames=8)
    assert len(long) == 8
    assert 0.0 <= long[0] < long[-1] < 20.0
    short = frame_sample_times(40.0, 42.0, sample_fps=2.0, max_frames=8)
    assert 1 <= len(short) <= 4


def test_narration_windows_center_and_skip() -> None:
    recs = [
        {"t_rel": 20.0, "text": "#C C walks towards the table"},
        {"t_rel": 40.0, "text": "#C C opens the refrigerator"},
        {"t_rel": 62.0, "text": "#C C takes a bottle of milk"},
        {"t_rel": 90.0, "text": "#C C pours milk into a bowl"},
        {"t_rel": 140.0, "text": "#C C looks #unsure", "uncertain": True},
        {"t_rel": 160.0, "text": "#O A man sits down"},
    ]
    wins = narration_windows(recs, 300.0, alpha=4.9, min_window_sec=2.0, max_window_sec=8.0)
    stamps = [round(w["stamp"], 1) for w in wins]
    assert 40.0 in stamps
    assert 20.0 not in stamps
    assert 140.0 not in stamps
    assert 160.0 not in stamps
    beta = mean_narration_gap(recs)
    width = min(8.0, max(2.0, beta / 4.9))
    fridge = next(w for w in wins if abs(w["stamp"] - 40.0) < 1e-6)
    assert abs((fridge["t1"] - fridge["t0"]) - width) < 0.05
    assert fridge["t0"] < 40.0 < fridge["t1"]


def test_nearby_narrations_merge() -> None:
    recs = [
        {"t_rel": 40.0, "text": "#C C opens the refrigerator"},
        {"t_rel": 41.5, "text": "#C C takes a bottle of milk"},
    ]
    wins = narration_windows(
        recs, 120.0, alpha=4.9, min_window_sec=4.0, max_window_sec=8.0, merge_gap=1.0
    )
    assert len(wins) == 1
    assert "opens" in wins[0]["narration"] and "takes" in wins[0]["narration"]


def test_labeling_windows_modes() -> None:
    recs = [{"t_rel": 40.0, "text": "#C C opens the refrigerator"}]
    narr = labeling_windows(recs, 300.0, {"window_mode": "narration"})
    assert len(narr) == 1
    slide = labeling_windows(recs, 30.0, {"window_mode": "sliding", "window_sec": 8.0, "overlap_sec": 2.0})
    assert len(slide) >= 4
    assert slide[0] == (0.0, 8.0)


def test_parse_vlm_keeps_spatial() -> None:
    raw = """{"events":[{"start":40.1,"end":43.0,"actor":"C","action":"opens the white refrigerator","objects":["refrigerator"],"state_before":"closed","state_after":"open","visibility":0.9,"uncertain":false,"spatial":"front-left of C"}]}"""
    evs = parse_vlm_events(raw, (38.0, 46.0), "clip", 0)
    assert len(evs) == 1
    assert evs[0]["spatial"] == "front-left of C"
    assert evs[0]["source"] == "vlm"


def test_mine_prompt_lists_frame_times() -> None:
    seen = {}

    def fake_complete(_client, prompt, **kwargs):
        seen["prompt"] = prompt
        return '{"events":[]}'

    mine_window_events(
        None,
        fake_complete,
        narrations="40.0s | #C C opens the refrigerator",
        t0=38.0,
        t1=42.0,
        cuid="clip",
        idx=0,
        frame_times=[38.25, 38.75, 39.25, 39.75],
    )
    assert "38.2" in seen["prompt"]
    assert "first-person" in seen["prompt"] or "egocentric" in seen["prompt"]
    assert "Do not caption frame by frame" in seen["prompt"]


if __name__ == "__main__":
    test_get_seq_frames_mid_bin()
    test_frame_sample_times_two_fps()
    test_narration_windows_center_and_skip()
    test_nearby_narrations_merge()
    test_labeling_windows_modes()
    test_parse_vlm_keeps_spatial()
    test_mine_prompt_lists_frame_times()
    print("test_windows OK")
