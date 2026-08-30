#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.egotom_parse import (
    filter_alt_goals,
    keyword_bad_goal,
    parse_stage1,
    parse_wrong_goals,
    transition_window_ok,
)
from egomind.source_clips import clip_stats, passes_egotom_clip_filter


def test_parse_stage1_example() -> None:
    raw = """
Transition point: 03m:18s | #C C picks a pair of scissors.

Future goal: To sew a piece of cloth.

Next actions: C picks scissors, trims the thread, and passes the thread through the needle.

C’s belief: C believes that the thread is too thick for the needle’s eye.
"""
    p = parse_stage1(raw)
    assert p is not None
    assert p["transition_rel_sec"] == 198
    assert p["gt_goal"].startswith("To sew")
    assert "thread" in p["gt_belief"]


def test_wrong_goals_and_keywords() -> None:
    raw = """
Wrong goal 1: To organize the sewing kit.
Wrong goal 2: To prepare a demonstration for class.
Wrong goal 3: To repair a torn curtain.
"""
    goals = parse_wrong_goals(raw)
    assert goals and len(goals) == 3
    assert keyword_bad_goal(goals[1])
    kept = filter_alt_goals(goals)
    assert len(kept) == 2
    assert not any("class" in g.lower() for g in kept)


def test_clip_filter() -> None:
    good = [{"narration_text": "#C C wipes the table"} for _ in range(80)]
    stats = clip_stats(good)
    ok, reason = passes_egotom_clip_filter(300.0, stats)
    assert ok, reason
    bad = good + [{"narration_text": "#C C looks #unsure"}]
    stats2 = clip_stats(bad)
    ok2, reason2 = passes_egotom_clip_filter(300.0, stats2)
    assert not ok2 and reason2 == "uncertain"
    assert transition_window_ok(180.0, 300.0)
    assert not transition_window_ok(60.0, 300.0)


if __name__ == "__main__":
    test_parse_stage1_example()
    test_wrong_goals_and_keywords()
    test_clip_filter()
    print("test_egotom_synth OK")
