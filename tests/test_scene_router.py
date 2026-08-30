#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.scene_mining import (
    build_scene_candidates,
    events_from_narrations,
    merge_events,
    rule_scores,
)


def _clip() -> dict:
    recs = [
        {"t_rel": 20.0, "text": "#C C walks towards the table"},
        {"t_rel": 40.0, "text": "#C C opens the refrigerator"},
        {"t_rel": 62.0, "text": "#C C takes a bottle of milk"},
        {"t_rel": 90.0, "text": "#C C pours milk into a bowl"},
        {"t_rel": 140.0, "text": "#C C looks #unsure"},
    ]
    return {
        "cuid": "demo~narration_pass_1~full",
        "vuid": "demo",
        "clip_duration": 300.0,
        "narration_records": recs,
        "uncertain_intervals": [[135.0, 145.0]],
    }


def test_rule_scores_prefer_goal_directed() -> None:
    open_fridge = {"start": 40, "end": 46, "action": "opens the refrigerator", "objects": ["refrigerator"], "visibility": 0.9, "state_after": "open"}
    take_milk = {"start": 62, "end": 68, "action": "takes a bottle of milk", "objects": ["milk"], "visibility": 0.9}
    walk = {"start": 20, "end": 24, "action": "walks towards the table", "objects": [], "visibility": 0.3}
    scores = rule_scores(open_fridge, take_milk, walk)
    assert scores["explanatory"] > scores["descriptive"] or scores["explanatory"] >= 0.6
    assert scores["predictive"] >= 0.6
    walk_scores = rule_scores(walk, open_fridge, None)
    assert walk_scores["descriptive"] < 0.4


def test_uncertain_scenes_are_skipped() -> None:
    clip = _clip()
    events = events_from_narrations(clip["narration_records"], 300.0, cuid=clip["cuid"])
    scenes = build_scene_candidates(clip, events=events, threshold=0.55)
    mids = [0.5 * (s["start"] + s["end"]) for s in scenes if s.get("selected_types")]
    assert all(not (135 <= m <= 145) for m in mids)
    selected = [s for s in scenes if s.get("selected_types")]
    assert selected
    assert all(s.get("evidence_intervals") for s in selected)
    assert any("explanatory" in s["selected_types"] or "predictive" in s["selected_types"] for s in selected)


def test_merge_overlapping_same_action() -> None:
    evs = [
        {"event_id": "a", "start": 40.0, "end": 50.0, "action": "opens the refrigerator", "objects": ["refrigerator"], "visibility": 0.7, "uncertain": False},
        {"event_id": "b", "start": 44.0, "end": 54.0, "action": "opens refrigerator door", "objects": ["door"], "visibility": 0.8, "uncertain": False},
    ]
    merged = merge_events(evs, merge_iou=0.3)
    assert len(merged) == 1
    assert merged[0]["end"] >= 52.0


if __name__ == "__main__":
    test_rule_scores_prefer_goal_directed()
    test_uncertain_scenes_are_skipped()
    test_merge_overlapping_same_action()
    print("test_scene_router OK")
