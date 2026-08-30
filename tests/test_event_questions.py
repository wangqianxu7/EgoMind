#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.questions import is_generic_action, questions_for_clip, select_events, space_stream_questions


def _clip() -> dict:
    recs = []
    actions = [
        (12, "#C C picks a paint brush"),
        (20, "#C C walks towards the table"),
        (35, "#C C dips the paint brush in water"),
        (55, "#C C rubs the paint brush on the paint"),
        (80, "#C C draws on the canvas"),
        (110, "#C C looks around"),
        (140, "#C C picks scissors"),
        (165, "#C C trims the thread"),
        (190, "#C C passes the thread through the needle"),
        (220, "#C C sews a piece of cloth"),
        (260, "#C C puts the scissors down"),
    ]
    for t, text in actions:
        recs.append({"t_rel": float(t), "text": text})
    return {
        "cuid": "demo~pass_1~0",
        "vuid": "demo",
        "clip_duration": 300.0,
        "narration_records": recs,
    }


def test_generic_and_spacing() -> None:
    assert is_generic_action("#C C walks towards the table")
    assert is_generic_action("#C C looks around")
    assert not is_generic_action("#C C dips the paint brush in water")
    events = select_events(_clip()["narration_records"], 300.0)
    assert all(not is_generic_action(e["text"]) for e in events)
    ts = [e["t"] for e in events]
    assert ts == sorted(ts)
    assert all(b - a >= 18 for a, b in zip(ts, ts[1:]))


def test_event_questions_without_trial() -> None:
    qs = questions_for_clip(_clip(), trial=None)
    types = {q["task_type"] for q in qs}
    assert "descriptive" in types
    assert "predictive" in types
    assert "explanatory" not in types
    assert "counterfactual" not in types
    for q in qs:
        assert q["ask_time"] <= q["earliest_answerable"]
        if q["subtype"] == "atomic":
            # must commit before the next action is fully visible
            tgt = q["target_time"]
            assert q["relevant_intervals"][0][1] <= tgt + 1e-6


def test_tom_only_at_transition() -> None:
    clip = _clip()
    trial = {
        **clip,
        "ok": True,
        "transition_rel_sec": 140.0,
        "gt_goal": "To sew a piece of cloth.",
        "gt_belief": "C believes that the thread is too thick for the needle's eye.",
        "gt_actions": "C picks scissors, trims the thread, and passes the thread through the needle.",
        "alt_goals": ["To repair a curtain.", "To wrap a gift."],
        "alt_beliefs": [
            "C believes the cloth is ready to fold.",
            "C believes the needle is already threaded.",
            "C believes the scissors are too dull.",
        ],
        "alt_actions": [
            "C folds the cloth and puts it away.",
            "C ties a knot in the existing thread.",
            "C sharpens the scissors on a stone.",
        ],
        "alt_belief_action_pairs": [
            {
                "belief": "C believes the cloth is ready to fold.",
                "actions": "C folds the cloth and puts it away.",
            },
            {
                "belief": "C believes the needle is already threaded.",
                "actions": "C ties a knot in the existing thread.",
            },
            {
                "belief": "C believes the scissors are too dull.",
                "actions": "C sharpens the scissors on a stone.",
            },
        ],
    }
    qs = questions_for_clip(clip, trial)
    by = {(q["task_type"], q["subtype"]) for q in qs}
    assert ("explanatory", "goal") in by
    assert ("explanatory", "belief") in by
    assert ("counterfactual", "belief_do") in by
    goal = next(q for q in qs if q["subtype"] == "goal")
    # goal is asked after the transition, once new actions are visible
    assert goal["ask_time"] >= 140.0
    cf = next(q for q in qs if q["task_type"] == "counterfactual")
    assert abs(cf["ask_time"] - 140.0) < 1e-6


def test_stream_questions_do_not_overlap() -> None:
    items = [
        {"qid": "c", "task_type": "counterfactual", "source": "scene_router", "query_time": 15.5, "valid_response_intervals": [[15.5, 23.5]]},
        {"qid": "e", "task_type": "explanatory", "source": "scene_router", "query_time": 17.0, "valid_response_intervals": [[17.0, 23.0]]},
        {"qid": "p", "task_type": "predictive", "source": "narration_event", "query_time": 23.0, "valid_response_intervals": [[23.0, 34.0]]},
        {"qid": "d", "task_type": "descriptive", "source": "narration_event", "query_time": 69.6, "valid_response_intervals": [[69.6, 74.6]]},
    ]
    kept = space_stream_questions(items, min_gap=30.0)
    qts = [q["query_time"] for q in kept]
    assert qts == sorted(qts)
    assert all(b - a >= 30.0 - 1e-6 for a, b in zip(qts, qts[1:]))
    assert "descriptive" in {q["task_type"] for q in kept}
    assert len(kept) >= 2


if __name__ == "__main__":
    test_generic_and_spacing()
    test_event_questions_without_trial()
    test_tom_only_at_transition()
    test_stream_questions_do_not_overlap()
    print("test_event_questions OK")
