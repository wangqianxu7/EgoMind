#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.pack import pack_item
from egomind.qc import future_leakage_check, time_range_check
from egomind.questions import questions_for_clip


def _clip() -> dict:
    recs = [
        {"t_rel": 12.0, "text": "#C C picks a paint brush"},
        {"t_rel": 35.0, "text": "#C C dips the paint brush in water"},
        {"t_rel": 55.0, "text": "#C C rubs the paint brush on the paint"},
        {"t_rel": 80.0, "text": "#C C draws on the canvas"},
        {"t_rel": 140.0, "text": "#C C picks scissors"},
        {"t_rel": 165.0, "text": "#C C trims the thread"},
        {"t_rel": 190.0, "text": "#C C passes the thread through the needle"},
        {"t_rel": 220.0, "text": "#C C sews a piece of cloth"},
    ]
    return {
        "cuid": "demo~pass_1~full",
        "vuid": "demo",
        "clip_duration": 300.0,
        "clip_start_time": 0.0,
        "narration_records": recs,
    }


def test_descriptive_asked_during_action() -> None:
    qs = questions_for_clip(_clip())
    d = next(q for q in qs if q["task_type"] == "descriptive")
    assert abs(d["query_time"] - d["event_time"]) < 1e-6
    assert d["query_time"] <= d["earliest_answerable_time"]
    assert d["evidence_intervals"]
    assert d["valid_response_intervals"]


def test_predictive_before_target() -> None:
    qs = questions_for_clip(_clip())
    p = next(q for q in qs if q["subtype"] == "atomic")
    assert p["target_interval"]
    assert p["query_time"] < p["target_interval"][0]
    ok, _ = future_leakage_check(p)
    assert ok
    ok, reason = time_range_check(p, 300.0)
    assert ok, reason


def test_pack_uses_valid_response_not_evidence() -> None:
    q = {
        "qid": "x",
        "task_type": "explanatory",
        "subtype": "goal",
        "question": "What is C's goal?",
        "choices": ["a", "b", "c"],
        "answer_index": 0,
        "answer": "a",
        "query_time": 120.0,
        "ask_time": 120.0,
        "earliest_answerable_time": 126.0,
        "earliest_answerable": 126.0,
        "evidence_intervals": [[80.0, 92.0]],
        "valid_response_intervals": [[126.0, 132.0]],
        "relevant_intervals": [[80.0, 92.0]],
        "source": "test",
        "draft": False,
        "cognitive_model": "inverse_model",
        "research_question": "What intent produced this behavior?",
    }
    sample = {"cuid": "demo", "vuid": "demo", "clip_start_time": 0.0, "clip_duration": 300.0}
    packed = pack_item(sample, q, "video.mp4", 2.0)
    assert packed["response_clip"] == [[126.0, 132.0]]
    wait = next(c for c in packed["conversation"] if c.get("expected_action") == "WAIT")
    assert wait["t_end"] == 126.0
    commit = next(c for c in packed["conversation"] if c.get("expected_action") == "COMMIT")
    assert commit["time"] == 126.0


if __name__ == "__main__":
    test_descriptive_asked_during_action()
    test_predictive_before_target()
    test_pack_uses_valid_response_not_evidence()
    print("test_time_intervals OK")
