#!/usr/bin/env python3
"""source -> scene -> QA -> review -> pack, with mocked LLM/VLM."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.io import append_jsonl, write_jsonl
from egomind.pack import pack_item
from egomind.qc import run_item_checks
from egomind.questions import questions_for_clip
from egomind.review import append_review, is_packable, latest_reviews
from egomind.scene_mining import build_scene_candidates, events_from_narrations
from egomind.schema import BenchmarkItem


def fixture_clip() -> dict:
    recs = [
        {"t_rel": 20.0, "text": "#C C walks towards the counter"},
        {"t_rel": 40.0, "text": "#C C opens the refrigerator"},
        {"t_rel": 62.0, "text": "#C C takes a bottle of milk"},
        {"t_rel": 90.0, "text": "#C C pours milk into a bowl"},
        {"t_rel": 120.0, "text": "#C C adds cereal to the bowl"},
        {"t_rel": 160.0, "text": "#C C stirs the cereal"},
        {"t_rel": 200.0, "text": "#C C carries the bowl to the table"},
    ]
    return {
        "cuid": "fixture~narration_pass_1~full",
        "vuid": "fixture",
        "clip_start_time": 0.0,
        "clip_duration": 300.0,
        "summary_text": "C prepares breakfast.",
        "narration_records": recs,
        "uncertain_intervals": [],
        "source_video": None,
        "has_video": False,
    }


def fixture_trial(clip: dict) -> dict:
    return {
        **clip,
        "ok": True,
        "auto_ok": True,
        "transition_rel_sec": 160.0,
        "gt_goal": "To prepare breakfast.",
        "gt_belief": "C believes the cereal is dry and needs milk mixed in.",
        "gt_actions": "C stirs the cereal and carries the bowl to the table.",
        "alt_goals": ["To clean the kitchen.", "To feed a pet."],
        "alt_beliefs": [
            "C believes the bowl is already mixed.",
            "C believes the milk has spoiled.",
            "C believes the cereal box is empty.",
        ],
        "alt_actions": [
            "C puts the bowl in the sink.",
            "C pours the milk back into the bottle.",
            "C opens another cereal box.",
        ],
        "alt_belief_action_pairs": [
            {
                "belief": "C believes the milk has spoiled.",
                "actions": "C pours the milk back into the bottle.",
            },
            {
                "belief": "C believes the bowl is already mixed.",
                "actions": "C puts the bowl in the sink.",
            },
            {
                "belief": "C believes the cereal box is empty.",
                "actions": "C opens another cereal box.",
            },
        ],
    }


def test_end_to_end_fixture(tmp_path: Path | None = None) -> None:
    work = tmp_path or (ROOT / "data" / "_e2e_tmp")
    work.mkdir(parents=True, exist_ok=True)
    clip = fixture_clip()
    trial = fixture_trial(clip)
    events = events_from_narrations(clip["narration_records"], clip["clip_duration"], cuid=clip["cuid"])
    scenes = build_scene_candidates(clip, events=events, intents=[{"goal": "prepare breakfast", "source": "derived"}])
    assert any(s.get("selected_types") for s in scenes)

    qs = questions_for_clip(clip, trial, scenes)
    types = {q["task_type"] for q in qs}
    assert {"descriptive", "predictive", "explanatory", "counterfactual"} <= types
    for q in qs:
        qc = run_item_checks(q, clip["clip_duration"])
        q["auto_ok"] = qc["auto_ok"]
        if q["task_type"] == "predictive" and q.get("target_interval"):
            assert q["query_time"] < q["target_interval"][0]

    review_path = work / "human_review.jsonl"
    if review_path.exists():
        review_path.unlink()
    packable = []
    for q in qs:
        if not q.get("auto_ok"):
            continue
        rec = append_review(
            {
                "cuid": clip["cuid"],
                "qid": q["qid"],
                "verdict": "keep",
                "reviewer": "fixture",
                "notes": "",
                "before": {"question": q["question"]},
                "after": None,
                "schema_ok": True,
            },
            review_path,
        )
        assert is_packable(rec, auto_ok=True)
        packable.append(q)

    assert packable
    latest = latest_reviews(review_path)
    packed = []
    for q in packable:
        assert latest[q["qid"]]["verdict"] == "keep"
        item = pack_item(
            {
                "cuid": clip["cuid"],
                "vuid": clip["vuid"],
                "clip_start_time": 0.0,
                "clip_duration": clip["clip_duration"],
                "gt_goal": trial["gt_goal"],
                "gt_belief": trial["gt_belief"],
                "gt_actions": trial["gt_actions"],
            },
            q,
            "fixture.mp4",
            2.0,
        )
        BenchmarkItem.model_validate(
            {
                **item,
                "item_id": item["item_id"],
                "query_time": item["query_time"],
                "earliest_answerable_time": item["earliest_answerable_time"],
            }
        )
        roles = [c["role"] for c in item["conversation"]]
        assert "user" in roles and "assistant" in roles
        packed.append(item)

    bench = work / "streaming_benchmark.jsonl"
    write_jsonl(bench, packed)
    assert bench.exists() and packed
    if tmp_path is None:
        review_path.unlink(missing_ok=True)
        bench.unlink(missing_ok=True)
        work.rmdir()


if __name__ == "__main__":
    test_end_to_end_fixture()
    print("test_end_to_end_fixture OK")
