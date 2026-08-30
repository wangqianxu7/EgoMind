#!/usr/bin/env python3
"""EgoToM §3.2–3.3 QA synthesis: narration analysis → counterfactuals → auto filters.

Does not reuse EgoToM CSV. LLM: Qwen3.5-122B. Resume-safe jsonl.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.egotom_parse import (
    filter_alt_goals,
    format_prefix_narrations,
    length_ok,
    pairwise_too_similar,
    parse_alt_belief_action,
    parse_simplified_actions,
    parse_stage1,
    parse_wrong_goals,
    transition_window_ok,
)
from egomind.egotom_prompts import (
    ACTION_SIMPLIFY,
    COUNTERFACTUAL_BELIEF_ACTION,
    COUNTERFACTUAL_GOAL,
    NARRATION_ANALYSIS,
)
from egomind.io import append_jsonl, read_jsonl
from egomind.llm_client import complete, pick_client


def records_to_narration_dicts(clip: dict) -> list[dict]:
    return [
        {"timestamp_sec": clip["clip_start_time"] + float(r["t_rel"]), "narration_text": r["text"]}
        for r in clip["narration_records"]
    ]


def synthesize_one(client, clip: dict) -> dict:
    stage1_prompt = NARRATION_ANALYSIS.format(
        clip_summary=clip["summary_text"],
        narrations=clip["narrations_full"],
    )
    raw1 = complete(client, stage1_prompt, max_tokens=400)
    s1 = parse_stage1(raw1)
    if not s1:
        return {"cuid": clip["cuid"], "ok": False, "stage": "stage1_parse", "raw_stage1": raw1}

    t_rel = float(s1["transition_rel_sec"])
    latter_half = 0.5 * float(clip["clip_duration"])
    if t_rel < latter_half:
        return {
            "cuid": clip["cuid"],
            "ok": False,
            "stage": "transition_not_latter_half",
            "stage1": s1,
            "raw_stage1": raw1,
        }

    prefix = format_prefix_narrations(records_to_narration_dicts(clip), clip["clip_start_time"], t_rel)
    raw_g = complete(
        client,
        COUNTERFACTUAL_GOAL.format(narrations_in_context=prefix, gt_goal=s1["gt_goal"]),
        max_tokens=300,
    )
    wrong_goals = parse_wrong_goals(raw_g)
    if not wrong_goals:
        return {
            "cuid": clip["cuid"],
            "ok": False,
            "stage": "goal_parse",
            "stage1": s1,
            "raw_stage1": raw1,
            "raw_goals": raw_g,
        }

    raw_ba = complete(
        client,
        COUNTERFACTUAL_BELIEF_ACTION.format(
            gt_goal=s1["gt_goal"],
            narrations_in_context=prefix,
            gt_belief=s1["gt_belief"],
            gt_actions=s1["gt_actions"],
        ),
        max_tokens=500,
    )
    pairs = parse_alt_belief_action(raw_ba)
    if not pairs:
        return {
            "cuid": clip["cuid"],
            "ok": False,
            "stage": "belief_action_parse",
            "stage1": s1,
            "raw_stage1": raw1,
            "raw_goals": raw_g,
            "raw_belief_action": raw_ba,
        }

    raw_s = complete(
        client,
        ACTION_SIMPLIFY.format(
            alt_actions_1=pairs[0][1],
            alt_actions_2=pairs[1][1],
            alt_actions_3=pairs[2][1],
        ),
        max_tokens=250,
    )
    simplified = parse_simplified_actions(raw_s) or [p[1] for p in pairs]

    alt_goals = filter_alt_goals(wrong_goals)
    alt_beliefs = [p[0] for p in pairs]
    alt_actions = simplified

    checks = {
        "transition_window": transition_window_ok(t_rel, float(clip["clip_duration"])),
        "goal_n_alts": len(alt_goals),
        "goal_length": length_ok(s1["gt_goal"], alt_goals[:2] if len(alt_goals) >= 2 else alt_goals),
        "belief_length": length_ok(s1["gt_belief"], alt_beliefs),
        "action_length": length_ok(s1["gt_actions"], alt_actions),
        "goal_similar": pairwise_too_similar([s1["gt_goal"], *alt_goals]),
        "belief_similar": pairwise_too_similar([s1["gt_belief"], *alt_beliefs]),
        "action_similar": pairwise_too_similar([s1["gt_actions"], *alt_actions]),
    }
    auto_ok = (
        checks["transition_window"]
        and checks["goal_n_alts"] >= 2
        and checks["goal_length"]
        and checks["belief_length"]
        and checks["action_length"]
        and not checks["goal_similar"]
        and not checks["belief_similar"]
        and not checks["action_similar"]
    )
    return {
        "cuid": clip["cuid"],
        "vuid": clip["vuid"],
        "ok": True,
        "auto_ok": auto_ok,
        "human_check": "pending",
        "clip_start_time": clip["clip_start_time"],
        "clip_end_time": clip["clip_end_time"],
        "clip_duration": clip["clip_duration"],
        "summary_text": clip["summary_text"],
        "has_video": clip.get("has_video"),
        "source_video": clip.get("source_video"),
        "transition_rel_sec": t_rel,
        "gt_goal": s1["gt_goal"],
        "gt_belief": s1["gt_belief"],
        "gt_actions": s1["gt_actions"],
        "alt_goals": alt_goals,
        "alt_beliefs": alt_beliefs,
        "alt_actions": alt_actions,
        "alt_belief_action_pairs": [{"belief": b, "actions": a} for b, a in zip(alt_beliefs, alt_actions)],
        "narrations_in_context": prefix,
        "narration_records": clip["narration_records"],
        "checks": checks,
        "raw_stage1": raw1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--out",
        default=str(ROOT / "data" / "synth_trials.jsonl"),
    )
    args = parser.parse_args()
    clips = read_jsonl(ROOT / "data" / "source_clips.jsonl")
    clips = clips[args.offset :]
    if args.limit > 0:
        clips = clips[: args.limit]
    out = Path(args.out)
    done = {row["cuid"] for row in read_jsonl(out) if row.get("ok")} if out.exists() else set()
    todo = [c for c in clips if c["cuid"] not in done]
    print(f"clips {len(clips)} already {len(done)} todo {len(todo)}")
    if not todo:
        return
    client = pick_client()
    print("labeler connected")
    for clip in todo:
        rec = synthesize_one(client, clip)
        append_jsonl(out, rec)
        print(
            rec["cuid"],
            "ok" if rec.get("ok") else rec.get("stage"),
            "auto" if rec.get("auto_ok") else "",
        )


if __name__ == "__main__":
    main()
