#!/usr/bin/env python3
"""Select EgoToM query moments that have Goal+Belief+Action and a local Ego4D video."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import write_jsonl
from egomind.schema import choice_list, unique_answer_index


GOAL_Q = "What is C's goal?"
BELIEF_Q = "What does C believe right now?"
ACTION_Q = "What will C most likely do next?"


def load_tables(egotom_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    goal = pd.read_csv(egotom_dir / "egotom_goal_shuffled.csv")
    belief = pd.read_csv(egotom_dir / "egotom_belief_shuffled.csv")
    actions = pd.read_csv(egotom_dir / "egotom_actions_shuffled.csv")
    return goal, belief, actions


def paper_cuids(paper_dir: Path) -> set[str]:
    g = pd.read_csv(paper_dir / "egotom_goal_shuffled.csv")
    b = pd.read_csv(paper_dir / "egotom_belief_shuffled.csv")
    a = pd.read_csv(paper_dir / "egotom_actions_shuffled.csv")
    return set(g.cuid) & set(b.cuid) & set(a.cuid)


def build_record(
    cuid: str,
    g: pd.Series,
    b: pd.Series,
    a: pd.Series,
    in_paper: bool,
    has_video: bool,
) -> dict:
    goal_choices = choice_list(g.to_dict(), "goal")
    belief_choices = choice_list(b.to_dict(), "belief")
    action_choices = choice_list(a.to_dict(), "actions")
    gi = unique_answer_index(g.gt_goal, goal_choices)
    bi = unique_answer_index(b.gt_belief, belief_choices)
    ai = unique_answer_index(a.gt_actions, action_choices)
    return {
        "cuid": cuid,
        "vuid": g.vuid,
        "clip_start_time": float(g.clip_start_time),
        "clip_end_time": float(g.clip_end_time),
        "query_time": float(g.clip_end_time),
        "clip_duration": float(g.clip_end_time) - float(g.clip_start_time),
        "narrations_in_context": str(g.narrations_in_context),
        "gt_goal": str(g.gt_goal).strip(),
        "gt_belief": str(b.gt_belief).strip(),
        "gt_actions": str(a.gt_actions).strip(),
        "goal_question": GOAL_Q,
        "belief_question": BELIEF_Q,
        "action_question": ACTION_Q,
        "goal_choices": goal_choices,
        "belief_choices": belief_choices,
        "action_choices": action_choices,
        "goal_answer_index": gi,
        "belief_answer_index": bi,
        "action_answer_index": ai,
        "gt_unique": gi is not None and bi is not None and ai is not None,
        "in_paper_subset": in_paper,
        "has_video": has_video,
        "source": "egotom_extended_intersection",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = parser.parse_args()
    cfg = load_data_config(args.config)

    egotom_dir = Path(cfg["paths"]["egotom_dir"])
    paper_dir = Path(cfg["paths"]["egotom_paper_dir"])
    video_dir = Path(cfg["paths"]["ego4d_video_dir"])
    out_dir = ROOT / "data"

    goal, belief, actions = load_tables(egotom_dir)
    common = set(goal.cuid) & set(belief.cuid) & set(actions.cuid)
    paper = paper_cuids(paper_dir)

    g_map = goal.set_index("cuid")
    b_map = belief.set_index("cuid")
    a_map = actions.set_index("cuid")

    rows = []
    for cuid in sorted(common):
        g = g_map.loc[cuid]
        b = b_map.loc[cuid]
        a = a_map.loc[cuid]
        has_video = (video_dir / f"{g.vuid}.mp4").exists()
        rec = build_record(
            cuid, g, b, a, in_paper=cuid in paper, has_video=has_video
        )
        rec["source_video"] = str(video_dir / f"{g.vuid}.mp4")
        rows.append(rec)

    write_jsonl(out_dir / "selected_candidates.jsonl", rows)
    selected = [r for r in rows if r["has_video"] and r["gt_unique"]]
    write_jsonl(out_dir / "selected_samples.jsonl", selected)

    print(f"shared cuids: {len(rows)}")
    print(f"with local video: {sum(r['has_video'] for r in rows)}")
    print(f"gt unique: {sum(r['gt_unique'] for r in rows)}")
    print(f"selected (video+unique gt): {len(selected)}")
    print(f"selected in paper subset: {sum(r['in_paper_subset'] for r in selected)}")
    print(f"wrote {out_dir / 'selected_candidates.jsonl'}")
    print(f"wrote {out_dir / 'selected_samples.jsonl'}")


if __name__ == "__main__":
    main()
