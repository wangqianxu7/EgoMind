#!/usr/bin/env python3
"""Pack synthesized EgoToM Goal/Belief/Action into EgoTaskQA D/E/P/C streaming items.

Video stream is the full 5-minute #summary clip (EyeWO). Questions are timed around
the generated transition point. We do not crop the future out of the file.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl, write_json, write_jsonl
from egomind.pack import pack_item
from egomind.schema import mcq_block
from egomind.streaming_qa import COGNITIVE


def rng(*parts: str) -> random.Random:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def shuffle_choices(gt: str, alts: list[str], r: random.Random) -> tuple[list[str], int]:
    choices = [gt, *alts]
    r.shuffle(choices)
    return choices, choices.index(gt)


def strip_tag(text: str) -> str:
    return re.sub(r"^#[CcOo]\s*", "", text).strip(" .-")


def descriptive_from_prefix(trial: dict, r: random.Random) -> dict | None:
    t = float(trial["transition_rel_sec"])
    recs = [
        x
        for x in trial["narration_records"]
        if x["t_rel"] < t - 2 and re.search(r"^#C\b", x["text"], re.I)
    ]
    if len(recs) < 4:
        return None
    target = recs[-1]
    answer = strip_tag(target["text"])
    pool = []
    for x in recs[:-1]:
        cand = strip_tag(x["text"])
        if cand and cand.lower() != answer.lower() and cand not in pool:
            pool.append(cand)
    r.shuffle(pool)
    if len(pool) < 3:
        return None
    choices, idx = shuffle_choices(answer, pool[:3], r)
    ev = float(target["t_rel"])
    return {
        "qid": f"{trial['cuid']}|descriptive|state",
        "task_type": "descriptive",
        "subtype": "state",
        **COGNITIVE["descriptive"],
        "ask_time": max(0.0, ev - 8.0),
        "earliest_answerable": ev,
        "relevant_intervals": [[max(0.0, ev - 2.0), min(trial["clip_duration"], ev + 3.0)]],
        "source": "narration_event",
        "draft": True,
        **mcq_block("What is C doing at this moment in the video?", choices, idx),
    }


def tom_block(trial: dict, task: str, subtype: str, question: str, gt: str, alts: list[str], r: random.Random) -> dict:
    n_alt = 2 if subtype == "goal" else 3
    alts = alts[:n_alt]
    choices, idx = shuffle_choices(gt, alts, r)
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    if task == "explanatory" and subtype == "goal":
        ask, earliest = min(8.0, t * 0.15), t
    elif task == "explanatory":
        ask, earliest = max(0.0, t - 20.0), t
    else:
        ask, earliest = max(0.0, t - 12.0), t
    return {
        "qid": f"{trial['cuid']}|{task}|{subtype}",
        "task_type": task,
        "subtype": subtype,
        **COGNITIVE[task],
        "ask_time": round(ask, 3),
        "earliest_answerable": round(earliest, 3),
        "relevant_intervals": [[round(max(0.0, t - 8.0), 3), round(min(dur, t + 15.0), 3)]],
        "source": "egotom_synth",
        "draft": False,
        **mcq_block(question, choices, idx),
    }


def counterfactual_from_pairs(trial: dict, r: random.Random) -> dict | None:
    pairs = trial.get("alt_belief_action_pairs") or []
    if not pairs:
        return None
    pair = pairs[0]
    intervened = pair["belief"]
    answer = pair["actions"]
    others = [trial["gt_actions"]] + [p["actions"] for p in pairs[1:]]
    others = [a for a in others if a != answer][:3]
    if len(others) < 3:
        return None
    clause = re.sub(r"^C believes that\s+", "", intervened, flags=re.I).rstrip(".")
    if clause:
        clause = clause[0].lower() + clause[1:]
    question = f"If C instead believed that {clause}, what would C most likely do next?"
    choices, idx = shuffle_choices(answer, others, r)
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    return {
        "qid": f"{trial['cuid']}|counterfactual|belief_do",
        "task_type": "counterfactual",
        "subtype": "belief_do",
        **COGNITIVE["counterfactual"],
        "ask_time": round(t, 3),
        "earliest_answerable": round(t, 3),
        "relevant_intervals": [[round(max(0.0, t - 5.0), 3), round(min(dur, t + 20.0), 3)]],
        "source": "egotom_synth_intervention",
        "draft": True,
        "intervened_belief": intervened,
        **mcq_block(question, choices, idx),
    }


def questions_for_trial(trial: dict) -> list[dict]:
    r = rng(trial["cuid"], "pack")
    out = []
    d = descriptive_from_prefix(trial, r)
    if d:
        out.append(d)
    if len(trial.get("alt_goals") or []) >= 2:
        out.append(
            tom_block(
                trial,
                "explanatory",
                "goal",
                "What is C's goal?",
                trial["gt_goal"],
                trial["alt_goals"],
                r,
            )
        )
    if len(trial.get("alt_beliefs") or []) >= 3:
        out.append(
            tom_block(
                trial,
                "explanatory",
                "belief",
                "What does C believe right now?",
                trial["gt_belief"],
                trial["alt_beliefs"],
                r,
            )
        )
    if len(trial.get("alt_actions") or []) >= 3:
        out.append(
            tom_block(
                trial,
                "predictive",
                "action",
                "What will C most likely do next?",
                trial["gt_actions"],
                trial["alt_actions"],
                r,
            )
        )
    c = counterfactual_from_pairs(trial, r)
    if c:
        out.append(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", default=str(ROOT / "data" / "synth_trials.jsonl"))
    parser.add_argument("--auto-ok-only", action="store_true", default=True)
    parser.add_argument("--include-failed-auto", action="store_true")
    args = parser.parse_args()
    trials = [t for t in read_jsonl(args.trials) if t.get("ok")]
    if args.auto_ok_only and not args.include_failed_auto:
        trials = [t for t in trials if t.get("auto_ok")]
    fps = 2.0
    items = []
    for trial in trials:
        sample = {
            "cuid": trial["cuid"],
            "vuid": trial["vuid"],
            "clip_start_time": trial["clip_start_time"],
            "query_time": trial["clip_start_time"] + trial["transition_rel_sec"],
            "clip_duration": trial["clip_duration"],
            "gt_goal": trial["gt_goal"],
            "gt_belief": trial["gt_belief"],
            "gt_actions": trial["gt_actions"],
            "in_paper_subset": False,
        }
        video_path = str(
            ROOT / "data" / "videos" / trial["cuid"] / "stream_2fps.mp4"
        )
        for q in questions_for_trial(trial):
            items.append(pack_item(sample, q, video_path, fps))
    out = ROOT / "data" / "streaming_benchmark.jsonl"
    write_jsonl(out, items)
    index = {
        "n_items": len(items),
        "n_streams": len({i["cuid"] for i in items}),
        "fps": fps,
        "source": "egotom_synth",
        "by_type": {},
    }
    for i in items:
        index["by_type"][i["task_type"]] = index["by_type"].get(i["task_type"], 0) + 1
    write_json(ROOT / "data" / "streaming_benchmark_index.json", index)
    print(f"wrote {len(items)} items from {len(trials)} trials -> {out}")
    print(index)


if __name__ == "__main__":
    main()
