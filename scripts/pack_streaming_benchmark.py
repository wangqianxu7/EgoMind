#!/usr/bin/env python3
"""Pack event-triggered D/E/P/C items onto full 5-min streams.

Descriptive / atomic predictive questions follow distinctive narration events.
EgoToM Stage 1/2 supplies goal, belief, plan, and counterfactual items at the
transition — only when those inferences are actually licensed by the timeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl, write_json, write_jsonl
from egomind.pack import pack_item
from egomind.questions import questions_for_trial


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
            "query_time": trial["clip_start_time"] + float(trial["transition_rel_sec"]),
            "clip_duration": trial["clip_duration"],
            "gt_goal": trial["gt_goal"],
            "gt_belief": trial["gt_belief"],
            "gt_actions": trial["gt_actions"],
        }
        video_path = str(ROOT / "data" / "videos" / trial["cuid"] / "stream_2fps.mp4")
        for q in questions_for_trial(trial):
            items.append(pack_item(sample, q, video_path, fps))
    out = ROOT / "data" / "streaming_benchmark.jsonl"
    write_jsonl(out, items)
    index = {
        "n_items": len(items),
        "n_streams": len({i["cuid"] for i in items}),
        "fps": fps,
        "source": "event_triggered",
        "by_type": {},
        "by_subtype": {},
    }
    for i in items:
        index["by_type"][i["task_type"]] = index["by_type"].get(i["task_type"], 0) + 1
        key = f"{i['task_type']}/{i.get('subtype')}"
        index["by_subtype"][key] = index["by_subtype"].get(key, 0) + 1
    write_json(ROOT / "data" / "streaming_benchmark_index.json", index)
    print(f"wrote {len(items)} items from {len(trials)} trials -> {out}")
    print(index)


if __name__ == "__main__":
    main()
