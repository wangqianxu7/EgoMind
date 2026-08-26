#!/usr/bin/env python3
"""Auto-draft Goal answerability labels from truncated narrations (pilot only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.narration import parse_narrations, tokenize


def distinctive_tokens(answer: str, distractors: list[str]) -> set[str]:
    ans = tokenize(answer)
    other = set()
    for d in distractors:
        other |= tokenize(d)
    return ans - other


def prefix_answerable(narration_text: str, gt: str, choices: list[str]) -> dict:
    others = [c for c in choices if c != gt]
    distinctive = distinctive_tokens(gt, others)
    observed = tokenize(narration_text)
    hit = distinctive & observed
    # Weak signal: distinctive GT tokens appear, and not dominated by a distractor.
    distractor_hits = [len(tokenize(d) & observed) for d in others]
    gt_hits = len(tokenize(gt) & observed)
    answerable = bool(hit) and gt_hits >= (max(distractor_hits) if distractor_hits else 0)
    return {
        "answerable": answerable,
        "answer_index": choices.index(gt) if answerable else None,
        "gt_token_overlap": gt_hits,
        "distinctive_hits": sorted(hit),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    window = float(cfg["video"]["window_sec"])
    prefixes = cfg["prefixes"]

    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    rows = []
    for sample in samples:
        items = parse_narrations(sample["narrations_in_context"])
        query_rel = float(sample["clip_duration"])
        t0_rel = max(0.0, query_rel - window)
        prefix_labels = []
        for spec in prefixes:
            end_rel = query_rel + float(spec["rel_end"])
            visible = [
                n for n in items if t0_rel - 1e-6 <= n.t_sec <= end_rel + 1e-6
            ]
            text = "\n".join(n.text for n in visible)
            label = prefix_answerable(text, sample["gt_goal"], sample["goal_choices"])
            prefix_labels.append(
                {
                    "time": spec["rel_end"],
                    "name": spec["name"],
                    **label,
                    "n_narrations": len(visible),
                }
            )

        answerable_times = [p["time"] for p in prefix_labels if p["answerable"]]
        first = min(answerable_times) if answerable_times else None
        stable = None
        if answerable_times:
            for t in [p["time"] for p in prefix_labels]:
                rest = [p for p in prefix_labels if p["time"] >= t]
                if rest and all(p["answerable"] for p in rest):
                    stable = t
                    break
        goal_persistent = stable is not None

        rows.append(
            {
                "cuid": sample["cuid"],
                "vuid": sample["vuid"],
                "first_answerable_time": first,
                "stable_time": stable,
                "deadline": 0,
                "goal_persistent": goal_persistent,
                "prefix_labels": prefix_labels,
                "draft": True,
                "draft_method": "narration_token_overlap",
            }
        )

    out = ROOT / "data" / "streaming_annotations.jsonl"
    write_jsonl(out, rows)
    n_persist = sum(1 for r in rows if r["goal_persistent"])
    print(f"wrote {len(rows)} streaming drafts -> {out}")
    print(f"goal_persistent (draft): {n_persist}/{len(rows)}")


if __name__ == "__main__":
    main()
