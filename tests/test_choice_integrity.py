#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl


def test_choice_integrity() -> None:
    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    assert samples, "selected_samples.jsonl empty"
    for s in samples:
        for key, gt, idx in (
            ("goal_choices", s["gt_goal"], s["goal_answer_index"]),
            ("belief_choices", s["gt_belief"], s["belief_answer_index"]),
            ("action_choices", s["gt_actions"], s["action_answer_index"]),
        ):
            choices = s[key]
            assert len(choices) == len(set(choices)), f"{s['cuid']} duplicate {key}"
            assert choices.count(gt) == 1, f"{s['cuid']} gt not unique in {key}"
            assert choices[idx] == gt, f"{s['cuid']} index mismatch in {key}"

    qa_path = ROOT / "data" / "grouped_qa_draft.jsonl"
    if qa_path.exists():
        for row in read_jsonl(qa_path):
            for name in (
                "descriptive",
                "explanatory_goal",
                "explanatory_belief",
                "predictive",
                "counterfactual",
            ):
                block = row[name]
                choices = block["choices"]
                idx = block["answer_index"]
                assert 0 <= idx < len(choices)
                assert len(choices) == len(set(choices)), f"{row['cuid']} {name} dup"


if __name__ == "__main__":
    test_choice_integrity()
    print("test_choice_integrity OK")
