#!/usr/bin/env python3
"""Write a human-readable catalog of the 16 selected samples."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl, write_json


def main() -> None:
    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    qa = {r["cuid"]: r for r in read_jsonl(ROOT / "data" / "grouped_qa_draft.jsonl")}
    ann = {r["cuid"]: r for r in read_jsonl(ROOT / "data" / "streaming_annotations.jsonl")}
    rows = []
    lines = ["# Selected EgoToM samples (local video)", ""]
    for i, s in enumerate(samples, 1):
        a = ann[s["cuid"]]
        c = qa[s["cuid"]]["counterfactual"]
        row = {
            "index": i,
            "cuid": s["cuid"],
            "vuid": s["vuid"],
            "in_paper_subset": s["in_paper_subset"],
            "gt_goal": s["gt_goal"],
            "gt_belief": s["gt_belief"],
            "gt_actions": s["gt_actions"],
            "first_answerable_time_draft": a["first_answerable_time"],
            "stable_time_draft": a["stable_time"],
            "goal_persistent_draft": a["goal_persistent"],
            "cf_pairing_unique": c["pairing_unique"],
        }
        rows.append(row)
        paper = "paper" if s["in_paper_subset"] else "extended"
        lines.append(
            f"{i:02d}. [{paper}] `{s['vuid']}`  \n"
            f"    Goal: {s['gt_goal']}  \n"
            f"    Belief: {s['gt_belief']}  \n"
            f"    Action: {s['gt_actions']}  \n"
            f"    draft stable_time={a['stable_time']} persistent={a['goal_persistent']} "
            f"cf_unique={c['pairing_unique']}"
        )
        lines.append("")
    write_json(ROOT / "data" / "sample_catalog.json", rows)
    (ROOT / "data" / "sample_catalog.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} catalog rows")


if __name__ == "__main__":
    main()
