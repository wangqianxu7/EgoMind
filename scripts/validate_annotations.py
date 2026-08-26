#!/usr/bin/env python3
"""Schema checks on selected samples, grouped QA, and streaming drafts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl


def assert_mcq(block: dict, name: str, cuid: str) -> list[str]:
    errors = []
    choices = block.get("choices") or []
    idx = block.get("answer_index")
    if len(choices) < 2:
        errors.append(f"{cuid} {name}: <2 choices")
    if idx is None or not (0 <= idx < len(choices)):
        errors.append(f"{cuid} {name}: bad answer_index {idx}")
    elif block.get("answer") not in (None, choices[idx]):
        errors.append(f"{cuid} {name}: answer text mismatch")
    if len(choices) != len(set(choices)):
        errors.append(f"{cuid} {name}: duplicate choices")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-videos", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    cuids = [s["cuid"] for s in samples]
    if len(cuids) != len(set(cuids)):
        errors.append("duplicate cuid in selected_samples")
    for s in samples:
        if not s.get("gt_unique"):
            errors.append(f"{s['cuid']}: gt not unique")
        if args.require_videos and not Path(s["source_video"]).exists():
            errors.append(f"{s['cuid']}: missing video")

    qa_path = ROOT / "data" / "grouped_qa_draft.jsonl"
    if qa_path.exists():
        qas = {r["cuid"]: r for r in read_jsonl(qa_path)}
        for s in samples:
            if s["cuid"] not in qas:
                errors.append(f"{s['cuid']}: missing grouped QA")
                continue
            row = qas[s["cuid"]]
            for key in (
                "descriptive",
                "explanatory_goal",
                "explanatory_belief",
                "predictive",
                "counterfactual",
            ):
                errors.extend(assert_mcq(row[key], key, s["cuid"]))

    ann_path = ROOT / "data" / "streaming_annotations.jsonl"
    if ann_path.exists():
        anns = {r["cuid"]: r for r in read_jsonl(ann_path)}
        for s in samples:
            if s["cuid"] not in anns:
                errors.append(f"{s['cuid']}: missing streaming annotation")
                continue
            labels = anns[s["cuid"]].get("prefix_labels") or []
            if not labels:
                errors.append(f"{s['cuid']}: empty prefix_labels")

    if errors:
        print("FAILED")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print(f"OK: {len(samples)} samples passed schema checks")


if __name__ == "__main__":
    main()
