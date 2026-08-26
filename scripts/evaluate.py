#!/usr/bin/env python3
"""Summarize Qwen2.5-VL predictions into metrics.json."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred",
        default=str(ROOT / "results" / "predictions" / "qwen25vl7b.jsonl"),
    )
    args = parser.parse_args()
    rows = [r for r in read_jsonl(args.pred) if not r.get("error")]
    streaming = [r for r in rows if r.get("task") == "streaming_goal"]
    grouped = [r for r in rows if r.get("task") == "grouped_qa"]

    by_prefix: dict[str, list] = defaultdict(list)
    for r in streaming:
        by_prefix[str(r.get("prefix_name"))].append(r)

    acc_over_time = {}
    commit_over_time = {}
    for name, items in sorted(by_prefix.items()):
        n = len(items) or 1
        commits = [x for x in items if x.get("decision") == "COMMIT"]
        acc_over_time[name] = sum(1 for x in commits if x.get("correct")) / n
        commit_over_time[name] = len(commits) / n

    grouped_acc = {}
    for name in (
        "descriptive",
        "explanatory_goal",
        "explanatory_belief",
        "predictive_standard",
        "predictive_strict",
        "counterfactual",
    ):
        items = [x for x in grouped if x.get("subtask") == name]
        if items:
            grouped_acc[name] = sum(1 for x in items if x.get("correct")) / len(items)

    parse_rate = sum(1 for r in rows if r.get("parse_ok")) / max(len(rows), 1)
    metrics = {
        "n_predictions": len(rows),
        "parse_rate": parse_rate,
        "n_streaming": len(streaming),
        "n_grouped": len(grouped),
        "acc_over_time": acc_over_time,
        "commit_rate_over_time": commit_over_time,
        "grouped_acc": grouped_acc,
        "streaming_commit_correct": sum(
            1 for x in streaming if x.get("decision") == "COMMIT" and x.get("correct")
        ),
        "streaming_wait": sum(1 for x in streaming if x.get("decision") == "WAIT"),
    }
    out = ROOT / "results" / "metrics.json"
    write_json(out, metrics)
    print(json_dumps(metrics))


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
