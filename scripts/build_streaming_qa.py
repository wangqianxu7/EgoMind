#!/usr/bin/env python3
"""Build D/E/P/C streaming questions from EgoToM samples + timed narrations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.streaming_qa import build_questions_for_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    rows = []
    for sample in samples:
        rows.extend(build_questions_for_sample(sample, seed=int(cfg["seed"])))
    out = ROOT / "data" / "streaming_questions.jsonl"
    write_jsonl(out, rows)
    by_type: dict[str, int] = {}
    for r in rows:
        by_type[r["task_type"]] = by_type.get(r["task_type"], 0) + 1
    print(f"wrote {len(rows)} questions -> {out}")
    print("by type:", by_type)


if __name__ == "__main__":
    main()
