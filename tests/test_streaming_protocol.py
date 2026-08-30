#!/usr/bin/env python3
"""Streaming items from synthesized EgoToM trials (full 5-min clip, timed questions)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl


def test_streaming_protocol() -> None:
    bench = ROOT / "data" / "streaming_benchmark.jsonl"
    if not bench.exists():
        print("skip: streaming_benchmark.jsonl not packed yet")
        return
    items = read_jsonl(bench)
    if not items:
        raise AssertionError("empty streaming_benchmark.jsonl")
    types = {q["task_type"] for q in items}
    assert "explanatory" in types or "predictive" in types
    for item in items:
        dur = float(item["duration"])
        assert dur >= 250, f"{item['cuid']} duration {dur} is not a ~5min summary clip"
        assert 0 <= item["ask_time"] <= dur + 1e-6
        assert item["ask_time"] <= item["earliest_answerable"] + 1e-6
        for a, b in item["relevant_intervals"]:
            assert 0 <= a <= b <= dur + 1.0
        roles = [c["role"] for c in item["conversation"]]
        assert "user" in roles and "assistant" in roles


if __name__ == "__main__":
    test_streaming_protocol()
    print("test_streaming_protocol OK")
