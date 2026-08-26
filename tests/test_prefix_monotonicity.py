#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl
from egomind.video import probe_duration


def test_prefix_monotonicity() -> None:
    cfg = load_data_config()
    ffprobe = cfg["paths"]["ffprobe"]
    rows = read_jsonl(ROOT / "data" / "prefix_manifest.jsonl")
    assert rows, "prefix_manifest.jsonl missing or empty"
    for row in rows:
        durs = []
        for spec in row["prefixes"]:
            durs.append(probe_duration(ffprobe, Path(spec["path"])))
        for a, b in zip(durs, durs[1:]):
            assert b > a + 0.3, f"{row['cuid']} prefixes not increasing: {durs}"
        rels = [spec["rel_end"] for spec in row["prefixes"]]
        assert rels == sorted(rels), f"{row['cuid']} rel_end not sorted: {rels}"


if __name__ == "__main__":
    test_prefix_monotonicity()
    print("test_prefix_monotonicity OK")
