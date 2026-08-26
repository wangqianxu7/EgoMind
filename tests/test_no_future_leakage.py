#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl
from egomind.video import probe_duration


def test_no_future_leakage() -> None:
    cfg = load_data_config()
    ffprobe = cfg["paths"]["ffprobe"]
    window = float(cfg["video"]["window_sec"])
    strict_trim = float(cfg["video"]["strict_trim_sec"])
    tol = 0.35

    crops = read_jsonl(ROOT / "data" / "crop_manifest.jsonl")
    assert crops, "crop_manifest.jsonl missing or empty"
    for row in crops:
        if not row.get("crop_ok"):
            raise AssertionError(f"crop failed: {row.get('cuid')} {row.get('error')}")
        std = probe_duration(ffprobe, Path(row["context_standard"]))
        strict = probe_duration(ffprobe, Path(row["context_strict"]))
        assert std <= window + tol, f"{row['cuid']} standard duration {std} > {window}"
        assert strict <= window - strict_trim + tol, (
            f"{row['cuid']} strict duration {strict} > {window - strict_trim}"
        )
        assert strict < std - 1.0, f"{row['cuid']} strict not shorter than standard"

    prefixes = read_jsonl(ROOT / "data" / "prefix_manifest.jsonl")
    for row in prefixes:
        if not row.get("prefix_ok"):
            raise AssertionError(f"prefix failed: {row.get('cuid')} {row.get('error')}")
        for spec in row["prefixes"]:
            dur = probe_duration(ffprobe, Path(spec["path"]))
            assert dur <= float(spec["target_duration"]) + tol, (
                f"{row['cuid']} {spec['name']} duration {dur} exceeds target"
            )
            assert dur <= window + tol


if __name__ == "__main__":
    test_no_future_leakage()
    print("test_no_future_leakage OK")
