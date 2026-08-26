#!/usr/bin/env python3
"""Build monotonic prefixes from the standard 30s context video."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.video import crop_segment, probe_duration, video_cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    vcfg = video_cfg(cfg)
    ffmpeg = cfg["paths"]["ffmpeg"]
    ffprobe = cfg["paths"]["ffprobe"]
    prefixes = cfg["prefixes"]
    eps = float(vcfg["end_epsilon_sec"])

    crops = [r for r in read_jsonl(ROOT / "data" / "crop_manifest.jsonl") if r.get("crop_ok")]
    records = []
    for sample in tqdm(crops, desc="build_prefixes"):
        cuid = sample["cuid"]
        context = Path(sample["context_standard"])
        out_dir = ROOT / "data" / "videos" / cuid
        prefix_files = []
        ok = True
        error = None
        try:
            for spec in prefixes:
                dst = out_dir / f"{spec['name']}.mp4"
                duration = float(spec["duration"]) - eps
                if args.overwrite or not dst.exists():
                    crop_segment(
                        ffmpeg,
                        context,
                        dst,
                        start=0.0,
                        duration=duration,
                        height=vcfg["height"],
                        crf=vcfg["crf"],
                        preset=vcfg["preset"],
                    )
                actual = probe_duration(ffprobe, dst)
                prefix_files.append(
                    {
                        "name": spec["name"],
                        "rel_end": spec["rel_end"],
                        "target_duration": spec["duration"],
                        "path": str(dst),
                        "duration": actual,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            ok = False
            error = str(exc)
        records.append(
            {
                "cuid": cuid,
                "vuid": sample["vuid"],
                "query_time": sample["query_time"],
                "t0": sample["t0"],
                "context_standard": sample["context_standard"],
                "context_strict": sample["context_strict"],
                "prefixes": prefix_files,
                "prefix_ok": ok,
                "error": error,
            }
        )

    write_jsonl(ROOT / "data" / "prefix_manifest.jsonl", records)
    n_ok = sum(1 for r in records if r.get("prefix_ok"))
    print(f"prefix ok: {n_ok}/{len(records)}")


if __name__ == "__main__":
    main()
