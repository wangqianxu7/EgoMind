#!/usr/bin/env python3
"""Crop standard [tq-30, tq] and strict [tq-30, tq-2] contexts from Ego4D videos."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.video import crop_segment, probe_duration, video_cfg


def crop_one(payload: dict) -> dict:
    sample = payload["sample"]
    ffmpeg = payload["ffmpeg"]
    ffprobe = payload["ffprobe"]
    vcfg = payload["vcfg"]
    window = payload["window"]
    strict_trim = payload["strict_trim"]
    eps = payload["eps"]
    overwrite = payload["overwrite"]

    cuid = sample["cuid"]
    src = Path(sample["source_video"])
    tq = float(sample["query_time"])
    t0 = tq - window
    out_dir = ROOT / "data" / "videos" / cuid
    standard = out_dir / "context_standard.mp4"
    strict = out_dir / "context_strict.mp4"

    if not src.exists():
        return {**sample, "crop_ok": False, "error": f"missing {src}"}

    try:
        if overwrite or not standard.exists():
            crop_segment(
                ffmpeg,
                src,
                standard,
                start=t0,
                duration=window - eps,
                height=vcfg["height"],
                crf=vcfg["crf"],
                preset=vcfg["preset"],
            )
        if overwrite or not strict.exists():
            crop_segment(
                ffmpeg,
                src,
                strict,
                start=t0,
                duration=window - strict_trim - eps,
                height=vcfg["height"],
                crf=vcfg["crf"],
                preset=vcfg["preset"],
            )
        return {
            **sample,
            "t0": t0,
            "context_standard": str(standard),
            "context_strict": str(strict),
            "standard_duration": probe_duration(ffprobe, standard),
            "strict_duration": probe_duration(ffprobe, strict),
            "crop_ok": True,
        }
    except Exception as exc:  # noqa: BLE001
        return {**sample, "crop_ok": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    vcfg = video_cfg(cfg)
    payload_base = {
        "ffmpeg": cfg["paths"]["ffmpeg"],
        "ffprobe": cfg["paths"]["ffprobe"],
        "vcfg": vcfg,
        "window": float(vcfg["window_sec"]),
        "strict_trim": float(vcfg["strict_trim_sec"]),
        "eps": float(vcfg["end_epsilon_sec"]),
        "overwrite": args.overwrite,
    }

    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    records = []
    jobs = [ {**payload_base, "sample": s} for s in samples ]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(crop_one, job) for job in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="crop_contexts"):
            records.append(fut.result())

    records.sort(key=lambda r: r["cuid"])
    write_jsonl(ROOT / "data" / "crop_manifest.jsonl", records)
    n_ok = sum(1 for r in records if r.get("crop_ok"))
    print(f"crop ok: {n_ok}/{len(records)}")
    failed = [r["cuid"] for r in records if not r.get("crop_ok")]
    if failed:
        print("failed:", failed)


if __name__ == "__main__":
    main()
