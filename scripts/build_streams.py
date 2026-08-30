#!/usr/bin/env python3
"""Encode Ego4D streams at 2 FPS for EyeWO-style evaluation.

For full-video streams (clip_start=0), encodes the entire 5–20 min mp4.
Does not crop the future out of the file.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.video import crop_segment, probe_duration, video_cfg


def crop_one(payload: dict) -> dict:
    sample = payload["sample"]
    ffmpeg = payload["ffmpeg"]
    ffprobe = payload["ffprobe"]
    vcfg = payload["vcfg"]
    fps = payload["fps"]
    filename = payload["filename"]
    eps = payload["eps"]
    overwrite = payload["overwrite"]

    cuid = sample["cuid"]
    src = Path(sample["source_video"])
    t0 = float(sample["clip_start_time"])
    duration = float(sample["clip_duration"]) - eps
    dst = ROOT / "data" / "videos" / cuid / filename

    if not src.exists():
        return {**sample, "stream_ok": False, "error": f"missing {src}"}
    try:
        if overwrite or not dst.exists():
            crop_segment(
                ffmpeg,
                src,
                dst,
                start=t0,
                duration=duration,
                height=vcfg["height"],
                crf=vcfg["crf"],
                preset=vcfg["preset"],
                fps=fps,
            )
        probed = probe_duration(ffprobe, dst)
        return {
            "cuid": cuid,
            "vuid": sample["vuid"],
            "source_video": str(src),
            "stream_path": str(dst),
            "clip_start_time": t0,
            "clip_duration": duration,
            "stream_duration": probed,
            "fps": fps,
            "stream_ok": True,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"cuid": cuid, "stream_ok": False, "error": str(exc)}


def load_clips(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    if path.name == "synth_trials.jsonl":
        rows = [r for r in rows if r.get("ok") and r.get("source_video")]
    else:
        rows = [r for r in rows if r.get("source_video")]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument(
        "--clips",
        default=str(ROOT / "data" / "synth_trials.jsonl"),
        help="synth_trials.jsonl (default) or source_clips.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    vcfg = video_cfg(cfg)
    clips_path = Path(args.clips)
    if not clips_path.exists():
        raise SystemExit(f"missing {clips_path}; run synthesize_egotom_qa.py first")
    samples = load_clips(clips_path)
    if args.limit > 0:
        samples = samples[: args.limit]
    payload = {
        "ffmpeg": cfg["paths"]["ffmpeg"],
        "ffprobe": cfg["paths"]["ffprobe"],
        "vcfg": vcfg,
        "fps": float(vcfg["stream_fps"]),
        "filename": vcfg["stream_filename"],
        "eps": float(vcfg["end_epsilon_sec"]),
        "overwrite": args.overwrite,
    }
    jobs = [{**payload, "sample": s} for s in samples]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(crop_one, job) for job in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="streams"):
            rows.append(fut.result())
    rows.sort(key=lambda r: r.get("cuid", ""))
    out = ROOT / "data" / "stream_manifest.jsonl"
    write_jsonl(out, rows)
    ok = sum(1 for r in rows if r.get("stream_ok"))
    print(f"wrote {ok}/{len(rows)} streams -> {out}")


if __name__ == "__main__":
    main()
