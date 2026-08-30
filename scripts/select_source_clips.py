#!/usr/bin/env python3
"""Build EgoMind source streams from local Ego4D full_scale mp4s."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import write_jsonl
from egomind.source_clips import (
    clip_record_from_iter,
    iter_full_video_streams,
    iter_summary_clips,
    local_video_path,
)
from egomind.video import probe_duration


def _probe_one(args: tuple) -> tuple[str, float | None]:
    vuid, path, ffprobe = args
    p = Path(path)
    if not p.exists():
        return vuid, None
    try:
        return vuid, probe_duration(ffprobe, p)
    except Exception:  # noqa: BLE001
        return vuid, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument(
        "--mode",
        choices=("full_video", "summary"),
        default="full_video",
        help="full_video: 5–20 min whole mp4 (EyeWO-style); summary: EgoToM #summary windows",
    )
    parser.add_argument("--require-local-video", action="store_true", default=True)
    parser.add_argument("--all-videos", action="store_true", help="Do not require the mp4 on disk")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    video_dir = Path(cfg["paths"]["ego4d_video_dir"])
    ffprobe = cfg["paths"]["ffprobe"]
    stream_cfg = cfg.get("stream") or {}
    min_dur = float(stream_cfg.get("min_duration_sec", 300))
    max_dur = float(stream_cfg.get("max_duration_sec", 1200))
    nar_path = Path(cfg["paths"]["ego4d_annotations_dir"]) / "narration.json"
    print(f"loading {nar_path} ...")
    data = json.loads(nar_path.read_text(encoding="utf-8"))

    vuids = list(data.keys())
    durations: dict[str, float] = {}
    if args.mode == "full_video":
        jobs = [(vuid, str(local_video_path(video_dir, vuid)), ffprobe) for vuid in vuids]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_probe_one, job) for job in jobs]
            for fut in as_completed(futs):
                vuid, dur = fut.result()
                if dur is not None:
                    durations[vuid] = dur
        print(f"probed durations for {len(durations)}/{len(vuids)} local videos")

    rows = []
    reasons: Counter[str] = Counter()
    n_local = 0
    for vuid, rec in data.items():
        video_path = local_video_path(video_dir, vuid)
        has_video = video_path.exists()
        if has_video:
            n_local += 1
        if args.require_local_video and not args.all_videos and not has_video:
            continue

        if args.mode == "summary":
            clip_iter = iter_summary_clips(vuid, rec)
        else:
            dur = durations.get(vuid)
            if dur is None:
                continue
            if not (min_dur <= dur <= max_dur):
                reasons["video_length"] += 1
                continue
            clip_iter = iter_full_video_streams(
                vuid,
                rec,
                dur,
                min_duration=min_dur,
                max_duration=max_dur,
            )

        for clip in clip_iter:
            if not clip["filter_ok"]:
                reasons[clip["filter_reason"]] += 1
                continue
            rows.append(
                clip_record_from_iter(
                    clip,
                    has_video=has_video,
                    video_path=video_path if has_video else None,
                )
            )

    out = ROOT / "data" / "source_clips.jsonl"
    write_jsonl(out, rows)
    print(f"mode={args.mode} duration=[{min_dur}, {max_dur}]s")
    print(f"local videos seen: {n_local}")
    print(f"kept streams: {len(rows)} -> {out}")
    print("rejected:", dict(reasons))


if __name__ == "__main__":
    main()
