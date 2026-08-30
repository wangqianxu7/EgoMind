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

from egomind.config import load_data_config, stream_cfg
from egomind.io import write_jsonl
from egomind.run_manifest import write_run_manifest
from egomind.source_clips import (
    clip_record_from_iter,
    iter_full_video_streams,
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


def _bucket(value: float, edges: list[float]) -> str:
    for i, edge in enumerate(edges):
        if value < edge:
            prev = edges[i - 1] if i else 0
            return f"[{prev:g},{edge:g})"
    return f">={edges[-1]:g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--require-local-video", action="store_true", default=True)
    parser.add_argument("--all-videos", action="store_true", help="Do not require the mp4 on disk")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    scfg = stream_cfg(cfg)
    video_dir = Path(cfg["paths"]["ego4d_video_dir"])
    ffprobe = cfg["paths"]["ffprobe"]
    min_dur = float(scfg["min_duration_sec"])
    max_dur = float(scfg["max_duration_sec"])
    min_nar = int(scfg["min_narrations_per_5min"])
    max_nar = int(scfg["max_narrations_per_5min"])
    min_cam = float(scfg["min_camera_ratio"])
    reject_uncertain = bool(scfg["reject_uncertain_full_video"])
    pad = float(scfg["uncertain_pad_sec"])
    nar_path = Path(cfg["paths"]["ego4d_annotations_dir"]) / "narration.json"
    print(f"loading {nar_path} ...")
    data = json.loads(nar_path.read_text(encoding="utf-8"))

    vuids = list(data.keys())
    durations: dict[str, float] = {}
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
    duration_hist: Counter[str] = Counter()
    density_hist: Counter[str] = Counter()
    n_local = 0
    n_seen = 0
    for vuid, rec in data.items():
        video_path = local_video_path(video_dir, vuid)
        has_video = video_path.exists()
        if has_video:
            n_local += 1
        if args.require_local_video and not args.all_videos and not has_video:
            continue

        dur = durations.get(vuid)
        if dur is None:
            reasons["missing_probe"] += 1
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
            min_camera_ratio=min_cam,
            min_narrations_per_5min=min_nar,
            max_narrations_per_5min=max_nar,
            reject_uncertain=reject_uncertain,
            uncertain_pad_sec=pad,
        )

        for clip in clip_iter:
            n_seen += 1
            duration_hist[_bucket(float(clip["clip_duration"]), [300, 600, 900, 1200])] += 1
            density_hist[_bucket(float(clip["n_narrations"]), [60, 120, 240, 480, 720])] += 1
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
    stats = {
        "mode": "full_video",
        "duration_range_sec": [min_dur, max_dur],
        "density_per_5min": [min_nar, max_nar],
        "min_camera_ratio": min_cam,
        "reject_uncertain_full_video": reject_uncertain,
        "local_videos_seen": n_local,
        "streams_considered": n_seen,
        "kept_streams": len(rows),
        "rejected": dict(reasons),
        "duration_hist": dict(duration_hist),
        "narration_count_hist": dict(density_hist),
        "output": str(out),
    }
    write_run_manifest("select_source_clips", cfg, extra=stats)
    print(f"mode=full_video duration=[{min_dur}, {max_dur}]s density/5min=[{min_nar},{max_nar}]")
    print(f"local videos seen: {n_local}")
    print(f"considered streams: {n_seen}")
    print(f"kept streams: {len(rows)} -> {out}")
    print("rejected:", dict(reasons))
    print("duration hist:", dict(duration_hist))
    print("narration-count hist:", dict(density_hist))


if __name__ == "__main__":
    main()
