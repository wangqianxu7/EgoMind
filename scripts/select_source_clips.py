#!/usr/bin/env python3
"""Build EgoToM §3.1 source clips from Ego4D #summary windows. Local video only."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import write_jsonl
from egomind.source_clips import format_narration_block, iter_summary_clips, local_video_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--require-local-video", action="store_true", default=True)
    parser.add_argument("--all-videos", action="store_true", help="Do not require the mp4 on disk")
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    video_dir = Path(cfg["paths"]["ego4d_video_dir"])
    nar_path = Path(cfg["paths"]["ego4d_annotations_dir"]) / "narration.json"
    print(f"loading {nar_path} ...")
    data = json.loads(nar_path.read_text(encoding="utf-8"))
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
        for clip in iter_summary_clips(vuid, rec):
            if not clip["filter_ok"]:
                reasons[clip["filter_reason"]] += 1
                continue
            rows.append(
                {
                    "cuid": clip["cuid"],
                    "vuid": clip["vuid"],
                    "pass_name": clip["pass_name"],
                    "summary_index": clip["summary_index"],
                    "clip_start_time": clip["clip_start_time"],
                    "clip_end_time": clip["clip_end_time"],
                    "clip_duration": clip["clip_duration"],
                    "summary_text": clip["summary_text"],
                    "n_narrations": clip["n_narrations"],
                    "n_camera_wearer": clip["n_camera_wearer"],
                    "camera_ratio": clip["camera_ratio"],
                    "has_video": has_video,
                    "source_video": str(video_path) if has_video else None,
                    "narrations_full": format_narration_block(
                        clip["narrations"], clip["clip_start_time"]
                    ),
                    "narration_records": [
                        {
                            "t_abs": float(n["timestamp_sec"]),
                            "t_rel": float(n["timestamp_sec"]) - clip["clip_start_time"],
                            "text": n.get("narration_text", ""),
                        }
                        for n in clip["narrations"]
                    ],
                }
            )
    out = ROOT / "data" / "source_clips.jsonl"
    write_jsonl(out, rows)
    print(f"local videos seen in narration dump: {n_local}")
    print(f"kept clips: {len(rows)} -> {out}")
    print("rejected:", dict(reasons))


if __name__ == "__main__":
    main()
