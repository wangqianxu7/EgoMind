#!/usr/bin/env python3
"""Mine event/intent timelines and route scenes. Use --vlm for Qwen3-VL labeling."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config, scene_cfg, vlm_cfg
from egomind.io import read_jsonl, write_jsonl
from egomind.run_manifest import write_run_manifest
from egomind.scene_mining import (
    build_scene_candidates,
    events_from_narrations,
    intents_from_trial,
    judge_scene,
    merge_events,
    mine_intents,
    mine_window_events,
    rule_scores,
    window_narrations,
)
from egomind.video import extract_jpegs_at
from egomind.windows import frame_sample_times, labeling_windows


def _bind_env(vcfg: dict) -> None:
    os.environ.setdefault("EGOMIND_VLM_BASE_URL", str(vcfg["base_url"]))
    os.environ.setdefault("EGOMIND_VLM_MODEL", str(vcfg["model"]))
    os.environ.setdefault("EGOMIND_VLM_API_KEY", str(vcfg["api_key"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--clips", default=str(ROOT / "data" / "source_clips.jsonl"))
    parser.add_argument("--trials", default=str(ROOT / "data" / "synth_trials.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data" / "scene_candidates.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Label windows with local Qwen3-VL (scripts/serve_qwen3vl.sh)",
    )
    parser.add_argument(
        "--window-mode",
        choices=("narration", "sliding"),
        default=None,
        help="Override scene.window_mode (default: narration, EyeWO-style)",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="Cap VLM windows per clip (0 = all). Useful for a smoke run.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip per-event LLM judging; keep rule scores only.",
    )
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    scfg = scene_cfg(cfg)
    if args.window_mode:
        scfg["window_mode"] = args.window_mode
    vcfg = vlm_cfg(cfg)
    clips = read_jsonl(args.clips)
    if args.limit > 0:
        clips = clips[: args.limit]
    trials = {r["cuid"]: r for r in read_jsonl(args.trials) if r.get("cuid")}
    client = None
    complete = None
    if args.vlm:
        from egomind.llm_client import complete as llm_complete
        from egomind.llm_client import pick_client

        _bind_env(vcfg)
        client = pick_client(timeout=int(vcfg["timeout_sec"]))
        complete = llm_complete
        print(f"VLM labeler: {client.model} @ {client.base_url}")

    rows = []
    rejects: Counter[str] = Counter()
    ffmpeg = cfg["paths"]["ffmpeg"]
    n_windows = 0
    n_frames = 0
    for clip in clips:
        dur = float(clip["clip_duration"])
        src = Path(clip["source_video"]) if clip.get("source_video") else None
        narr_events = events_from_narrations(clip.get("narration_records") or [], dur, cuid=clip["cuid"])
        vlm_events = []
        if client and complete:
            records = clip.get("narration_records") or []
            clip_start = float(clip.get("clip_start_time") or 0.0)
            max_frames = int(vcfg["frames_per_window"])
            sample_fps = float(vcfg.get("sample_fps") or 2.0)
            windows = labeling_windows(records, dur, scfg)
            if args.max_windows > 0:
                windows = windows[: args.max_windows]
            for i, (t0, t1) in enumerate(windows):
                block = window_narrations(records, t0, t1)
                rel_times = frame_sample_times(
                    t0, t1, sample_fps=sample_fps, max_frames=max_frames
                )
                images = []
                if src and src.exists() and rel_times:
                    images = extract_jpegs_at(
                        ffmpeg,
                        src,
                        [clip_start + t for t in rel_times],
                        height=int(vcfg["frame_height"]),
                    )
                    n_frames += len(images)
                n_windows += 1
                print(f"  window {i+1}/{len(windows)}  {t0:.1f}-{t1:.1f}s  frames={len(images)}", flush=True)
                vlm_events.extend(
                    mine_window_events(
                        client,
                        complete,
                        narrations=block,
                        t0=t0,
                        t1=t1,
                        cuid=clip["cuid"],
                        idx=i,
                        images=images or None,
                        frame_times=rel_times,
                    )
                )
        events = merge_events(vlm_events + narr_events, merge_iou=float(scfg["merge_iou"]))
        intents = intents_from_trial(trials.get(clip["cuid"]))
        if client and complete:
            hints = json.dumps(intents, ensure_ascii=False) if intents else ""
            try:
                mined = mine_intents(
                    client,
                    complete,
                    events=events,
                    narrations=clip.get("narrations_full") or "",
                    hints=hints,
                )
                if mined:
                    intents = mined
            except Exception as exc:  # noqa: BLE001
                print(f"  intent mining skipped: {exc}", flush=True)
        judges = None
        if client and complete and not args.skip_judge:
            judges = []
            for i, ev in enumerate(events):
                nxt = events[i + 1] if i + 1 < len(events) else None
                prior = events[i - 1] if i else None
                judges.append(judge_scene(client, complete, ev, rule_scores(ev, nxt, prior)))
        scenes = build_scene_candidates(
            clip,
            events=events,
            intents=intents,
            threshold=float(scfg["score_threshold"]),
            judges=judges,
        )
        if scenes:
            rejects.update(scenes[0].get("_reject_stats") or {})
        for sc in scenes:
            sc.pop("_reject_stats", None)
            if sc.get("selected_types"):
                rows.append(sc)
            else:
                rejects[sc.get("reject_reason") or "unselected"] += 1

    write_jsonl(args.out, rows)
    stats = {
        "n_clips": len(clips),
        "n_scenes": len(rows),
        "vlm": bool(args.vlm),
        "window_mode": scfg.get("window_mode"),
        "n_vlm_windows": n_windows,
        "n_vlm_frames": n_frames,
        "rejects": dict(rejects),
        "output": args.out,
    }
    write_run_manifest("mine_scene_candidates", cfg, extra=stats)
    print(f"wrote {len(rows)} scenes from {len(clips)} clips -> {args.out}")
    print("rejects:", dict(rejects))


if __name__ == "__main__":
    main()
