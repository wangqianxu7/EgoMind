"""Select 5-minute Ego4D clips from #summary markers (EgoToM §3.1)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

UNCERTAIN = re.compile(r"#unknown|#unsure", re.I)
CAMERA = re.compile(r"^#C\b", re.I)


def format_clip_time(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}m:{sec % 60:02d}s"


def camera_wearer(text: str) -> bool:
    return bool(CAMERA.search(str(text).strip()))


def uncertain(text: str) -> bool:
    return bool(UNCERTAIN.search(str(text)))


def clip_narrations(
    narrations: list[dict],
    start_sec: float,
    end_sec: float,
) -> list[dict]:
    out = []
    for n in narrations:
        t = float(n.get("timestamp_sec", 0.0))
        if start_sec - 1e-6 <= t <= end_sec + 1e-6:
            out.append(n)
    return out


def format_narration_block(narrations: list[dict], clip_start: float) -> str:
    lines = []
    for n in narrations:
        rel = float(n["timestamp_sec"]) - clip_start
        text = str(n.get("narration_text", "")).strip()
        lines.append(f"    {format_clip_time(rel)} | {text}")
    return "\n".join(lines)


def clip_stats(narrations: list[dict]) -> dict[str, Any]:
    n = len(narrations)
    n_c = sum(1 for x in narrations if camera_wearer(x.get("narration_text", "")))
    n_bad = sum(1 for x in narrations if uncertain(x.get("narration_text", "")))
    return {
        "n_narrations": n,
        "n_camera_wearer": n_c,
        "n_uncertain": n_bad,
        "camera_ratio": (n_c / n) if n else 0.0,
    }


def passes_egotom_clip_filter(
    duration: float,
    stats: dict[str, Any],
    min_duration: float = 300.0,
    min_nar: int = 60,
    max_nar: int = 180,
    min_camera_ratio: float = 0.60,
) -> tuple[bool, str]:
    if duration < min_duration - 1e-3:
        return False, "short_clip"
    if stats["n_uncertain"] > 0:
        return False, "uncertain"
    if not (min_nar <= stats["n_narrations"] <= max_nar):
        return False, "narration_density"
    if stats["camera_ratio"] < min_camera_ratio:
        return False, "camera_ratio"
    return True, "ok"


def iter_summary_clips(video_uid: str, video_rec: dict) -> Iterable[dict]:
    for pass_name in ("narration_pass_1", "narration_pass_2"):
        block = video_rec.get(pass_name) or {}
        if not isinstance(block, dict):
            continue
        narrations = block.get("narrations") or []
        summaries = block.get("summaries") or []
        for i, summary in enumerate(summaries):
            start = float(summary["start_sec"])
            end = float(summary["end_sec"])
            window = clip_narrations(narrations, start, end)
            stats = clip_stats(window)
            duration = end - start
            ok, reason = passes_egotom_clip_filter(duration, stats)
            yield {
                "cuid": f"{video_uid}~{pass_name}~{i}",
                "vuid": video_uid,
                "pass_name": pass_name,
                "summary_index": i,
                "clip_start_time": start,
                "clip_end_time": end,
                "clip_duration": duration,
                "summary_text": str(summary.get("summary_text", "")).strip(),
                "annotation_uid": summary.get("annotation_uid"),
                **stats,
                "filter_ok": ok,
                "filter_reason": reason,
                "narrations": window,
            }


def local_video_path(video_dir: Path, vuid: str) -> Path:
    return Path(video_dir) / f"{vuid}.mp4"
