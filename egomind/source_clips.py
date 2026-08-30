"""Select Ego4D full-video streams for EgoMind."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

UNCERTAIN = re.compile(r"#unknown|#unsure", re.I)
CAMERA = re.compile(r"^#C\b", re.I)

DEFAULT_MIN_VIDEO_SEC = 300.0
DEFAULT_MAX_VIDEO_SEC = 1200.0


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
    return sorted(out, key=lambda x: float(x["timestamp_sec"]))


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


def narration_density_bounds(
    duration: float,
    base_duration: float = 300.0,
    min_per_5min: int = 60,
    max_per_5min: int = 180,
) -> tuple[int, int]:
    """Scale EgoToM's 60–180 lines / 5 min to longer streams."""
    scale = max(1.0, duration / base_duration)
    return int(round(min_per_5min * scale)), int(round(max_per_5min * scale))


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


def passes_full_video_stream_filter(
    duration: float,
    stats: dict[str, Any],
    *,
    min_duration: float = DEFAULT_MIN_VIDEO_SEC,
    max_duration: float = DEFAULT_MAX_VIDEO_SEC,
    min_camera_ratio: float = 0.60,
    min_narrations_per_5min: int = 60,
    max_narrations_per_5min: int = 180,
    reject_uncertain: bool = False,
) -> tuple[bool, str]:
    if duration < min_duration - 1e-3:
        return False, "short_video"
    if duration > max_duration + 1e-3:
        return False, "long_video"
    if reject_uncertain and stats["n_uncertain"] > 0:
        return False, "uncertain"
    min_nar, max_nar = narration_density_bounds(
        duration,
        min_per_5min=min_narrations_per_5min,
        max_per_5min=max_narrations_per_5min,
    )
    if stats["n_narrations"] < min_nar:
        return False, "narration_sparse"
    if stats["n_narrations"] > max_nar:
        return False, "narration_dense"
    if stats["camera_ratio"] < min_camera_ratio:
        return False, "camera_ratio"
    return True, "ok"


def uncertain_intervals(
    narrations: list[dict],
    clip_start: float,
    duration: float,
    pad_sec: float = 5.0,
) -> list[list[float]]:
    """Local spans around #unknown/#unsure lines; do not drop the stream."""
    spans: list[list[float]] = []
    for n in narrations:
        if not uncertain(n.get("narration_text") or n.get("text") or ""):
            continue
        t = float(n.get("timestamp_sec", n.get("t_abs", n.get("t_rel", 0.0))))
        if "t_rel" in n and "timestamp_sec" not in n and "t_abs" not in n:
            rel = float(n["t_rel"])
        else:
            rel = t - clip_start
        lo = max(0.0, rel - pad_sec)
        hi = min(duration, rel + pad_sec)
        spans.append([round(lo, 3), round(hi, 3)])
    return _merge_spans(spans)


def _merge_spans(spans: list[list[float]]) -> list[list[float]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: s[0])
    out = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlaps_uncertain(t: float, spans: list[list[float]]) -> bool:
    return any(a - 1e-6 <= t <= b + 1e-6 for a, b in spans)


def pick_summary_text(summaries: list[dict]) -> str:
    texts = []
    for s in summaries or []:
        text = str(s.get("summary_text", "")).strip()
        if text and text not in texts:
            texts.append(text)
    if not texts:
        return ""
    return max(texts, key=len)


def iter_full_video_streams(
    video_uid: str,
    video_rec: dict,
    video_duration: float,
    *,
    min_duration: float = DEFAULT_MIN_VIDEO_SEC,
    max_duration: float = DEFAULT_MAX_VIDEO_SEC,
    min_camera_ratio: float = 0.60,
    min_narrations_per_5min: int = 60,
    max_narrations_per_5min: int = 180,
    reject_uncertain: bool = False,
    uncertain_pad_sec: float = 5.0,
) -> Iterable[dict]:
    """One stream per narration pass on the full mp4 (EyeWO-style unit)."""
    if not (min_duration - 1e-3 <= video_duration <= max_duration + 1e-3):
        return
    for pass_name in ("narration_pass_1", "narration_pass_2"):
        block = video_rec.get(pass_name) or {}
        if not isinstance(block, dict):
            continue
        narrations = clip_narrations(block.get("narrations") or [], 0.0, video_duration)
        if not narrations:
            continue
        stats = clip_stats(narrations)
        ok, reason = passes_full_video_stream_filter(
            video_duration,
            stats,
            min_duration=min_duration,
            max_duration=max_duration,
            min_camera_ratio=min_camera_ratio,
            min_narrations_per_5min=min_narrations_per_5min,
            max_narrations_per_5min=max_narrations_per_5min,
            reject_uncertain=reject_uncertain,
        )
        spans = uncertain_intervals(narrations, 0.0, video_duration, pad_sec=uncertain_pad_sec)
        yield {
            "cuid": f"{video_uid}~{pass_name}~full",
            "vuid": video_uid,
            "stream_mode": "full_video",
            "pass_name": pass_name,
            "summary_index": None,
            "clip_start_time": 0.0,
            "clip_end_time": video_duration,
            "clip_duration": video_duration,
            "summary_text": pick_summary_text(block.get("summaries") or []),
            "annotation_uid": None,
            **stats,
            "filter_ok": ok,
            "filter_reason": reason,
            "uncertain_intervals": spans,
            "narrations": narrations,
        }


def local_video_path(video_dir: Path, vuid: str) -> Path:
    return Path(video_dir) / f"{vuid}.mp4"


def clip_record_from_iter(clip: dict, *, has_video: bool, video_path: Path | None) -> dict:
    start = float(clip["clip_start_time"])
    duration = float(clip["clip_duration"])
    records = [
        {
            "t_abs": float(n["timestamp_sec"]),
            "t_rel": float(n["timestamp_sec"]) - start,
            "text": n.get("narration_text", ""),
            "uncertain": uncertain(n.get("narration_text", "")),
        }
        for n in clip["narrations"]
    ]
    return {
        "schema_version": "egomind-0.2",
        "cuid": clip["cuid"],
        "vuid": clip["vuid"],
        "stream_mode": clip.get("stream_mode", "full_video"),
        "pass_name": clip["pass_name"],
        "summary_index": clip["summary_index"],
        "clip_start_time": start,
        "clip_end_time": float(clip["clip_end_time"]),
        "clip_duration": duration,
        "summary_text": clip["summary_text"],
        "n_narrations": clip["n_narrations"],
        "n_camera_wearer": clip["n_camera_wearer"],
        "n_uncertain": clip.get("n_uncertain", 0),
        "camera_ratio": clip["camera_ratio"],
        "uncertain_intervals": clip.get("uncertain_intervals")
        or uncertain_intervals(clip["narrations"], start, duration),
        "has_video": has_video,
        "source_video": str(video_path) if has_video and video_path else None,
        "narrations_full": format_narration_block(clip["narrations"], start),
        "narration_records": records,
    }
