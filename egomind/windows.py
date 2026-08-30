"""EyeWO-style labeling windows and 2 FPS frame picks."""

from __future__ import annotations

from typing import Any

from egomind.questions.common import is_camera, is_generic_action


def mean_narration_gap(records: list[dict]) -> float:
    ts = sorted(float(r.get("t_rel", r.get("timestamp_sec", 0.0))) for r in records)
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return (sum(gaps) / len(gaps)) if gaps else 5.0


def get_seq_frames(n_total: int, n_keep: int) -> list[int]:
    """EyeWO uniform mid-bin sample. Indices into a 2 FPS frame list."""
    if n_keep <= 0:
        return []
    if n_total <= n_keep:
        return list(range(n_total))
    seg = float(n_total - 1) / n_keep
    out = []
    for i in range(n_keep):
        a = int(round(seg * i))
        b = int(round(seg * (i + 1)))
        out.append((a + b) // 2)
    return out


def frame_sample_times(
    t0: float,
    t1: float,
    *,
    sample_fps: float = 2.0,
    max_frames: int = 8,
) -> list[float]:
    """2 FPS grid inside [t0, t1), then mid-bin downsample to max_frames."""
    if t1 <= t0 or max_frames <= 0:
        return []
    n = max(1, int(round((t1 - t0) * sample_fps)))
    grid = []
    for i in range(n):
        t = t0 + (i + 0.5) / sample_fps
        if t < t1 - 1e-6:
            grid.append(t)
    if not grid:
        grid = [(t0 + t1) / 2.0]
    idxs = get_seq_frames(len(grid), min(max_frames, len(grid)))
    return [round(grid[i], 3) for i in idxs]


def narration_windows(
    records: list[dict],
    duration: float,
    *,
    alpha: float = 4.9,
    min_window_sec: float = 2.0,
    max_window_sec: float = 8.0,
    merge_gap: float = 1.0,
) -> list[dict[str, Any]]:
    """Center a short window on each distinctive #C narration (EyeWO beta/alpha)."""
    beta = mean_narration_gap(records)
    width = min(max_window_sec, max(min_window_sec, beta / max(alpha, 1e-6)))
    half = 0.5 * width
    raw: list[dict[str, Any]] = []
    for rec in records:
        text = rec.get("text") or rec.get("narration_text") or ""
        t = float(rec.get("t_rel", rec.get("timestamp_sec", 0.0)))
        if t < 0.5 or t > duration - 0.5:
            continue
        if rec.get("uncertain") or not is_camera(text) or is_generic_action(text):
            continue
        t0 = max(0.0, t - half)
        t1 = min(duration, t + half)
        if t1 - t0 < 0.5:
            continue
        raw.append({"t0": t0, "t1": t1, "stamp": t, "narration": text})
    raw.sort(key=lambda w: w["stamp"])
    return _merge_windows(raw, merge_gap)


def _merge_windows(windows: list[dict], merge_gap: float) -> list[dict]:
    if not windows:
        return []
    out = [dict(windows[0])]
    for w in windows[1:]:
        prev = out[-1]
        if w["t0"] <= prev["t1"] + merge_gap:
            prev["t1"] = max(prev["t1"], w["t1"])
            prev["narration"] = prev["narration"] + " | " + w["narration"]
        else:
            out.append(dict(w))
    return out


def sliding_windows(
    duration: float,
    window_sec: float = 8.0,
    overlap: float = 2.0,
) -> list[tuple[float, float]]:
    step = max(1.0, window_sec - overlap)
    out: list[tuple[float, float]] = []
    t = 0.0
    while t < duration - 1.0:
        out.append((t, min(duration, t + window_sec)))
        t += step
    return out


def labeling_windows(
    records: list[dict],
    duration: float,
    scfg: dict[str, Any],
) -> list[tuple[float, float]]:
    mode = str(scfg.get("window_mode") or "narration")
    if mode == "sliding":
        return sliding_windows(
            duration,
            float(scfg.get("window_sec") or 8.0),
            float(scfg.get("overlap_sec") or 2.0),
        )
    wins = narration_windows(
        records,
        duration,
        alpha=float(scfg.get("alpha") or 4.9),
        min_window_sec=float(scfg.get("min_window_sec") or 2.0),
        max_window_sec=float(scfg.get("max_window_sec") or 8.0),
        merge_gap=float(scfg.get("overlap_sec") or 1.0),
    )
    return [(w["t0"], w["t1"]) for w in wins]
