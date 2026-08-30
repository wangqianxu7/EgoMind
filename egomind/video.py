from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


class FFmpegError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}"
        )
    return proc


def probe_duration(ffprobe: str | Path, video_path: Path) -> float:
    proc = _run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
    )
    return float(proc.stdout.strip())


def crop_segment(
    ffmpeg: str | Path,
    src: Path,
    dst: Path,
    start: float,
    duration: float,
    height: int = 480,
    crf: int = 23,
    preset: str = "veryfast",
    fps: float | None = None,
) -> None:
    """Accurate decode-after-seek crop. Re-encodes so timestamps cannot overshoot."""
    if duration <= 0:
        raise ValueError(f"non-positive duration {duration} for {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp.mp4")
    vf = f"scale=-2:{int(height)}"
    if fps is not None:
        vf = f"fps={fps},{vf}"
    cmd = [
        str(ffmpeg),
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        _run(cmd)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def extract_jpegs_at(
    ffmpeg: str | Path,
    src: Path,
    times: list[float],
    height: int = 336,
) -> list[bytes]:
    """Seek-extract one JPEG at each timestamp (seconds in src)."""
    frames: list[bytes] = []
    for t in times:
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{float(t):.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-vf",
            f"scale=-2:{int(height)}",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            continue
        frames.append(proc.stdout)
    return frames


def extract_window_jpegs(
    ffmpeg: str | Path,
    src: Path,
    start: float,
    end: float,
    n_frames: int | None = None,
    height: int = 336,
    sample_fps: float = 2.0,
    max_frames: int = 8,
    times: list[float] | None = None,
) -> list[bytes]:
    """2 FPS grid in [start, end), then EyeWO mid-bin downsample to max_frames."""
    from egomind.windows import frame_sample_times

    if times is None:
        times = frame_sample_times(
            start,
            end,
            sample_fps=sample_fps,
            max_frames=int(n_frames or max_frames),
        )
    return extract_jpegs_at(ffmpeg, src, times, height=height)


def video_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg["video"]
