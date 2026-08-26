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


def prefix_from_context(
    ffmpeg: str | Path,
    context_path: Path,
    dst: Path,
    duration: float,
    height: int = 480,
    crf: int = 23,
    preset: str = "veryfast",
) -> None:
    crop_segment(
        ffmpeg=ffmpeg,
        src=context_path,
        dst=dst,
        start=0.0,
        duration=duration,
        height=height,
        crf=crf,
        preset=preset,
    )


def video_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg["video"]
