from __future__ import annotations

from pathlib import Path

import av
from PIL import Image


def sample_frames(video_path: Path | str, max_frames: int = 16, height: int = 336) -> list[Image.Image]:
    """Uniform, end-inclusive frame sample. Resizes to a vision-token-friendly height."""
    container = av.open(str(video_path))
    try:
        raw = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
    finally:
        container.close()
    if not raw:
        raise RuntimeError(f"no frames decoded from {video_path}")
    if len(raw) == 1 or max_frames <= 1:
        chosen = [raw[-1]]
    elif len(raw) <= max_frames:
        chosen = raw
    else:
        last = len(raw) - 1
        idxs = [round(i * last / (max_frames - 1)) for i in range(max_frames)]
        chosen = [raw[i] for i in idxs]
    return [_resize(im, height) for im in chosen]


def _resize(im: Image.Image, height: int) -> Image.Image:
    w, h = im.size
    if h <= 0:
        return im
    new_h = max(14, (height // 14) * 14)
    new_w = max(14, int(round(w * new_h / h) // 14 * 14))
    return im.resize((new_w, new_h), Image.Resampling.BILINEAR)
