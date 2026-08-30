from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg = load_yaml(path or PROJECT_ROOT / "configs" / "data.yaml")
    paths = cfg.setdefault("paths", {})
    for key in ("ffmpeg", "ffprobe"):
        p = Path(paths.get(key, key))
        if not p.is_absolute():
            paths[key] = str(PROJECT_ROOT / p)
    return cfg


def stream_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("stream") or {
        "mode": "full_video",
        "min_duration_sec": 300,
        "max_duration_sec": 1200,
        "min_narrations_per_5min": 60,
        "max_narrations_per_5min": 180,
        "min_camera_ratio": 0.60,
    }
