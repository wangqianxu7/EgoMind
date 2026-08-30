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
    defaults = {
        "mode": "full_video",
        "min_duration_sec": 300,
        "max_duration_sec": 1200,
        "min_narrations_per_5min": 60,
        "max_narrations_per_5min": 180,
        "min_camera_ratio": 0.60,
        "reject_uncertain_full_video": False,
        "uncertain_pad_sec": 5.0,
    }
    return {**defaults, **(cfg.get("stream") or {})}


def qa_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "mix": {
            "descriptive": 0.15,
            "explanatory": 0.35,
            "predictive": 0.35,
            "counterfactual": 0.15,
        },
        "max_per_stream": {
            "descriptive": 4,
            "explanatory": 4,
            "predictive": 4,
            "counterfactual": 2,
        },
        "score_threshold": 0.55,
    }
    raw = cfg.get("qa") or {}
    return {
        **defaults,
        **raw,
        "mix": {**defaults["mix"], **(raw.get("mix") or {})},
        "max_per_stream": {**defaults["max_per_stream"], **(raw.get("max_per_stream") or {})},
    }


def scene_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "window_mode": "narration",
        "alpha": 4.9,
        "min_window_sec": 2.0,
        "max_window_sec": 8.0,
        "window_sec": 8.0,
        "overlap_sec": 1.0,
        "merge_iou": 0.4,
        "score_threshold": 0.55,
    }
    return {**defaults, **(cfg.get("scene") or {})}


def vlm_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "model": "Qwen3-VL-32B-Instruct",
        "model_path": "/mnt/data_oss/models/Qwen3-VL-32B-Instruct",
        "base_url": "http://127.0.0.1:8090/v1",
        "api_key": "EMPTY",
        "frames_per_window": 8,
        "sample_fps": 2.0,
        "frame_height": 336,
        "timeout_sec": 180,
    }
    return {**defaults, **(cfg.get("vlm") or {})}
