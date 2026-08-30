"""Write a provenance manifest for each pipeline run."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from egomind.config import PROJECT_ROOT
from egomind.io import write_json
from egomind.schema import SCHEMA_VERSION


def git_commit(root: Path | None = None) -> str | None:
    cwd = root or PROJECT_ROOT
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except OSError:
        return None
    return None


def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def build_run_manifest(
    *,
    stage: str,
    cfg: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "seed": (cfg or {}).get("seed"),
        "config_hash": config_hash(cfg) if cfg else None,
        "models": {
            "llm": os.environ.get("EGOMIND_VLM_MODEL") or os.environ.get("QWEN122B_MODEL"),
            "vlm": os.environ.get("EGOMIND_VLM_MODEL", "Qwen3-VL-32B-Instruct"),
            "vlm_base": os.environ.get("EGOMIND_VLM_BASE_URL", "http://127.0.0.1:8090/v1"),
        },
        "input_versions": {
            "ego4d_video_dir": ((cfg or {}).get("paths") or {}).get("ego4d_video_dir"),
            "ego4d_annotations_dir": ((cfg or {}).get("paths") or {}).get("ego4d_annotations_dir"),
        },
    }
    if extra:
        rec.update(extra)
    return rec


def write_run_manifest(
    stage: str,
    cfg: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    path: Path | str | None = None,
) -> dict[str, Any]:
    rec = build_run_manifest(stage=stage, cfg=cfg, extra=extra)
    dest = Path(path) if path else PROJECT_ROOT / "data" / "run_manifest.json"
    write_json(dest, rec)
    return rec
