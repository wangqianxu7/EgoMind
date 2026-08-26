from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_config(path: Path | str | None = None) -> dict[str, Any]:
    return load_yaml(path or PROJECT_ROOT / "configs" / "data.yaml")


def load_model_config(path: Path | str | None = None) -> dict[str, Any]:
    return load_yaml(path or PROJECT_ROOT / "configs" / "model.yaml")
