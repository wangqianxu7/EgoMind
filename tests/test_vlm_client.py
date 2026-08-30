#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.llm_client import encode_jpeg, user_content


def test_text_only_content() -> None:
    assert user_content("hello") == "hello"


def test_image_parts() -> None:
    raw = b"\xff\xd8fakejpeg"
    parts = user_content("describe", images=[raw])
    assert parts[0]["type"] == "text"
    assert parts[1]["type"] == "image_url"
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert encode_jpeg(raw) in url


if __name__ == "__main__":
    test_text_only_content()
    test_image_parts()
    print("test_vlm_client OK")
