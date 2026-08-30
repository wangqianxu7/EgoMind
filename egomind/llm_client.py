"""OpenAI-compatible client for the local Qwen3-VL labeling server.

Defaults to the one-GPU vLLM endpoint from scripts/serve_qwen3vl.sh.
Legacy QWEN122B_* env vars are still accepted as a fallback.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence

DEFAULT_BASE = os.environ.get("EGOMIND_VLM_BASE_URL", "http://127.0.0.1:8090/v1")
DEFAULT_MODEL = os.environ.get("EGOMIND_VLM_MODEL", "Qwen3-VL-32B-Instruct")
DEFAULT_KEY = os.environ.get("EGOMIND_VLM_API_KEY", "EMPTY")


@dataclass
class HttpLLM:
    base_url: str
    api_key: str
    model: str = DEFAULT_MODEL
    timeout: int = 180

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[-300:]
            raise RuntimeError(f"{exc.code} {path}: {detail}") from exc
        return json.loads(raw) if raw else {}


def _candidate_bases() -> list[str]:
    seen: list[str] = []
    for url in (
        os.environ.get("EGOMIND_VLM_BASE_URL"),
        DEFAULT_BASE,
        os.environ.get("QWEN122B_BASE_URL"),
        os.environ.get("QWEN122B_BASE_URL_FALLBACK"),
    ):
        if url and url not in seen:
            seen.append(url)
    return seen


def pick_client(timeout: int = 180, *, ping: bool = True) -> HttpLLM:
    api_key = os.environ.get("EGOMIND_VLM_API_KEY") or os.environ.get("QWEN122B_API_KEY") or DEFAULT_KEY
    model = os.environ.get("EGOMIND_VLM_MODEL") or os.environ.get("QWEN122B_MODEL") or DEFAULT_MODEL
    last_err: Exception | None = None
    for base in _candidate_bases():
        client = HttpLLM(base_url=base, api_key=api_key, model=model, timeout=timeout)
        if not ping:
            return client
        try:
            client.request("GET", "/models")
            return client
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(
        f"cannot reach labeling endpoint (tried {_candidate_bases()}): {last_err}. "
        "Start it with bash scripts/serve_qwen3vl.sh"
    )


def encode_jpeg(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def user_content(prompt: str, images: Sequence[bytes] | None = None) -> Any:
    if not images:
        return prompt
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for raw in images:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_jpeg(raw)}"},
            }
        )
    return parts


def complete(
    client: HttpLLM,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.2,
    images: Sequence[bytes] | None = None,
    model: str | None = None,
) -> str:
    resp = client.request(
        "POST",
        "/chat/completions",
        {
            "model": model or client.model,
            "messages": [{"role": "user", "content": user_content(prompt, images)}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    )
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty completion: {str(resp)[:300]}")
    return ((choices[0].get("message") or {}).get("content") or "").strip()
