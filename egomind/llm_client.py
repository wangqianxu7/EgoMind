"""OpenAI-compatible client for a remote instruction-tuned LLM (QA synthesis).

Uses the stdlib HTTP stack so the review UI can synthesize without the
`openai` package being installed in the venv.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

MODEL = os.environ.get("QWEN122B_MODEL", "Qwen3.5-122B-A10B")


@dataclass
class HttpLLM:
    base_url: str
    api_key: str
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


def pick_client(timeout: int = 180) -> HttpLLM:
    api_key = os.environ.get("QWEN122B_API_KEY")
    if not api_key:
        raise RuntimeError("Set QWEN122B_API_KEY before running synthesis.")
    bases = [
        url
        for url in (
            os.environ.get("QWEN122B_BASE_URL"),
            os.environ.get("QWEN122B_BASE_URL_FALLBACK"),
        )
        if url
    ]
    if not bases:
        raise RuntimeError("Set QWEN122B_BASE_URL to an OpenAI-compatible endpoint.")
    last_err: Exception | None = None
    for base in bases:
        client = HttpLLM(base_url=base, api_key=api_key, timeout=timeout)
        try:
            client.request("GET", "/models")
            return client
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"cannot reach synthesis endpoint: {last_err}")


def complete(client: HttpLLM, prompt: str, max_tokens: int = 512, temperature: float = 0.4) -> str:
    resp = client.request(
        "POST",
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    )
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty completion: {str(resp)[:300]}")
    return ((choices[0].get("message") or {}).get("content") or "").strip()
