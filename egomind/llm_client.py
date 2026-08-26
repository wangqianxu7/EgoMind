"""OpenAI-compatible client for a remote instruction-tuned LLM (QA synthesis)."""

from __future__ import annotations

import os

from openai import OpenAI

MODEL = os.environ.get("QWEN122B_MODEL", "Qwen3.5-122B-A10B")


def pick_client(timeout: int = 180) -> OpenAI:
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
    last_err = None
    for base in bases:
        client = OpenAI(base_url=base, api_key=api_key, timeout=timeout)
        try:
            client.models.list()
            return client
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"cannot reach synthesis endpoint: {last_err}")


def complete(client: OpenAI, prompt: str, max_tokens: int = 512, temperature: float = 0.4) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()
