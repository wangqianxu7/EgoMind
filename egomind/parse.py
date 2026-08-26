from __future__ import annotations

import json
import re
from typing import Any

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def letter_for(index: int) -> str:
    return LETTERS[index]


def format_choices(choices: list[str]) -> str:
    lines = [f"{letter_for(i)}. {c}" for i, c in enumerate(choices)]
    return "\n".join(lines)


def extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S)
    blob = fenced.group(1) if fenced else None
    if blob is None:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            blob = stripped[start : end + 1]
    obj = None
    if blob:
        try:
            loaded = json.loads(blob)
            if isinstance(loaded, dict):
                obj = loaded
        except json.JSONDecodeError:
            blob2 = re.sub(r",\s*}", "}", blob)
            try:
                loaded = json.loads(blob2)
                if isinstance(loaded, dict):
                    obj = loaded
            except json.JSONDecodeError:
                obj = None
    if obj is None:
        obj = _salvage_fields(stripped)
    return obj


def _salvage_fields(text: str) -> dict[str, Any] | None:
    decision = None
    m = re.search(r'"decision"\s*:\s*"(WAIT|COMMIT)"', text, re.I)
    if m:
        decision = m.group(1).upper()
    choice = None
    cm = re.search(r'"choice"\s*:\s*(null|"(A|B|C|D)"|[0-3])', text, re.I)
    if cm:
        raw = cm.group(1)
        choice = None if raw.lower() == "null" else raw.strip('"').upper()
    conf = None
    km = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', text)
    if km:
        conf = float(km.group(1))
    if decision is None and choice is None:
        return None
    out: dict[str, Any] = {}
    if decision is not None:
        out["decision"] = decision
    if choice is not None or (cm and cm.group(1).lower() == "null"):
        out["choice"] = choice
    if conf is not None:
        out["confidence"] = conf
    out["salvaged"] = True
    return out


def choice_index(parsed: dict[str, Any] | None, n_choices: int) -> int | None:
    if not parsed:
        return None
    raw = parsed.get("choice")
    if raw is None or str(raw).strip().lower() in {"", "null", "none"}:
        return None
    s = str(raw).strip().upper()
    if len(s) == 1 and s in LETTERS[:n_choices]:
        return LETTERS.index(s)
    if s.isdigit():
        i = int(s)
        if 0 <= i < n_choices:
            return i
        if 1 <= i <= n_choices:
            return i - 1
    return None
