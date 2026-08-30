"""Parse EgoToM-style free-form LLM responses and apply §3.3 automatic filters."""

from __future__ import annotations

import re
from typing import Any

from egomind.egotom_prompts import GOAL_KEYWORDS
from egomind.source_clips import format_clip_time

TS_RE = re.compile(r"(\d+)\s*m\s*:\s*(\d+)\s*s", re.I)


def parse_mmss(text: str) -> float | None:
    m = TS_RE.search(text or "")
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def _field(blob: str, label: str) -> str | None:
    pat = rf"{label}\s*:\s*(.+?)(?:\n(?:[A-Z][^\n]{{0,40}}:)|$)"
    m = re.search(pat, blob, re.S | re.I)
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(1)).strip(" `\"'\n\t")


def parse_stage1(text: str) -> dict[str, Any] | None:
    blob = (text or "").strip()
    if not blob:
        return None
    transition = _field(blob, r"Transition point")
    goal = _field(blob, r"Future goal")
    actions = _field(blob, r"Next actions")
    belief = _field(blob, r"C['’]?s belief")
    if not all([transition, goal, actions, belief]):
        return None
    t = parse_mmss(transition)
    if t is None:
        return None
    return {
        "transition_text": transition,
        "transition_rel_sec": t,
        "gt_goal": goal,
        "gt_actions": actions,
        "gt_belief": belief,
    }


def parse_numbered(text: str, labels: list[str]) -> list[str] | None:
    blob = (text or "").strip()
    out = []
    for label in labels:
        val = _field(blob, re.escape(label))
        if not val:
            return None
        out.append(val)
    return out


def parse_wrong_goals(text: str) -> list[str] | None:
    return parse_numbered(text, ["Wrong goal 1", "Wrong goal 2", "Wrong goal 3"])


def parse_alt_belief_action(text: str) -> list[tuple[str, str]] | None:
    beliefs = parse_numbered(
        text, ["Alternative belief 1", "Alternative belief 2", "Alternative belief 3"]
    )
    actions = parse_numbered(
        text,
        [
            "Alternative next actions 1",
            "Alternative next actions 2",
            "Alternative next actions 3",
        ],
    )
    if not beliefs or not actions:
        return None
    return list(zip(beliefs, actions))


def parse_simplified_actions(text: str) -> list[str] | None:
    return parse_numbered(
        text, ["Simplified sentence 1", "Simplified sentence 2", "Simplified sentence 3"]
    )


def keyword_bad_goal(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in GOAL_KEYWORDS)


def filter_alt_goals(goals: list[str]) -> list[str]:
    return [g for g in goals if g and not keyword_bad_goal(g)]


def word_len(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text or ""))


def length_ok(gt: str, alts: list[str], ratio: float = 1.4) -> bool:
    if not alts:
        return False
    g = word_len(gt)
    ws = [word_len(a) for a in alts]
    if g <= 0 or min(ws) <= 0:
        return False
    if g > ratio * max(ws):
        return False
    if min(ws) > ratio * g:
        return False
    return True


def transition_window_ok(
    t_rel: float,
    duration: float | None = None,
    *,
    t_min: float = 150.0,
    t_max: float = 270.0,
) -> bool:
    """Transition must sit in the latter half; window scales for long streams."""
    if duration is None:
        return t_min <= t_rel <= t_max
    if t_rel < 0.5 * duration - 1e-6:
        return False
    lo = max(t_min, 0.5 * duration)
    hi = min(t_max if duration <= 300.0 else 0.9 * duration, duration - 30.0)
    return lo <= t_rel <= hi


def pairwise_too_similar(texts: list[str], thresh: float = 0.94) -> bool:
    """Cheap token Jaccard stand-in when sentence-transformers is unavailable."""
    def toks(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9']+", (s or "").lower()))

    sets = [toks(s) for s in texts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            if not a or not b:
                continue
            sim = len(a & b) / len(a | b)
            if sim >= thresh:
                return True
    return False


def format_prefix_narrations(narrations: list[dict], clip_start: float, t_rel: float) -> str:
    from egomind.source_clips import format_narration_block

    cutoff = clip_start + t_rel
    prefix = [n for n in narrations if float(n["timestamp_sec"]) <= cutoff + 1e-6]
    return format_narration_block(prefix, clip_start)
