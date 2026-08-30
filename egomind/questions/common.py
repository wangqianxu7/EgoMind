"""Shared helpers for D/E/P/C generators."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from egomind.pack import COGNITIVE
from egomind.schema import SCHEMA_VERSION, as_interval_lists, mcq_block

GENERIC_TOKS = {
    "walks",
    "walk",
    "walking",
    "stands",
    "stand",
    "standing",
    "looks",
    "look",
    "looking",
    "turns",
    "turn",
    "sits",
    "sit",
    "sitting",
    "talks",
    "moves",
    "move",
    "moving",
    "raises",
    "raise",
    "hands",
    "hand",
    "around",
    "towards",
    "toward",
    "itches",
}
STOP = {"c", "a", "an", "the", "with", "on", "in", "to", "from", "her", "his", "and", "of", "at"}

MIN_EVENT_GAP = 18.0
MIN_QUERY_GAP = 30.0
MAX_D = 4
MAX_P = 3
MAX_E = 2
MAX_C = 2
P_MIN_DT = 8.0
P_MAX_DT = 50.0


def rng(*parts: str) -> random.Random:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def strip_tag(text: str) -> str:
    return re.sub(r"^#[CcOo]\s*", "", str(text)).strip(" .-")


def tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", strip_tag(text).lower()) if w not in STOP}


def is_camera(text: str) -> bool:
    return bool(re.search(r"^#C\b", str(text).strip(), re.I))


def is_generic_action(text: str) -> bool:
    toks = tokenize(text)
    return len(toks - GENERIC_TOKS) <= 1


def shuffle_choices(gt: str, alts: list[str], r: random.Random) -> tuple[list[str], int]:
    choices = [gt, *alts]
    r.shuffle(choices)
    return choices, choices.index(gt)


def distractors(answer: str, pool: list[str], r: random.Random, k: int = 3) -> list[str] | None:
    ans = answer.lower()
    uniq = []
    for p in pool:
        if p.lower() == ans or p in uniq:
            continue
        uniq.append(p)
    r.shuffle(uniq)
    if len(uniq) < k:
        return None
    return uniq[:k]


def select_events(records: list[dict], duration: float) -> list[dict]:
    """Keep distinctive #C narrations, spaced out."""
    cand = []
    for rec in records:
        text = rec.get("text") or rec.get("narration_text") or ""
        if not is_camera(text) or is_generic_action(text):
            continue
        t = float(rec.get("t_rel", rec.get("timestamp_sec", 0.0)))
        if t < 1.0 or t > duration - 1.0:
            continue
        if rec.get("uncertain"):
            continue
        cand.append({"t": t, "text": strip_tag(text), "objects": rec.get("objects") or []})
    cand.sort(key=lambda e: e["t"])
    kept: list[dict] = []
    for e in cand:
        if kept and e["t"] - kept[-1]["t"] < MIN_EVENT_GAP:
            continue
        if kept and e["text"].lower() == kept[-1]["text"].lower():
            continue
        kept.append(e)
    return kept


def spread(events: list[dict], k: int) -> list[dict]:
    if len(events) <= k:
        return events
    if k <= 1:
        return events[:1]
    out = []
    for i in range(k):
        out.append(events[round(i * (len(events) - 1) / (k - 1))])
    seen = set()
    uniq = []
    for e in out:
        key = round(e.get("t", e.get("start", 0.0)), 2)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    return uniq


def _query_t(q: dict) -> float:
    return float(q.get("query_time", q.get("ask_time") or 0.0))


def _valid_end(q: dict) -> float:
    rows = q.get("valid_response_intervals") or q.get("relevant_intervals") or []
    if not rows:
        return _query_t(q) + 4.0
    return max(float(row[1]) for row in rows if len(row) >= 2)


def space_stream_questions(
    items: list[dict],
    min_gap: float = MIN_QUERY_GAP,
) -> list[dict]:
    """Keep one live query at a time: next ask waits until the previous COMMIT window ends."""
    if not items:
        return []
    from itertools import product

    tom, rest = [], []
    for q in items:
        (tom if str(q.get("source") or "").startswith("egotom") else rest).append(q)

    def fits(q: dict, chosen: list[dict]) -> bool:
        qt = _query_t(q)
        for cur in chosen:
            cq = _query_t(cur)
            if qt < _valid_end(cur) - 1e-6:
                return False
            if qt < cq + min_gap:
                return False
        return True

    by: dict[str, list[dict]] = {}
    for q in rest:
        by.setdefault(q.get("task_type") or "", []).append(q)
    for bucket in by.values():
        bucket.sort(key=_query_t)

    types = [t for t in ("descriptive", "explanatory", "predictive", "counterfactual") if by.get(t)]
    chosen: list[dict] = []
    from itertools import combinations

    for k in range(len(types), 0, -1):
        found = False
        for subset in combinations(types, k):
            for combo in product(*(by[t] for t in subset)):
                combo = sorted(combo, key=_query_t)
                placed: list[dict] = []
                ok = True
                for q in combo:
                    if not fits(q, placed):
                        ok = False
                        break
                    placed.append(q)
                if ok:
                    chosen = placed
                    found = True
                    break
            if found:
                break
        if found:
            break
    if not chosen and rest:
        chosen = [sorted(rest, key=_query_t)[0]]
    used = {id(q) for q in chosen}
    for q in sorted(rest, key=_query_t):
        if id(q) in used or not fits(q, chosen):
            continue
        chosen.append(q)
        used.add(id(q))
    have = {q.get("task_type") for q in chosen}
    for q in sorted(rest, key=_query_t):
        typ = q.get("task_type")
        if id(q) in used or typ in have:
            continue
        qt = _query_t(q)
        if any(qt < _valid_end(cur) - 1e-6 for cur in chosen):
            continue
        chosen.append(q)
        used.add(id(q))
        have.add(typ)
    return sorted(chosen + tom, key=_query_t)


def clip_interval(a: float, b: float, duration: float) -> list[float]:
    lo = max(0.0, min(a, b))
    hi = min(duration, max(a, b))
    return [round(lo, 3), round(max(lo, hi), 3)]


def make_question(
    *,
    qid: str,
    cuid: str,
    vuid: str,
    task: str,
    subtype: str,
    question: str,
    choices: list[str],
    idx: int,
    query_time: float,
    earliest: float,
    evidence: list[list[float]],
    valid: list[list[float]],
    source: str,
    draft: bool,
    duration: float,
    target: list[float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict:
    query_time = round(max(0.0, query_time), 3)
    earliest = round(max(query_time, earliest), 3)
    evidence_i = as_interval_lists(evidence)
    valid_i = as_interval_lists(valid) or [[earliest, min(duration, earliest + 4.0)]]
    rec = {
        "schema_version": SCHEMA_VERSION,
        "item_id": qid,
        "qid": qid,
        "cuid": cuid,
        "vuid": vuid,
        "task_type": task,
        "subtype": subtype,
        **COGNITIVE[task],
        "query_time": query_time,
        "ask_time": query_time,
        "earliest_answerable_time": earliest,
        "earliest_answerable": earliest,
        "evidence_intervals": evidence_i,
        "valid_response_intervals": valid_i,
        "target_interval": [round(target[0], 3), round(target[1], 3)] if target else None,
        "relevant_intervals": valid_i,
        "source": source,
        "draft": draft,
        "duration": duration,
        **mcq_block(question, choices, idx),
    }
    if extra:
        rec.update(extra)
    return rec
