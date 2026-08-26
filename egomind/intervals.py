"""Recall relevant time intervals for a question (EyeWO one-to-many, heuristic)."""

from __future__ import annotations

from typing import Iterable

from egomind.narration import Narration, tokenize


GENERIC = {
    "walks", "walk", "walking", "stands", "standing", "looks", "around",
    "moves", "hand", "hands", "talks", "turns",
}


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    gap: float = 4.0,
) -> list[list[float]]:
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    out = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def clip_intervals(
    intervals: list[list[float]],
    t_min: float,
    t_max: float,
) -> list[list[float]]:
    clipped = []
    for start, end in intervals:
        a = max(t_min, start)
        b = min(t_max, end)
        if b - a >= 0.2:
            clipped.append([round(a, 3), round(b, 3)])
    return clipped


def overlap_narrations(
    items: list[Narration],
    query: str,
    pad: float = 2.5,
    min_hits: int = 1,
) -> list[Narration]:
    qtok = tokenize(query)
    hits = []
    for n in items:
        hits_n = tokenize(n.text) & qtok
        if len(hits_n) >= min_hits:
            hits.append(n)
    return hits


def intervals_from_narrations(
    items: Iterable[Narration],
    pad: float = 2.5,
    duration: float | None = None,
) -> list[list[float]]:
    raw = []
    for n in items:
        start = max(0.0, n.t_sec - pad)
        end = n.t_sec + pad
        if duration is not None:
            end = min(duration, end)
        raw.append((start, end))
    return merge_intervals(raw)


def is_generic_action(text: str) -> bool:
    toks = tokenize(text)
    content = toks - GENERIC
    return len(content) <= 1
