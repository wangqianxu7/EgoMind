"""Descriptive questions: what is visible at t_D while the action is happening."""

from __future__ import annotations

import random

from egomind.questions.common import (
    MAX_D,
    is_generic_action,
    make_question,
    select_events,
    shuffle_choices,
    spread,
)
from egomind.questions.wording import _verb_family, clip_words, d_question, short_obj, similar_distractors


def _usable(event: dict) -> bool:
    text = event.get("text") or event.get("action") or ""
    if not text or is_generic_action(text):
        return False
    if _verb_family(event) == "other" and not short_obj(event):
        return False
    return True


def descriptive_questions(
    cuid: str,
    events: list[dict],
    duration: float,
    r: random.Random,
    *,
    vuid: str = "",
    max_n: int = MAX_D,
) -> list[dict]:
    events = [e for e in events if _usable(e)] or events
    chosen = spread(events, max_n)
    pool = [clip_words(e.get("text") or e.get("action") or "", 14) for e in events]
    out = []
    for i, e in enumerate(chosen):
        text = clip_words(e.get("text") or e.get("action") or "", 14)
        alts = similar_distractors(text, pool, r)
        if not alts:
            continue
        choices, idx = shuffle_choices(text, alts, r)
        t = float(e.get("t", e.get("start", 0.0)))
        t1 = float(e.get("end", t + 3.0))
        query = t
        earliest = t
        evidence = [[max(0.0, t - 1.0), min(duration, t1)]]
        valid = [[t, min(duration, t + 5.0)]]
        out.append(
            make_question(
                qid=f"{cuid}|descriptive|{i}|{int(t)}",
                cuid=cuid,
                vuid=vuid or cuid.split("~")[0],
                task="descriptive",
                subtype="state",
                question=d_question(e, r),
                choices=choices,
                idx=idx,
                query_time=query,
                earliest=earliest,
                evidence=evidence,
                valid=valid,
                source="narration_event",
                draft=True,
                duration=duration,
                extra={"event_time": round(t, 3)},
            )
        )
    return out


def from_clip(clip: dict, r: random.Random, max_n: int = MAX_D) -> list[dict]:
    dur = float(clip["clip_duration"])
    events = select_events(clip.get("narration_records") or [], dur)
    return descriptive_questions(clip["cuid"], events, dur, r, vuid=clip.get("vuid", ""), max_n=max_n)
