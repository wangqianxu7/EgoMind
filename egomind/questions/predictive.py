"""Predictive questions: asked before the target action."""

from __future__ import annotations

import random

from egomind.questions.common import (
    MAX_P,
    P_MAX_DT,
    P_MIN_DT,
    make_question,
    select_events,
    shuffle_choices,
)
from egomind.questions.wording import p_question, similar_distractors


def atomic_predictive_questions(
    cuid: str,
    events: list[dict],
    duration: float,
    r: random.Random,
    *,
    vuid: str = "",
    max_n: int = MAX_P,
) -> list[dict]:
    pool = [e.get("text") or e.get("action") or "" for e in events]
    out = []
    last_ask = -1e9
    for i, e in enumerate(events[:-1]):
        if len(out) >= max_n:
            break
        nxt = events[i + 1]
        t = float(e.get("t", e.get("start", 0.0)))
        t_end = float(e.get("end", t + 2.0))
        nxt_t = float(nxt.get("t", nxt.get("start", 0.0)))
        nxt_end = float(nxt.get("end", nxt_t + 3.0))
        dt = nxt_t - t
        if dt < P_MIN_DT or dt > P_MAX_DT:
            continue
        answer = nxt.get("text") or nxt.get("action") or ""
        alts = similar_distractors(answer, pool, r)
        if not alts:
            continue
        query = min(t_end + 1.0, nxt_t - 6.0)
        if query < t + 0.5 or query >= nxt_t - 1.0:
            continue
        if query - last_ask < 25.0:
            continue
        deadline = max(query + 2.0, nxt_t - 2.0)
        choices, idx = shuffle_choices(answer, alts, r)
        target = [nxt_t, min(duration, nxt_end)]
        out.append(
            make_question(
                qid=f"{cuid}|predictive|atomic|{int(t)}",
                cuid=cuid,
                vuid=vuid or cuid.split("~")[0],
                task="predictive",
                subtype="atomic",
                question=p_question(e, nxt, r),
                choices=choices,
                idx=idx,
                query_time=query,
                earliest=query,
                evidence=[[max(0.0, t - 2.0), min(duration, query)]],
                valid=[[query, min(duration, deadline)]],
                source="narration_event",
                draft=True,
                duration=duration,
                target=target,
                extra={
                    "event_time": round(t, 3),
                    "target_time": round(nxt_t, 3),
                    "prediction_scale": "next_atomic_action",
                },
            )
        )
        last_ask = query
    return out


def plan_predictive_from_trial(
    trial: dict,
    events: list[dict],
    r: random.Random,
) -> list[dict]:
    if len(trial.get("alt_actions") or []) < 3:
        return []
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    for i, e in enumerate(events[:-1]):
        nxt = events[i + 1]
        dt = float(nxt["t"]) - float(e["t"])
        if P_MIN_DT <= dt <= P_MAX_DT and min(abs(e["t"] - t), abs(nxt["t"] - t)) < 12.0:
            return []
    query = max(0.0, t - 8.0)
    if query >= t - 0.5:
        return []
    choices, idx = shuffle_choices(trial["gt_actions"], trial["alt_actions"][:3], r)
    return [
        make_question(
            qid=f"{trial['cuid']}|predictive|plan|{int(t)}",
            cuid=trial["cuid"],
            vuid=trial.get("vuid") or trial["cuid"].split("~")[0],
            task="predictive",
            subtype="plan",
            question="Given the current goal, what will C do next?",
            choices=choices,
            idx=idx,
            query_time=query,
            earliest=query,
            evidence=[[max(0.0, t - 20.0), query]],
            valid=[[query, t - 0.5]],
            source="egotom_synth",
            draft=False,
            duration=dur,
            target=[t, min(dur, t + 10.0)],
            extra={"event_time": round(t, 3), "prediction_scale": "next_goal_step"},
        )
    ]


def from_clip(clip: dict, r: random.Random, max_n: int = MAX_P) -> list[dict]:
    dur = float(clip["clip_duration"])
    events = select_events(clip.get("narration_records") or [], dur)
    return atomic_predictive_questions(
        clip["cuid"], events, dur, r, vuid=clip.get("vuid", ""), max_n=max_n
    )
