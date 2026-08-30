"""Explanatory questions: goal / belief / immediate intent after enough context."""

from __future__ import annotations

import random

from egomind.questions.common import make_question, select_events, shuffle_choices
from egomind.questions.wording import e_answers, e_question


def tom_explanatory(trial: dict, events: list[dict], r: random.Random) -> list[dict]:
    cuid = trial["cuid"]
    vuid = trial.get("vuid") or cuid.split("~")[0]
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    out = []
    after = [e for e in events if e["t"] >= t]
    if len(trial.get("alt_goals") or []) >= 2 and after:
        ev_end = after[min(2, len(after) - 1)]["t"]
        query = max(t + 1.0, min(t + 4.0, ev_end - 2.0))
        earliest = max(query, min(dur, ev_end))
        choices, idx = shuffle_choices(trial["gt_goal"], trial["alt_goals"][:2], r)
        out.append(
            make_question(
                qid=f"{cuid}|explanatory|goal|{int(t)}",
                cuid=cuid,
                vuid=vuid,
                task="explanatory",
                subtype="goal",
                question="What is C's goal?",
                choices=choices,
                idx=idx,
                query_time=query,
                earliest=earliest,
                evidence=[[max(0.0, t - 15.0), t], [t, min(dur, ev_end)]],
                valid=[[earliest, min(dur, earliest + 8.0)]],
                source="egotom_synth",
                draft=False,
                duration=dur,
                extra={
                    "event_time": round(t, 3),
                    "intent": {
                        "goal": trial["gt_goal"],
                        "belief": trial.get("gt_belief"),
                        "immediate_intent": trial.get("gt_actions"),
                        "source": "generated",
                        "evidence_intervals": [[t, min(dur, ev_end)]],
                    },
                },
            )
        )

    if len(trial.get("alt_beliefs") or []) >= 3:
        query = max(0.0, t - 12.0)
        choices, idx = shuffle_choices(trial["gt_belief"], trial["alt_beliefs"][:3], r)
        out.append(
            make_question(
                qid=f"{cuid}|explanatory|belief|{int(t)}",
                cuid=cuid,
                vuid=vuid,
                task="explanatory",
                subtype="belief",
                question="What does C believe right now?",
                choices=choices,
                idx=idx,
                query_time=query,
                earliest=t,
                evidence=[[max(0.0, t - 20.0), t], [max(0.0, t - 5.0), min(dur, t + 8.0)]],
                valid=[[t, min(dur, t + 8.0)]],
                source="egotom_synth",
                draft=False,
                duration=dur,
                extra={
                    "event_time": round(t, 3),
                    "intent": {
                        "goal": trial.get("gt_goal"),
                        "belief": trial["gt_belief"],
                        "source": "generated",
                    },
                },
            )
        )
    return out


def scene_explanatory(
    clip: dict,
    scene: dict,
    r: random.Random,
    other_events: list[dict] | None = None,
) -> list[dict]:
    ev = (scene.get("events") or [{}])[0]
    intent = scene.get("intent") or {}
    goal = (intent.get("goal") or intent.get("immediate_intent") or "").strip()
    alts = [x for x in (intent.get("alt_goals") or []) if x and x != goal]
    if goal and len(alts) >= 2:
        gt, why_alts = goal, alts[:2]
        qtext = e_question(ev) if (ev.get("action") or ev.get("text")) else "What is C trying to accomplish?"
    else:
        built = e_answers(ev, other_events or [])
        if not built:
            return []
        gt, why_alts = built
        qtext = e_question(ev)
    cuid = clip["cuid"]
    dur = float(clip["clip_duration"])
    start = float(scene["start"])
    end = float(scene["end"])
    query = end
    earliest = end
    choices, idx = shuffle_choices(gt, why_alts[:2], r)
    intent_out = scene.get("intent") or {
        "immediate_intent": gt,
        "source": "derived",
        "evidence_intervals": scene.get("evidence_intervals") or [[start, end]],
    }
    return [
        make_question(
            qid=f"{scene['scene_id']}|explanatory|immediate_intent",
            cuid=cuid,
            vuid=clip.get("vuid") or cuid.split("~")[0],
            task="explanatory",
            subtype="immediate_intent",
            question=qtext,
            choices=choices,
            idx=idx,
            query_time=query,
            earliest=earliest,
            evidence=scene.get("evidence_intervals") or [[start, end]],
            valid=[[earliest, min(dur, earliest + 6.0)]],
            source="scene_router",
            draft=True,
            duration=dur,
            extra={"intent": intent_out, "scene_id": scene.get("scene_id")},
        )
    ]


def from_trial(trial: dict, r: random.Random) -> list[dict]:
    events = select_events(trial.get("narration_records") or [], float(trial["clip_duration"]))
    return tom_explanatory(trial, events, r)
