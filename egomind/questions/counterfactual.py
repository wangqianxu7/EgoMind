"""Counterfactual questions: intervene on a clear precondition, then replan."""

from __future__ import annotations

import random
import re

from egomind.questions.common import distractors, make_question, select_events, shuffle_choices
from egomind.questions.wording import c_question, short_obj


def _clause(belief: str) -> str:
    clause = re.sub(r"^C believes that\s+", "", belief, flags=re.I).rstrip(".")
    if clause:
        clause = clause[0].lower() + clause[1:]
    return clause


def tom_counterfactual(trial: dict, r: random.Random) -> list[dict]:
    pairs = trial.get("alt_belief_action_pairs") or []
    if not pairs:
        return []
    pair = pairs[0]
    intervened = pair["belief"]
    answer = pair["actions"]
    others = [trial["gt_actions"]] + [p["actions"] for p in pairs[1:]]
    others = [a for a in others if a != answer]
    alts = distractors(answer, others, r) or (others[:3] if len(others) >= 3 else None)
    if not alts:
        return []
    clause = _clause(intervened)
    if not clause:
        return []
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    cuid = trial["cuid"]
    choices, idx = shuffle_choices(answer, alts, r)
    intervention = {
        "original_state": trial.get("gt_belief") or "",
        "intervention": intervened,
        "updated_intent": intervened,
        "replanned_action": answer,
        "judge_ok": None,
    }
    return [
        make_question(
            qid=f"{cuid}|counterfactual|belief_do|{int(t)}",
            cuid=cuid,
            vuid=trial.get("vuid") or cuid.split("~")[0],
            task="counterfactual",
            subtype="belief_do",
            question=f"If C instead believed that {clause}, what would C most likely do next?",
            choices=choices,
            idx=idx,
            query_time=t,
            earliest=t,
            evidence=[[max(0.0, t - 12.0), t]],
            valid=[[t, min(dur, t + 8.0)]],
            source="egotom_synth_intervention",
            draft=True,
            duration=dur,
            extra={
                "event_time": round(t, 3),
                "intervened_belief": intervened,
                "intervention": intervention,
            },
        )
    ]


def scene_counterfactual(clip: dict, scene: dict, r: random.Random) -> list[dict]:
    ev = (scene.get("events") or [{}])[0]
    built = c_question(ev)
    if not built:
        return []
    qtext, replan, alts = built
    obj = short_obj(ev) or "tool"
    original = ev.get("state_before") or f"{obj} is available"
    intervention = qtext
    t = float(scene["start"])
    dur = float(clip["clip_duration"])
    choices, idx = shuffle_choices(replan, alts[:3], r)
    block = {
        "original_state": original,
        "intervention": intervention,
        "updated_intent": f"obtain a substitute for {obj}",
        "replanned_action": replan,
        "judge_ok": None,
    }
    return [
        make_question(
            qid=f"{scene['scene_id']}|counterfactual|object_missing",
            cuid=clip["cuid"],
            vuid=clip.get("vuid") or clip["cuid"].split("~")[0],
            task="counterfactual",
            subtype="object_missing",
            question=qtext,
            choices=choices,
            idx=idx,
            query_time=t,
            earliest=t,
            evidence=scene.get("evidence_intervals") or [[t, float(scene["end"])]],
            valid=[[t, min(dur, t + 8.0)]],
            source="scene_router",
            draft=True,
            duration=dur,
            extra={"intervention": block, "scene_id": scene.get("scene_id")},
        )
    ]


def from_trial(trial: dict, r: random.Random) -> list[dict]:
    _ = select_events
    return tom_counterfactual(trial, r)
