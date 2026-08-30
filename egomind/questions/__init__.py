"""Dimension-specific QA generators with a shared clip-level entry point."""

from __future__ import annotations

from typing import Any

from egomind.qc import run_item_checks
from egomind.questions.common import (
    GENERIC_TOKS,
    MAX_C,
    MAX_D,
    MAX_E,
    MAX_P,
    MIN_EVENT_GAP,
    MIN_QUERY_GAP,
    space_stream_questions,
    P_MAX_DT,
    P_MIN_DT,
    STOP,
    distractors,
    is_generic_action,
    rng,
    select_events,
    shuffle_choices,
    strip_tag,
    tokenize,
)
from egomind.questions.counterfactual import scene_counterfactual, tom_counterfactual
from egomind.questions.descriptive import descriptive_questions
from egomind.questions.explanatory import scene_explanatory, tom_explanatory
from egomind.questions.predictive import atomic_predictive_questions, plan_predictive_from_trial

# Back-compat name used by older tests/UI.
_distractors = distractors


def _annotate(q: dict[str, Any], duration: float) -> dict[str, Any]:
    qc = run_item_checks(q, duration)
    q = dict(q)
    q["auto_ok"] = qc["auto_ok"]
    q["checks"] = qc["checks"]
    return q


def questions_from_scenes(
    clip: dict,
    scenes: list[dict],
    r,
    *,
    trial: dict | None = None,
) -> list[dict]:
    dur = float(clip["clip_duration"])
    cuid = clip["cuid"]
    vuid = clip.get("vuid") or cuid.split("~")[0]
    events = []
    for sc in scenes:
        for ev in sc.get("events") or []:
            events.append(
                {
                    "t": float(ev.get("start", sc.get("start", 0.0))),
                    "text": ev.get("action") or "",
                    "start": float(ev.get("start", sc.get("start", 0.0))),
                    "end": float(ev.get("end", sc.get("end", 0.0))),
                    "action": ev.get("action") or "",
                    "objects": list(ev.get("objects") or []),
                    "state_before": ev.get("state_before"),
                    "state_after": ev.get("state_after"),
                    "spatial": ev.get("spatial"),
                    "source": ev.get("source"),
                }
            )
    events.sort(key=lambda e: e["t"])
    out: list[dict] = []
    d_events = [e for e, sc in zip(events, scenes) if "descriptive" in (sc.get("selected_types") or [])]
    if not d_events:
        d_events = events
    vlm_d = [e for e in (d_events or events) if e.get("source") == "vlm"]
    cut = dur * 0.35
    late = [e for e in events if float(e.get("t") or 0) >= cut]
    vlm_late = [e for e in late if e.get("source") == "vlm"]
    d_pool = vlm_late or late
    if len(d_pool) < 6:
        d_pool = vlm_d or d_events or events
    out.extend(descriptive_questions(cuid, d_pool, dur, r, vuid=vuid, max_n=2))
    p_events = events
    out.extend(atomic_predictive_questions(cuid, p_events, dur, r, vuid=vuid))
    ranked = sorted(
        scenes,
        key=lambda sc: (
            0 if ((sc.get("events") or [{}])[0].get("source") == "vlm") else 1,
            0 if (sc.get("events") or [{}])[0].get("state_after") else 1,
            float(sc.get("start") or 0.0),
        ),
    )
    n_e = n_c = 0
    used_t: list[float] = []
    for sc in ranked:
        t = float(sc.get("start") or 0.0)
        if any(abs(t - prev) < MIN_QUERY_GAP for prev in used_t):
            continue
        types = set(sc.get("selected_types") or [])
        want_e = "explanatory" in types and n_e < MAX_E
        want_c = "counterfactual" in types and n_c < MAX_C
        vlm_others = [e for e in events if e.get("source") == "vlm"]
        made = []
        # Keep E and C balanced so one type does not consume every scene.
        if want_c and (n_c < n_e or not want_e):
            made = scene_counterfactual(clip, sc, r)
            if made:
                out.extend(made)
                n_c += len(made)
                used_t.append(t)
                continue
        if want_e:
            made = scene_explanatory(clip, sc, r, other_events=vlm_others or events)
            if made:
                out.extend(made)
                n_e += len(made)
                used_t.append(t)
    if trial and trial.get("ok"):
        narr_events = select_events(clip.get("narration_records") or [], dur)
        out.extend(tom_explanatory(trial, narr_events, r))
        out.extend(plan_predictive_from_trial(trial, narr_events, r))
        out.extend(tom_counterfactual(trial, r))
    return out


def questions_for_clip(
    clip: dict,
    trial: dict | None = None,
    scenes: list[dict] | None = None,
) -> list[dict]:
    """Build questions. Scene-routed when scenes exist; else narration + EgoToM."""
    cuid = clip["cuid"]
    dur = float(clip["clip_duration"])
    r = rng(cuid, "event-pack")
    if scenes:
        raw = questions_from_scenes(clip, scenes, r, trial=trial)
    else:
        events = select_events(clip.get("narration_records") or [], dur)
        raw = []
        raw.extend(descriptive_questions(cuid, events, dur, r, vuid=clip.get("vuid", "")))
        raw.extend(atomic_predictive_questions(cuid, events, dur, r, vuid=clip.get("vuid", "")))
        if trial and trial.get("ok"):
            raw.extend(tom_explanatory(trial, events, r))
            raw.extend(plan_predictive_from_trial(trial, events, r))
            raw.extend(tom_counterfactual(trial, r))
    seen = set()
    out = []
    for q in raw:
        if q["qid"] in seen:
            continue
        seen.add(q["qid"])
        out.append(_annotate(q, dur))
    if not (trial and trial.get("ok")):
        ok = [q for q in out if q.get("auto_ok")]
        bad = [q for q in out if not q.get("auto_ok")]
        out = space_stream_questions(ok) + bad
    out.sort(key=lambda q: (q["query_time"], q["task_type"]))
    return out


def questions_for_trial(trial: dict) -> list[dict]:
    return questions_for_clip(trial, trial)


__all__ = [
    "GENERIC_TOKS",
    "MAX_C",
    "MAX_D",
    "MAX_E",
    "MAX_P",
    "MIN_EVENT_GAP",
    "MIN_QUERY_GAP",
    "space_stream_questions",
    "P_MAX_DT",
    "P_MIN_DT",
    "STOP",
    "_distractors",
    "atomic_predictive_questions",
    "descriptive_questions",
    "distractors",
    "is_generic_action",
    "questions_for_clip",
    "questions_for_trial",
    "rng",
    "select_events",
    "shuffle_choices",
    "strip_tag",
    "tokenize",
]
