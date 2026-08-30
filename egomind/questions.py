"""Event-triggered D/E/P/C questions from narrations (+ optional EgoToM trial).

A question is emitted only when that cognitive type is answerable at that moment.
The EgoToM transition is one ToM anchor, not the only time a question may appear.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from egomind.pack import COGNITIVE
from egomind.schema import mcq_block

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
MAX_D = 4
MAX_P = 3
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


def _distractors(answer: str, pool: list[str], r: random.Random, k: int = 3) -> list[str] | None:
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
        cand.append({"t": t, "text": strip_tag(text)})
    cand.sort(key=lambda e: e["t"])
    kept: list[dict] = []
    for e in cand:
        if kept and e["t"] - kept[-1]["t"] < MIN_EVENT_GAP:
            continue
        if kept and e["text"].lower() == kept[-1]["text"].lower():
            continue
        kept.append(e)
    return kept


def _spread(events: list[dict], k: int) -> list[dict]:
    if len(events) <= k:
        return events
    if k <= 1:
        return events[:1]
    out = []
    for i in range(k):
        out.append(events[round(i * (len(events) - 1) / (k - 1))])
    # unique by time
    seen = set()
    uniq = []
    for e in out:
        key = round(e["t"], 2)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    return uniq


def _q(
    *,
    qid: str,
    task: str,
    subtype: str,
    question: str,
    choices: list[str],
    idx: int,
    ask: float,
    earliest: float,
    intervals: list[list[float]],
    source: str,
    draft: bool,
    extra: dict[str, Any] | None = None,
) -> dict:
    ask = round(max(0.0, ask), 3)
    earliest = round(max(ask, earliest), 3)
    rec = {
        "qid": qid,
        "task_type": task,
        "subtype": subtype,
        **COGNITIVE[task],
        "ask_time": ask,
        "earliest_answerable": earliest,
        "relevant_intervals": [[round(a, 3), round(b, 3)] for a, b in intervals],
        "source": source,
        "draft": draft,
        **mcq_block(question, choices, idx),
    }
    if extra:
        rec.update(extra)
    return rec


def descriptive_questions(cuid: str, events: list[dict], duration: float, r: random.Random) -> list[dict]:
    chosen = _spread(events, MAX_D)
    pool = [e["text"] for e in events]
    out = []
    for i, e in enumerate(chosen):
        alts = _distractors(e["text"], pool, r)
        if not alts:
            continue
        choices, idx = shuffle_choices(e["text"], alts, r)
        t = e["t"]
        out.append(
            _q(
                qid=f"{cuid}|descriptive|{i}|{int(t)}",
                task="descriptive",
                subtype="state",
                question="What is C doing at this moment in the video?",
                choices=choices,
                idx=idx,
                ask=max(0.0, t - 6.0),
                earliest=t,
                intervals=[[max(0.0, t - 2.0), min(duration, t + 3.0)]],
                source="narration_event",
                draft=True,
                extra={"event_time": round(t, 3)},
            )
        )
    return out


def atomic_predictive_questions(cuid: str, events: list[dict], duration: float, r: random.Random) -> list[dict]:
    pool = [e["text"] for e in events]
    out = []
    last_ask = -1e9
    for i, e in enumerate(events[:-1]):
        if len(out) >= MAX_P:
            break
        nxt = events[i + 1]
        dt = nxt["t"] - e["t"]
        if dt < P_MIN_DT or dt > P_MAX_DT:
            continue
        alts = _distractors(nxt["text"], pool, r)
        if not alts:
            continue
        ask = min(e["t"] + 2.0, nxt["t"] - 6.0)
        if ask < e["t"] + 0.5:
            continue
        if ask - last_ask < 25.0:
            continue
        ready = ask
        deadline = max(ask + 2.0, nxt["t"] - 2.0)
        choices, idx = shuffle_choices(nxt["text"], alts, r)
        out.append(
            _q(
                qid=f"{cuid}|predictive|atomic|{int(e['t'])}",
                task="predictive",
                subtype="atomic",
                question="What will C most likely do next?",
                choices=choices,
                idx=idx,
                ask=ask,
                earliest=ready,
                intervals=[[ask, min(duration, deadline)]],
                source="narration_event",
                draft=True,
                extra={"event_time": round(e["t"], 3), "target_time": round(nxt["t"], 3)},
            )
        )
        last_ask = ask
    return out


def tom_questions(trial: dict, events: list[dict], r: random.Random) -> list[dict]:
    cuid = trial["cuid"]
    t = float(trial["transition_rel_sec"])
    dur = float(trial["clip_duration"])
    out = []

    after = [e for e in events if e["t"] >= t]
    if len(trial.get("alt_goals") or []) >= 2 and after:
        ev_end = after[min(2, len(after) - 1)]["t"]
        ask = min(t + 4.0, ev_end - 2.0)
        ask = max(t + 1.0, ask)
        earliest = max(ask, min(dur, ev_end))
        choices, idx = shuffle_choices(trial["gt_goal"], trial["alt_goals"][:2], r)
        out.append(
            _q(
                qid=f"{cuid}|explanatory|goal|{int(t)}",
                task="explanatory",
                subtype="goal",
                question="What is C's goal?",
                choices=choices,
                idx=idx,
                ask=ask,
                earliest=earliest,
                intervals=[[t, min(dur, ev_end + 5.0)]],
                source="egotom_synth",
                draft=False,
                extra={"event_time": round(t, 3)},
            )
        )

    if len(trial.get("alt_beliefs") or []) >= 3:
        ask = max(0.0, t - 12.0)
        choices, idx = shuffle_choices(trial["gt_belief"], trial["alt_beliefs"][:3], r)
        out.append(
            _q(
                qid=f"{cuid}|explanatory|belief|{int(t)}",
                task="explanatory",
                subtype="belief",
                question="What does C believe right now?",
                choices=choices,
                idx=idx,
                ask=ask,
                earliest=t,
                intervals=[[max(0.0, t - 5.0), min(dur, t + 8.0)]],
                source="egotom_synth",
                draft=False,
                extra={"event_time": round(t, 3)},
            )
        )

    if len(trial.get("alt_actions") or []) >= 3:
        near_atomic = False
        for i, e in enumerate(events[:-1]):
            nxt = events[i + 1]
            dt = nxt["t"] - e["t"]
            if dt < P_MIN_DT or dt > P_MAX_DT:
                continue
            if min(abs(e["t"] - t), abs(nxt["t"] - t)) < 12.0:
                near_atomic = True
                break
        if not near_atomic:
            ask = max(0.0, t - 8.0)
            choices, idx = shuffle_choices(trial["gt_actions"], trial["alt_actions"][:3], r)
            out.append(
                _q(
                    qid=f"{cuid}|predictive|plan|{int(t)}",
                    task="predictive",
                    subtype="plan",
                    question="What will C most likely do next?",
                    choices=choices,
                    idx=idx,
                    ask=ask,
                    earliest=t,
                    intervals=[[t, min(dur, t + 10.0)]],
                    source="egotom_synth",
                    draft=False,
                    extra={"event_time": round(t, 3)},
                )
            )

    pairs = trial.get("alt_belief_action_pairs") or []
    if pairs:
        pair = pairs[0]
        intervened = pair["belief"]
        answer = pair["actions"]
        others = [trial["gt_actions"]] + [p["actions"] for p in pairs[1:]]
        others = [a for a in others if a != answer]
        alts = _distractors(answer, others, r) or (others[:3] if len(others) >= 3 else None)
        if alts:
            clause = re.sub(r"^C believes that\s+", "", intervened, flags=re.I).rstrip(".")
            if clause:
                clause = clause[0].lower() + clause[1:]
            question = f"If C instead believed that {clause}, what would C most likely do next?"
            choices, idx = shuffle_choices(answer, alts, r)
            out.append(
                _q(
                    qid=f"{cuid}|counterfactual|belief_do|{int(t)}",
                    task="counterfactual",
                    subtype="belief_do",
                    question=question,
                    choices=choices,
                    idx=idx,
                    ask=t,
                    earliest=t,
                    intervals=[[max(0.0, t - 2.0), min(dur, t + 8.0)]],
                    source="egotom_synth_intervention",
                    draft=True,
                    extra={"event_time": round(t, 3), "intervened_belief": intervened},
                )
            )
    return out


def questions_for_clip(clip: dict, trial: dict | None = None) -> list[dict]:
    """Build questions. D/P come from narration events; E/C need a synthesized trial."""
    cuid = clip["cuid"]
    dur = float(clip["clip_duration"])
    records = clip.get("narration_records") or []
    r = rng(cuid, "event-pack")
    events = select_events(records, dur)
    out: list[dict] = []
    out.extend(descriptive_questions(cuid, events, dur, r))
    out.extend(atomic_predictive_questions(cuid, events, dur, r))
    if trial and trial.get("ok"):
        out.extend(tom_questions(trial, events, r))
    out.sort(key=lambda q: (q["ask_time"], q["task_type"]))
    return out


def questions_for_trial(trial: dict) -> list[dict]:
    return questions_for_clip(trial, trial)
