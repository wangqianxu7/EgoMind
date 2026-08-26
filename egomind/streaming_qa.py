"""Map EgoToM Goal/Belief/Action (+ narration) onto EgoTaskQA D/E/P/C streaming questions."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from egomind.intervals import (
    clip_intervals,
    intervals_from_narrations,
    is_generic_action,
    overlap_narrations,
)
from egomind.narration import Narration, parse_narrations, tokenize
from egomind.schema import mcq_block

COGNITIVE = {
    "descriptive": {
        "cognitive_model": "state_estimation",
        "research_question": "模型看到了什么？",
    },
    "explanatory": {
        "cognitive_model": "inverse_model",
        "research_question": "这些行为由什么意图产生？",
    },
    "predictive": {
        "cognitive_model": "forward_model",
        "research_question": "该意图将产生什么未来行为？",
    },
    "counterfactual": {
        "cognitive_model": "intervention_replan",
        "research_question": "状态或信念变化后，行为如何改变？",
    },
}


def seeded_rng(*parts: str) -> random.Random:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def strip_tag(text: str) -> str:
    return re.sub(r"^#[CcOo]\s*", "", text).strip(" .-")


def camera_wearer(text: str) -> bool:
    return bool(re.search(r"#C\b|#c\b", text))


def belief_clause(text: str) -> str:
    t = re.sub(r"^C believes that\s+", "", text.strip(), flags=re.I)
    if not t:
        return text.strip()
    return (t[0].lower() + t[1:]).rstrip(".")


def _question(
    *,
    qid: str,
    task_type: str,
    subtype: str,
    sample: dict,
    question: str,
    choices: list[str],
    answer_index: int,
    ask_time: float,
    earliest_answerable: float,
    relevant_intervals: list[list[float]],
    source: str,
    draft: bool,
    extra: dict[str, Any] | None = None,
) -> dict:
    duration = float(sample["clip_duration"])
    ask_time = max(0.0, min(ask_time, duration))
    earliest_answerable = max(ask_time, min(earliest_answerable, duration))
    intervals = clip_intervals(relevant_intervals, 0.0, duration)
    if not intervals:
        intervals = [[round(earliest_answerable, 3), round(min(duration, earliest_answerable + 5), 3)]]
    meta = COGNITIVE[task_type]
    row = {
        "qid": qid,
        "cuid": sample["cuid"],
        "vuid": sample["vuid"],
        "task_type": task_type,
        "subtype": subtype,
        **meta,
        "ask_time": round(ask_time, 3),
        "earliest_answerable": round(earliest_answerable, 3),
        "relevant_intervals": intervals,
        "source": source,
        "draft": draft,
        **mcq_block(question, choices, answer_index),
    }
    if extra:
        row.update(extra)
    return row


def draft_descriptive(sample: dict, items: list[Narration], rng: random.Random) -> dict | None:
    duration = float(sample["clip_duration"])
    candidates = [
        n
        for n in items
        if camera_wearer(n.text)
        and 20.0 <= n.t_sec <= duration - 12.0
        and not is_generic_action(n.text)
    ]
    if not candidates:
        candidates = [
            n for n in items if camera_wearer(n.text) and 8.0 <= n.t_sec <= duration - 8.0
        ]
    if not candidates:
        return None
    target = rng.choice(candidates)
    answer = strip_tag(target.text)
    pool = []
    for n in items:
        cand = strip_tag(n.text)
        if not cand or cand.lower() == answer.lower() or cand in pool:
            continue
        if is_generic_action(n.text):
            continue
        pool.append(cand)
    rng.shuffle(pool)
    distractors = pool[:3]
    if len(distractors) < 3:
        return None
    choices = [answer] + distractors
    rng.shuffle(choices)
    t = target.t_sec
    return _question(
        qid=f"{sample['cuid']}|descriptive|state",
        task_type="descriptive",
        subtype="state",
        sample=sample,
        question="What is C doing at this moment in the video?",
        choices=choices,
        answer_index=choices.index(answer),
        ask_time=max(0.0, t - 8.0),
        earliest_answerable=t,
        relevant_intervals=[[max(0.0, t - 2.0), min(duration, t + 3.0)]],
        source="narration_event",
        draft=True,
        extra={"evidence_narration": target.raw, "evidence_time": t},
    )


def explanatory_goal(sample: dict, items: list[Narration]) -> dict:
    duration = float(sample["clip_duration"])
    hits = overlap_narrations(items, sample["gt_goal"])
    intervals = intervals_from_narrations(hits, pad=3.0, duration=duration)
    if not intervals:
        intervals = [[max(0.0, duration * 0.45), duration]]
    earliest = intervals[0][0]
    return _question(
        qid=f"{sample['cuid']}|explanatory|goal",
        task_type="explanatory",
        subtype="goal",
        sample=sample,
        question=sample["goal_question"],
        choices=sample["goal_choices"],
        answer_index=int(sample["goal_answer_index"]),
        ask_time=min(5.0, max(0.0, duration * 0.03)),
        earliest_answerable=earliest,
        relevant_intervals=intervals,
        source="egotom",
        draft=False,
    )


def explanatory_belief(sample: dict, items: list[Narration]) -> dict:
    duration = float(sample["clip_duration"])
    distinctive = " ".join(tokenize(sample["gt_belief"]) - tokenize(sample["gt_goal"]))
    query = distinctive or sample["gt_belief"]
    hits = overlap_narrations(items, query)
    intervals = intervals_from_narrations(hits, pad=3.0, duration=duration)
    if not intervals:
        intervals = [[max(0.0, duration - 25.0), duration]]
    earliest = intervals[0][0]
    ask = max(0.0, min(earliest - 8.0, duration - 40.0))
    return _question(
        qid=f"{sample['cuid']}|explanatory|belief",
        task_type="explanatory",
        subtype="belief",
        sample=sample,
        question=sample["belief_question"],
        choices=sample["belief_choices"],
        answer_index=int(sample["belief_answer_index"]),
        ask_time=ask,
        earliest_answerable=earliest,
        relevant_intervals=intervals,
        source="egotom",
        draft=False,
    )


def predictive_action(sample: dict, items: list[Narration]) -> dict:
    duration = float(sample["clip_duration"])
    hits = overlap_narrations(items, sample["gt_actions"])
    # Prefix-only: future action is NOT in the stream. Evidence is late context.
    late_start = max(0.0, duration - 18.0)
    late = [[late_start, duration]]
    from_nar = clip_intervals(
        intervals_from_narrations(hits, pad=2.0, duration=duration),
        late_start,
        duration,
    )
    intervals = from_nar if from_nar else late
    earliest = intervals[0][0]
    ask = max(0.0, earliest - 10.0)
    return _question(
        qid=f"{sample['cuid']}|predictive|action",
        task_type="predictive",
        subtype="action",
        sample=sample,
        question=sample["action_question"],
        choices=sample["action_choices"],
        answer_index=int(sample["action_answer_index"]),
        ask_time=ask,
        earliest_answerable=earliest,
        relevant_intervals=intervals,
        source="egotom",
        draft=False,
        extra={"prefix_only": True, "future_hidden": True},
    )


def counterfactual_belief(sample: dict) -> dict:
    duration = float(sample["clip_duration"])
    gt_b = sample["gt_belief"]
    gt_a = sample["gt_actions"]
    alt_beliefs = [c for c in sample["belief_choices"] if c != gt_b]
    alt_actions = [c for c in sample["action_choices"] if c != gt_a]
    gt_b_tok = tokenize(gt_b)
    ranked = sorted(alt_beliefs, key=lambda b: (len(tokenize(b) & gt_b_tok), -len(tokenize(b))))
    intervened = ranked[0]
    btok = tokenize(intervened)
    scored = sorted(((len(tokenize(act) & btok), act) for act in alt_actions), reverse=True)
    best_score, best_act = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1
    unique = best_score > second and best_score > 0
    choices = list(sample["action_choices"])
    question = (
        f"If C instead believed that {belief_clause(intervened)}, "
        "what would C most likely do next?"
    )
    return _question(
        qid=f"{sample['cuid']}|counterfactual|belief_do",
        task_type="counterfactual",
        subtype="belief_do",
        sample=sample,
        question=question,
        choices=choices,
        answer_index=choices.index(best_act),
        ask_time=max(0.0, duration - 2.0),
        earliest_answerable=max(0.0, duration - 1.0),
        relevant_intervals=[[max(0.0, duration - 25.0), duration]],
        source="egotom_intervention_draft",
        draft=True,
        extra={
            "intervention_type": "belief",
            "original_belief": gt_b,
            "intervened_belief": intervened,
            "pairing_unique": unique,
            "pairing_score": best_score,
            "prefix_only": True,
        },
    )


def build_questions_for_sample(sample: dict, seed: int = 42) -> list[dict]:
    items = parse_narrations(sample["narrations_in_context"])
    rng = seeded_rng(str(seed), sample["cuid"], "streaming_qa")
    out: list[dict] = []
    desc = draft_descriptive(sample, items, rng)
    if desc:
        out.append(desc)
    out.append(explanatory_goal(sample, items))
    out.append(explanatory_belief(sample, items))
    out.append(predictive_action(sample, items))
    out.append(counterfactual_belief(sample))
    return out
