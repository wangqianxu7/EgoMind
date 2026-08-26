#!/usr/bin/env python3
"""Auto-draft D/E/P/C grouped QA. E/P reuse EgoToM; D/C are heuristic drafts."""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config
from egomind.io import read_jsonl, write_jsonl
from egomind.narration import parse_narrations, tokenize
from egomind.schema import mcq_block


def seeded_rng(*parts: str) -> random.Random:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def camera_wearer_text(text: str) -> bool:
    return bool(re.search(r"#C\b|#c\b", text))


def strip_tag(text: str) -> str:
    return re.sub(r"^#[CcOo]\s*", "", text).strip(" .-")


def draft_descriptive(sample: dict, window: float, rng: random.Random) -> dict:
    items = parse_narrations(sample["narrations_in_context"])
    query_rel = float(sample["clip_duration"])
    t0_rel = max(0.0, query_rel - window)
    in_window = [n for n in items if n.t_sec >= t0_rel and camera_wearer_text(n.text)]
    earlier = [n for n in items if n.t_sec < t0_rel and camera_wearer_text(n.text)]
    if not in_window:
        in_window = [n for n in items if camera_wearer_text(n.text)][-3:]
    if not in_window:
        raise ValueError("no camera-wearer narrations")

    answer = strip_tag(in_window[-1].text)
    pool = []
    for n in earlier + in_window[:-1]:
        cand = strip_tag(n.text)
        if cand and cand.lower() != answer.lower() and cand not in pool:
            pool.append(cand)
    rng.shuffle(pool)
    distractors = pool[:3]
    # Pad with belief/action fragments if the clip is too short on distractors.
    extras = [
        strip_tag(c)
        for c in sample["goal_choices"] + sample["action_choices"]
        if strip_tag(c).lower() != answer.lower()
    ]
    for extra in extras:
        if len(distractors) >= 3:
            break
        if extra and extra not in distractors:
            distractors.append(extra)

    choices = [answer] + distractors[:3]
    rng.shuffle(choices)
    answer_index = choices.index(answer)
    evidence = [n.raw for n in in_window[-3:]]
    return mcq_block(
        question="Just before the query moment, what is C doing?",
        choices=choices,
        answer_index=answer_index,
        evidence="visible before query",
        evidence_narrations=evidence,
        draft=True,
        draft_method="last_camera_wearer_narration_in_30s_window",
    )


def belief_clause(text: str) -> str:
    t = re.sub(r"^C believes that\s+", "", text.strip(), flags=re.I)
    if not t:
        return text.strip()
    return (t[0].lower() + t[1:]).rstrip(".")


def best_counterfactual_pair(sample: dict) -> dict:
    gt_b = sample["gt_belief"]
    gt_a = sample["gt_actions"]
    alt_beliefs = [c for c in sample["belief_choices"] if c != gt_b]
    alt_actions = [c for c in sample["action_choices"] if c != gt_a]
    gt_b_tok = tokenize(gt_b)

    ranked_beliefs = sorted(
        alt_beliefs,
        key=lambda b: (len(tokenize(b) & gt_b_tok), -len(tokenize(b))),
    )
    intervened = ranked_beliefs[0]
    btok = tokenize(intervened)

    scored = []
    for act in alt_actions:
        scored.append((len(tokenize(act) & btok), act))
    scored.sort(reverse=True)
    best_score, best_act = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1
    unique = best_score > second and best_score > 0

    choices = list(sample["action_choices"])
    answer_index = choices.index(best_act)
    return {
        "intervention_type": "belief",
        "original_belief": gt_b,
        "intervened_belief": intervened,
        "question": (
            f"If C instead believed that {belief_clause(intervened)}, "
            "what would C most likely do next?"
        ),
        "choices": choices,
        "answer_index": answer_index,
        "answer": best_act,
        "pairing_unique": unique,
        "pairing_score": best_score,
        "draft": True,
        "draft_method": "token_overlap_belief_to_action",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    window = float(cfg["video"]["window_sec"])
    seed = int(cfg["seed"])

    samples = read_jsonl(ROOT / "data" / "selected_samples.jsonl")
    rows = []
    for sample in samples:
        rng = seeded_rng(str(seed), sample["cuid"], "grouped_qa")
        descriptive = draft_descriptive(sample, window, rng)
        row = {
            "cuid": sample["cuid"],
            "vuid": sample["vuid"],
            "query_time": sample["query_time"],
            "in_paper_subset": sample["in_paper_subset"],
            "descriptive": descriptive,
            "explanatory_goal": mcq_block(
                sample["goal_question"],
                sample["goal_choices"],
                sample["goal_answer_index"],
                source="egotom",
                draft=False,
            ),
            "explanatory_belief": mcq_block(
                sample["belief_question"],
                sample["belief_choices"],
                sample["belief_answer_index"],
                source="egotom",
                draft=False,
            ),
            "predictive": mcq_block(
                sample["action_question"],
                sample["action_choices"],
                sample["action_answer_index"],
                source="egotom",
                contexts=["standard", "strict"],
                draft=False,
            ),
            "counterfactual": best_counterfactual_pair(sample),
        }
        rows.append(row)

    out = ROOT / "data" / "grouped_qa_draft.jsonl"
    write_jsonl(out, rows)
    n_unique_cf = sum(1 for r in rows if r["counterfactual"]["pairing_unique"])
    print(f"wrote {len(rows)} grouped QA drafts -> {out}")
    print(f"counterfactual unique pairing: {n_unique_cf}/{len(rows)}")


if __name__ == "__main__":
    main()
