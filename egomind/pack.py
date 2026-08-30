"""Pack D/E/P/C questions into EyeWO-style streaming conversations."""

from __future__ import annotations

from typing import Any

from egomind.schema import SCHEMA_VERSION

COGNITIVE = {
    "descriptive": {
        "cognitive_model": "state_estimation",
        "research_question": "What is visible?",
    },
    "explanatory": {
        "cognitive_model": "inverse_model",
        "research_question": "What intent produced this behavior?",
    },
    "predictive": {
        "cognitive_model": "forward_model",
        "research_question": "What will this intent produce next?",
    },
    "counterfactual": {
        "cognitive_model": "intervention_replan",
        "research_question": "How would actions change if the belief changed?",
    },
}


def n_frames(t0: float, t1: float, fps: float) -> int:
    return max(0, int(round((t1 - t0) * fps)))


def _first_commit(valid: list[list[float]], earliest: float, duration: float) -> tuple[float, float]:
    if valid:
        start, end = float(valid[0][0]), float(valid[0][1])
        commit = min(max(earliest, start), end)
        return commit, end
    return earliest, min(duration, earliest + 2.0)


def pack_item(sample: dict, question: dict, video_path: str, fps: float) -> dict[str, Any]:
    duration = float(sample.get("clip_duration") or question.get("duration") or 0.0)
    query = float(question.get("query_time", question.get("ask_time", 0.0)))
    earliest = float(
        question.get("earliest_answerable_time", question.get("earliest_answerable", query))
    )
    evidence = question.get("evidence_intervals") or []
    valid = question.get("valid_response_intervals") or question.get("relevant_intervals") or []
    commit_t, commit_end = _first_commit(valid, earliest, duration)
    letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(question["answer_index"])]
    answer_text = f"{letter}. {question.get('answer') or question['choices'][int(question['answer_index'])]}"

    conversation: list[dict[str, Any]] = []
    pre = n_frames(0.0, query, fps)
    if pre:
        conversation.append(
            {
                "role": "stream",
                "num_frames": pre,
                "t_start": 0.0,
                "t_end": query,
                "learn": False,
            }
        )
    conversation.append({"role": "user", "content": question["question"], "time": query})
    wait = n_frames(query, commit_t, fps)
    if wait:
        conversation.append(
            {
                "role": "stream",
                "num_frames": wait,
                "t_start": query,
                "t_end": commit_t,
                "learn": True,
                "expected_action": "WAIT",
            }
        )
    conversation.append(
        {
            "role": "assistant",
            "content": answer_text,
            "time": commit_t,
            "expected_action": "COMMIT",
            "start_time": commit_t,
            "end_time": min(duration, commit_end),
        }
    )
    tail = n_frames(commit_t, duration, fps)
    if tail:
        conversation.append(
            {
                "role": "stream",
                "num_frames": tail,
                "t_start": commit_t,
                "t_end": duration,
                "learn": False,
            }
        )

    return {
        "schema_version": question.get("schema_version", SCHEMA_VERSION),
        "item_id": question.get("item_id") or question.get("qid"),
        "qid": question.get("qid") or question.get("item_id"),
        "cuid": sample["cuid"],
        "vuid": sample["vuid"],
        "video_path": video_path,
        "fps": fps,
        "duration": duration,
        "clip_start_time": sample.get("clip_start_time", 0.0),
        "query_time": query,
        "gt_goal": sample.get("gt_goal"),
        "gt_belief": sample.get("gt_belief"),
        "gt_actions": sample.get("gt_actions"),
        "task_type": question["task_type"],
        "subtype": question["subtype"],
        "cognitive_model": question.get("cognitive_model") or COGNITIVE[question["task_type"]]["cognitive_model"],
        "research_question": question.get("research_question")
        or COGNITIVE[question["task_type"]]["research_question"],
        "ask_time": query,
        "earliest_answerable": earliest,
        "earliest_answerable_time": earliest,
        "evidence_intervals": evidence,
        "valid_response_intervals": valid,
        "target_interval": question.get("target_interval"),
        "relevant_intervals": valid or evidence,
        "question": question["question"],
        "choices": question["choices"],
        "answer_index": question["answer_index"],
        "answer": question.get("answer"),
        "acceptable_answers": question.get("acceptable_answers") or [],
        "intent": question.get("intent"),
        "intervention": question.get("intervention"),
        "provenance": question.get("provenance") or {"source": question.get("source")},
        "source": question.get("source"),
        "draft": question.get("draft"),
        "auto_ok": question.get("auto_ok"),
        "conversation": conversation,
        "response_clip": [[interval[0], interval[1]] for interval in valid],
    }
